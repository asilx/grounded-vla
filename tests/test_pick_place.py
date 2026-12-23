"""Raw-measurement and composed executor tests; no GPU task metrics."""

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from grounded_vla.belief import Atom, Truth
from grounded_vla.benchmarks.isaac_pick_place import (
    PickPlaceEvaluator,
    aggregate,
    replay_measurements,
)
from grounded_vla.contracts import Requirement
from grounded_vla.execution import ChunkBinding, PositionDependency
from grounded_vla.grounding.pick_place import PickPlaceGrounder
from grounded_vla.journal import load_verified
from grounded_vla.perception.isaac_scene import IsaacSceneReader, PickPlaceConfig, SceneSample
from grounded_vla.simulation import CanonicalSimPolicy
from grounded_vla.tasks.pick_place import build_pick_place


def sample(
    t,
    *,
    cargo=(0.4, 0, 0.02),
    gripper=(0.4, 0, 0.2),
    goal=(0.6, 0, 0.02),
    width=0.08,
    forces=(0, 0),
    support=1,
):
    return SceneSample(
        t,
        cargo,
        gripper,
        goal,
        (1, 0, 0, 0),
        (width / 2,) * 2,
        forces,
        support,
        source="cpu_measurement_fixture",
    )


def trajectory():
    return [
        sample(0),
        sample(0.1, gripper=(0.4, 0, 0.03), width=0.04, forces=(2, 2)),
        sample(
            0.2, cargo=(0.4, 0, 0.06), gripper=(0.4, 0, 0.07), width=0.04, forces=(2, 2), support=0
        ),
        sample(
            0.3, cargo=(0.4, 0, 0.09), gripper=(0.4, 0, 0.10), width=0.04, forces=(2, 2), support=0
        ),
        sample(
            0.4, cargo=(0.6, 0, 0.09), gripper=(0.6, 0, 0.10), width=0.04, forces=(2, 2), support=0
        ),
        sample(0.5, cargo=(0.6, 0, 0.02), gripper=(0.6, 0, 0.15)),
        sample(0.6, cargo=(0.6, 0, 0.02), gripper=(0.6, 0, 0.15)),
        sample(0.7, cargo=(0.6, 0, 0.02), gripper=(0.6, 0, 0.15)),
        sample(0.8, cargo=(0.6, 0, 0.02), gripper=(0.6, 0, 0.15)),
    ]


@pytest.fixture
def config():
    return PickPlaceConfig(
        grasp_confirm_seconds=0.1,
        release_confirm_seconds=0.2,
        effect_timeout_steps=6,
        max_sample_gap=0.11,
    )


def truth(grounder, name):
    return grounder.belief.query(Atom(name, "cargo"), grounder.latest.timestamp).truth


def test_acquisition_release_and_stability_are_separate_observations(config):
    grounder, evaluator = PickPlaceGrounder(config), PickPlaceEvaluator(config)
    rows = trajectory()
    for i, row in enumerate(rows):
        grounder.ingest(row)
        evaluator.update(row)
        if i == 1:
            assert truth(grounder, "held") != Truth.SUPPORTED  # Contact is insufficient.
        if i == 2:
            assert truth(grounder, "held") == Truth.SUPPORTED
        if i == 5:
            assert truth(grounder, "held") == Truth.REFUTED
            assert truth(grounder, "at_tray") == Truth.UNKNOWN
            assert not evaluator.success
    assert truth(grounder, "at_tray") == Truth.SUPPORTED
    assert evaluator.success and evaluator.result()["verified_grasp"]
    assert "clean" not in {e.atom.predicate for e in grounder.belief.archive.values()}


@pytest.mark.parametrize("fault", ["closed_empty", "one_finger", "no_lift", "no_comotion"])
def test_commands_or_partial_contact_never_prove_grasp(config, fault):
    g = PickPlaceGrounder(config)
    for row in trajectory()[:4]:
        if fault == "closed_empty":
            row = replace(row, finger_positions=(0, 0), finger_forces=(0, 0))
        elif fault == "one_finger":
            row = replace(row, finger_forces=(2, 0))
        elif fault == "no_lift":
            row = replace(row, object_position=(0.4, 0, 0.02), gripper_position=(0.4, 0, 0.03))
        elif fault == "no_comotion" and row.timestamp >= 0.2:
            row = replace(row, gripper_position=(0.4, 0, 0.03))
        g.ingest(row)
    assert truth(g, "held") != Truth.SUPPORTED


def test_slip_revokes_held_evidence(config):
    g = PickPlaceGrounder(config)
    for row in trajectory()[:4]:
        g.ingest(row)
    old = g.belief.query(Atom("held", "cargo"), 0.3).evidence_ids
    g.ingest(sample(0.4, cargo=(0.5, 0, 0.02), gripper=(0.4, 0, 0.10), width=0.04, forces=(0, 0)))
    assert truth(g, "held") == Truth.REFUTED
    assert all(key in g.belief.archive for key in old)
    assert g.belief.events[-1]["kind"] == "assert"


@pytest.mark.parametrize("change", ["no_support", "closed", "far", "moving_goal"])
def test_near_goal_is_not_sufficient_for_success(config, change):
    g, e = PickPlaceGrounder(config), PickPlaceEvaluator(config)
    for row in trajectory():
        if row.timestamp >= 0.5:
            if change == "no_support":
                row = replace(row, support_force=0)
            elif change == "closed":
                row = replace(row, finger_positions=(0.02, 0.02), finger_forces=(2, 2))
            elif change == "far":
                row = replace(row, goal_position=(1, 0, 0.02))
            else:
                row = replace(
                    row, goal_position=(0.6 + 0.02 * (row.timestamp - 0.5) / 0.1, 0, 0.02)
                )
        g.ingest(row)
        e.update(row)
    assert truth(g, "at_tray") != Truth.SUPPORTED
    assert not e.success


def test_no_grasp_no_task_success_even_if_object_starts_at_goal(config):
    e, g = PickPlaceEvaluator(config), PickPlaceGrounder(config)
    for t in np.arange(10) * 0.1:
        s = sample(float(t), cargo=(0.6, 0, 0.02))
        e.update(s)
        g.ingest(s)
    assert not e.success and truth(g, "at_tray") != Truth.SUPPORTED


def test_duplicate_sample_is_idempotent_and_does_not_refresh_ttl(config):
    g = PickPlaceGrounder(config)
    s = sample(0)
    v = g.ingest(s)
    revision = g.belief.revision
    assert g.ingest(s) is v and g.belief.revision == revision
    assert len(g.records) == 1
    assert g.belief.query(Atom("held", "cargo"), config.evidence_ttl).truth == Truth.UNKNOWN
    with pytest.raises(ValueError, match="Conflicting"):
        g.ingest(replace(s, object_position=(0.5, 0, 0.02)))


def test_gaps_restart_confirmation_and_stale_samples_fail(config):
    g = PickPlaceGrounder(config)
    for s in trajectory()[:4]:
        g.ingest(s)
    g.ingest(replace(trajectory()[3], timestamp=1.0))
    assert truth(g, "held") != Truth.SUPPORTED
    with pytest.raises(ValueError, match="increase"):
        g.ingest(sample(0.4))


class ReplayEnvironment:
    def __init__(self, rows):
        self.rows, self.index, self.paused, self.commands = rows, 0, True, []

    def observe(self):
        return SimpleNamespace(
            timestamp=self.rows[self.index].timestamp,
            state=np.zeros(9, np.float32),
            images={"base_0_rgb": np.zeros((224, 224, 3), np.uint8)},
        )

    def pause(self):
        self.paused = True

    def resume(self):
        assert self.paused
        self.paused = False

    def step(self, action):
        assert not self.paused
        self.commands.append(action.copy())
        self.index += 1
        return self.observe()


class ReplayReader:
    def __init__(self, environment):
        self.environment, self.calls = environment, 0

    def read(self, observation):
        self.calls += 1
        return self.environment.rows[self.environment.index]


class Client:
    def __init__(self):
        self.metadata = dict(
            input_preset="canonical",
            state_dim=9,
            action_dim=9,
            action_convention="absolute-test",
            control_period_seconds=0.1,
            graph_required=True,
            graph_feature_dim=26,
            graph_relation_types=8,
            graph_schema_id="grounded-vla-belief-v1",
            action_horizon=3,
        )
        self.prompts = []

    def infer(self, payload):
        self.prompts.append(payload["prompt"])
        return {"actions": np.full((3, 9), len(self.prompts), np.float32)}


def components(config, rows):
    env = ReplayEnvironment(rows)
    client = Client()
    policy = CanonicalSimPolicy(
        client,
        SimpleNamespace(
            joint_names=tuple(f"q{i}" for i in range(9)),
            control_period_seconds=0.1,
            action_convention="absolute-test",
        ),
    )
    evaluator = PickPlaceEvaluator(config)
    reader = ReplayReader(env)
    executor, routed, grounder, planner = build_pick_place(
        config,
        reader,
        policy,
        evaluator=evaluator,
    )
    return SimpleNamespace(
        env=env,
        client=client,
        reader=reader,
        policy=routed,
        executor=executor,
        grounder=grounder,
        planner=planner,
        evaluator=evaluator,
    )


def test_composed_task_completes_only_after_observed_stable_release(config, tmp_path):
    s = components(config, trajectory())
    result = s.executor.run(s.env, s.policy, max_steps=8, execute_steps=3)
    assert result.completed_contracts == 3  # Pick, release, then stable observation.
    # Step budget can be reached exactly at verification; physical score remains valid.
    assert s.evaluator.success and s.env.paused
    assert s.planner.pick_attempts == 1
    assert any("Place" in p for p in s.client.prompts)
    assert not any("Hold measured" in p for p in s.client.prompts)
    assert np.array_equal(s.env.commands[-1], np.zeros(9))  # Genuine measured hold.
    assert s.reader.calls == 9  # Paused replanning did not fabricate frames.
    path = tmp_path / "trace.jsonl"
    s.executor.journal.save(path)
    assert load_verified(path)[-1]["kind"] == "execution_stopped"


def test_inspection_rejects_non_numeric_hold_before_submitting_it(config, monkeypatch):
    s = components(config, trajectory())
    observe = s.env.observe

    def observe_with_invalid_joint():
        observation = observe()
        if s.env.index == 5:  # First inspection after the observed release.
            observation.state = [False] + [0.0] * 8
        return observation

    monkeypatch.setattr(s.env, "observe", observe_with_invalid_joint)
    with pytest.raises(ValueError, match="state"):
        s.executor.run(s.env, s.policy, max_steps=8, execute_steps=3)
    assert s.env.paused and len(s.env.commands) == 5


def test_target_shift_cancels_suffix_before_next_command(config):
    rows = [sample(0), sample(0.1, cargo=(0.5, 0, 0.02)), sample(0.2, cargo=(0.5, 0, 0.02))]
    s = components(config, rows)
    result = s.executor.run(s.env, s.policy, max_steps=2, execute_steps=3)
    assert [a[0] for a in s.env.commands] == [1, 2]
    assert result.replans == 1
    assert result.events[0]["details"]["reason"] == "position_changed"


def test_empty_grasp_retries_are_bounded_and_never_count_as_success(config):
    config = replace(config, effect_timeout_steps=1, max_pick_attempts=2)
    s = components(config, [sample(t / 10, width=0) for t in range(5)])
    result = s.executor.run(s.env, s.policy, max_steps=4)
    assert s.planner.stop_reason == "pick_attempt_budget_exhausted"
    assert result.steps == 2 and result.completed_contracts == 0
    assert not s.evaluator.success and s.env.paused


def test_drop_selects_new_pick_and_does_not_count_release_as_task_success(config):
    rows = trajectory()[:4] + [
        sample(0.4, cargo=(0.5, 0, 0.02), gripper=(0.4, 0, 0.2), width=0.04),
        sample(0.5, cargo=(0.5, 0, 0.02)),
    ]
    s = components(config, rows)
    result = s.executor.run(s.env, s.policy, max_steps=5)
    assert s.planner.pick_attempts == 2
    assert result.completed_contracts >= 2  # Release/loss was observed, not a placed goal.
    assert not s.evaluator.success


def test_uncertain_contact_holds_instead_of_reaching_with_unverified_object(config):
    rows = trajectory()[:4] + [
        sample(
            0.4, cargo=(0.4, 0, 0.09), gripper=(0.4, 0, 0.10), width=0.04, forces=(0, 0), support=0
        ),
        sample(
            0.5, cargo=(0.4, 0, 0.09), gripper=(0.4, 0, 0.10), width=0.04, forces=(0, 0), support=0
        ),
    ]
    s = components(config, rows)
    result = s.executor.run(s.env, s.policy, max_steps=5)
    assert result.events[0]["details"]["reason"] == "precondition_invalid"
    assert s.planner.current.skill == "inspect"
    assert np.array_equal(s.env.commands[-1], np.zeros(9))


def test_provider_failure_leaves_scene_paused(config):
    s = components(config, trajectory())
    s.reader.read = lambda obs: replace(sample(0), timestamp=obs.timestamp + 1)
    with pytest.raises(ValueError, match="does not match"):
        s.executor.run(s.env, s.policy)
    assert s.env.paused and not s.env.commands


def test_geometry_exemption_requires_supported_fresh_evidence(config):
    s = components(config, trajectory())
    obs = s.env.observe()
    view = s.executor.view_provider(obs)
    plan = s.planner(view, obs, None)
    binding = ChunkBinding.capture("chunk", plan, view, 0)
    moved = replace(sample(0.1), object_position=(0.5, 0, 0.02))
    new_view = s.grounder.ingest(moved)
    assert binding.changed(plan, new_view, 0.1)["reason"] == "position_changed"
    s.grounder.belief.add(
        Atom("grasp_contact", "cargo"),
        True,
        at=0.1,
        source="prediction",
        kind="predicted",
        replace=True,
    )
    assert binding.changed(plan, new_view, 0.1)["reason"] == "position_changed"
    with pytest.raises(ValueError, match="explicitly supported"):
        PositionDependency("cargo", ignore_when=Requirement(Atom("held", "cargo"), Truth.UNKNOWN))


def test_native_reader_checks_force_shape_units_and_same_tick(config):
    cargo = SimpleNamespace(
        get_world_poses=lambda: (np.array([[0.4, 0, 0.02]]), np.array([[1, 0, 0, 0]])),
        get_contact_force_matrix=lambda **kwargs: np.array([[[1, 0, 0], [-1, 0, 0], [0, 0, 2]]]),
    )
    gripper = SimpleNamespace(get_world_pose=lambda: (np.array([0.4, 0, 0.1]), [1, 0, 0, 0]))
    goal = SimpleNamespace(get_world_pose=lambda: ([0.6, 0, 0.02], [1, 0, 0, 0]))
    world = SimpleNamespace(current_time=0.1, get_physics_dt=lambda: 1 / 60)
    reader = IsaacSceneReader(config, world, cargo, gripper, goal, config.finger_joint_names)
    obs = SimpleNamespace(timestamp=0.1, state=np.array([0.02, 0.03]))
    s = reader.read(obs)
    assert s.width == 0.05 and s.finger_forces == (1, 1) and s.support_force == 2
    assert s.gripper_position[2] == pytest.approx(0.2034)
    with pytest.raises(ValueError, match="physics tick"):
        reader.read(SimpleNamespace(timestamp=0, state=obs.state))
    cargo.get_contact_force_matrix = lambda **kw: np.zeros((1, 2, 3))
    with pytest.raises(ValueError, match="contact vectors"):
        reader.read(obs)
    cargo.get_contact_force_matrix = lambda **kw: np.ones((1, 3, 3), dtype=bool)
    with pytest.raises(ValueError, match="contact vectors"):
        reader.read(obs)
    cargo.get_contact_force_matrix = lambda **kw: [[[True, 0, 0], [-1, 0, 0], [0, 0, 2]]]
    with pytest.raises(ValueError, match="contact vectors"):
        reader.read(obs)


def test_evaluation_counts_failed_attempts_and_rejects_duplicate_paths(tmp_path):
    import json

    paths = []
    for i, result in enumerate(
        (
            {"reason": "no_plan", "task_success": True},
            {"reason": "error", "task_success": False},
            {"reason": "step_budget_exhausted", "task_success": False},
        )
    ):
        path = tmp_path / f"{i}.json"
        path.write_text(json.dumps({"format": "grounded-vla-pick-place-v1", **result}))
        paths.append(path)
    result = aggregate(paths)
    assert result["started_runs"] == 3 and result["successful_runs"] == 1
    assert result["error_runs"] == 1 and result["success_rate"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="distinct"):
        aggregate([paths[0], paths[0]])


@pytest.mark.parametrize(
    "changes",
    [
        {"max_sample_gap": -1},
        {"grasp_width_max": 0.09},
        {"gripper_offset": [0, 0]},
        {"object_id": "goal"},
        {"contact_force_min": float("nan")},
        {"description": None},
    ],
)
def test_invalid_configuration_rejected(changes):
    with pytest.raises(ValueError):
        PickPlaceConfig(**changes)


def test_composed_recordings_keep_preaction_and_terminal_context(config, tmp_path):
    from grounded_vla.training.recording import CriticObservationRecorder, EpisodeRecorder

    s = components(config, trajectory())
    schema = s.policy.meta["graph_schema_id"]
    actions, observations = EpisodeRecorder(schema), CriticObservationRecorder(schema)
    s.executor.run(
        s.env,
        s.policy,
        max_steps=8,
        execute_steps=3,
        recorder=actions,
        record_critic_context=True,
        critic_recorder=observations,
    )
    actions.save(tmp_path / "actions.npz")
    observations.save(tmp_path / "observations.npz")
    with np.load(tmp_path / "actions.npz", allow_pickle=False) as archive:
        assert len(archive["actions"]) == 8
        assert archive["timestamps"][0] == 0
        assert archive["timestamps"][-1] == pytest.approx(0.7)
        assert archive["critic_context/contract"].shape == (8, 35)
    with np.load(tmp_path / "observations.npz", allow_pickle=False) as archive:
        assert "actions" not in archive and "critic_labels" not in archive
        assert archive["timestamps"][-1] == pytest.approx(0.8)
        assert len(archive["timestamps"]) == 9


def test_reader_uses_physics_dt_and_oracle_provenance(config):
    observed = []
    cargo = SimpleNamespace(
        get_world_poses=lambda: (np.array([[0.4, 0, 0.02]]), np.array([[1, 0, 0, 0]])),
        get_contact_force_matrix=lambda **kw: observed.append(kw["dt"]) or np.zeros((1, 3, 3)),
    )
    body = SimpleNamespace(get_world_pose=lambda: ([0.4, 0, 0.1], [1, 0, 0, 0]))
    world = SimpleNamespace(current_time=0, get_physics_dt=lambda: 1 / 120)
    reader = IsaacSceneReader(config, world, cargo, body, body, config.finger_joint_names)
    result = reader.read(SimpleNamespace(timestamp=0, state=np.array([0.04, 0.04])))
    assert observed == [1 / 120] and result.source == "isaac_ground_truth"


def test_truth_retracts_after_measured_success_leaves_goal(config):
    g, e = PickPlaceGrounder(config), PickPlaceEvaluator(config)
    for row in trajectory():
        g.ingest(row)
        e.update(row)
    assert e.success
    moved = sample(0.9, cargo=(1, 0, 0.02), gripper=(0.6, 0, 0.15))
    g.ingest(moved)
    e.update(moved)
    assert not e.success and truth(g, "at_tray") == Truth.REFUTED


def test_drop_then_slide_into_goal_does_not_reuse_old_grasp(config):
    g, e = PickPlaceGrounder(config), PickPlaceEvaluator(config)
    rows = (
        trajectory()[:4]
        + [
            sample(0.4, cargo=(0.5, 0, 0.02), gripper=(0.4, 0, 0.2), width=0.04),
        ]
        + trajectory()[5:]
    )
    for row in rows:
        g.ingest(row)
        e.update(row)
    assert e.verified_grasp  # Historical measurement remains in diagnostics.
    assert not e.success
    assert truth(g, "at_tray") != Truth.SUPPORTED


@pytest.mark.parametrize("fault", ["uncertain_contact", "relative_slip"])
def test_interrupted_grasp_cannot_claim_later_release(config, fault):
    g, e = PickPlaceGrounder(config), PickPlaceEvaluator(config)
    interrupted = replace(trajectory()[3], timestamp=0.4)
    if fault == "uncertain_contact":
        interrupted = replace(interrupted, finger_forces=(2, 0))
    else:
        # Both fingers still report contact, but the cargo slipped in the hand.
        interrupted = replace(interrupted, object_position=(0.42, 0, 0.09))
    for row in trajectory()[:4] + [interrupted] + trajectory()[5:]:
        g.ingest(row)
        e.update(row)
    assert e.verified_grasp  # Historical diagnostics must survive invalidation.
    assert truth(g, "at_tray") != Truth.SUPPORTED
    assert not e.success

    # A new, independently confirmed acquisition restores eligibility.
    for row in trajectory():
        row = replace(row, timestamp=row.timestamp + 0.9)
        g.ingest(row)
        e.update(row)
    assert truth(g, "at_tray") == Truth.SUPPORTED and e.success


def test_contact_confirmation_restarts_at_first_sample_after_gap(config):
    g, e = PickPlaceGrounder(config), PickPlaceEvaluator(config)
    rows = [trajectory()[0], replace(trajectory()[1], timestamp=1.0)]
    rows += [replace(row, timestamp=row.timestamp + 0.9) for row in trajectory()[2:]]
    for row in rows:
        g.ingest(row)
        e.update(row)
        if row.timestamp == pytest.approx(1.1):
            assert truth(g, "held") == Truth.SUPPORTED
            assert e.verified_grasp
    assert e.success


@pytest.mark.parametrize("kind", ["airborne", "already_grasped"])
def test_episode_requires_initial_supported_ungrasped_object(config, kind):
    row = replace(trajectory()[0], support_force=0) if kind == "airborne" else trajectory()[1]
    for consumer in (PickPlaceGrounder(config).ingest, PickPlaceEvaluator(config).update):
        with pytest.raises(ValueError, match="initial.*support"):
            consumer(row)


def test_evaluator_rejects_provenance_switch(config):
    evaluator = PickPlaceEvaluator(config)
    evaluator.update(trajectory()[0])
    with pytest.raises(ValueError, match="provenance"):
        evaluator.update(replace(trajectory()[1], source="different_sensor"))


def recorded_run(directory, config, rows, **overrides):
    directory.mkdir()
    data = "".join(json.dumps(asdict(row)) + "\n" for row in rows).encode()
    (directory / "scene-measurements.jsonl").write_bytes(data)
    path = directory / "result.json"
    result = {
        "format": "grounded-vla-pick-place-v1",
        "task_config": asdict(config),
        "scenario": "nominal",
        "task_success": True,
        "reason": "no_plan",
        "scene_measurements": {"sha256": hashlib.sha256(data).hexdigest(), "samples": len(rows)},
        **overrides,
    }
    path.write_text(json.dumps(result))
    return path


def graph_run(directory, config, seed, disabled, *, rows=None, **changes):
    shift = changes.get("scenario") == "target-shift"
    settings = {
        "seed": seed,
        "graph_disabled": disabled,
        "simulation_config": {"stage_path": "scene.usda"},
        "execution_config": {
            "max_steps": 100,
            "execute_steps": 3,
            "max_replans": 8,
            "max_plans": 30,
            "timeout_seconds": 10.0,
            "action_guard": None,
            "critic": None,
            "perturbation": {"step": 2, "shift_metres": 0.08} if shift else None,
        },
        "policy_metadata": {
            "graph_disabled": disabled,
            "checkpoint_sha256": "a" * 64,
            "inference_seed": seed,
            "inference_noise": "gaussian",
            "denoising_steps": 10,
            "inference_precision": "float32",
        },
    }
    settings.update(changes)
    return recorded_run(directory, config, trajectory() if rows is None else rows, **settings)


def test_paired_graph_comparison_replays_outcomes_and_counts_disagreements(tmp_path, config):
    runs = []
    for seed, (on, off) in enumerate([(True, True), (True, False), (False, False)]):
        for disabled, succeeds in ((False, on), (True, off)):
            # All runs claim success. Only the full recording proves a stable release.
            rows = trajectory() if succeeds else trajectory()[:3]
            runs.append(
                graph_run(tmp_path / f"{seed}-{disabled}", config, seed, disabled, rows=rows)
            )
    report = aggregate(reversed(runs), compare_graph=True)
    assert report["score_mode"] == "verified_raw_measurements"
    assert report["started_runs"] == 6 and report["successful_runs"] == 3
    comparison = report["graph_comparison"]
    assert comparison["matched_pairs"] == 3 and comparison["unpaired_runs"] == 0
    (group,) = comparison["groups"]
    assert group["measurement_source"] == "cpu_measurement_fixture"
    assert group["enabled_success_rate"] == pytest.approx(2 / 3)
    assert group["disabled_success_rate"] == pytest.approx(1 / 3)
    assert group["delta_percentage_points"] == pytest.approx(100 / 3)
    assert group["enabled_only"] == group["both_succeeded"] == group["both_failed"] == 1
    assert group["disabled_only"] == 0
    assert [p["seed"] for p in group["pairs"]] == [0, 1, 2]
    assert group["pairs"][1]["enabled_path"] == str(runs[2])
    assert group["pairs"][1]["disabled_path"] == str(runs[3])
    assert "graph_comparison" not in aggregate(runs)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("execution_config", "max_steps", 101),
        ("execution_config", "execute_steps", 1),
        ("execution_config", "action_guard", "module:guard"),
        ("simulation_config", "stage_path", "different.usda"),
        ("task_config", "contact_force_min", 0.2),
        ("policy_metadata", "checkpoint_sha256", "b" * 64),
        ("policy_metadata", "inference_seed", 23),
        ("policy_metadata", "denoising_steps", 5),
        ("policy_metadata", "graph_disabled", False),
        (None, "graph_disabled", 1),
        (None, "seed", True),
        (None, "execution_config", None),
    ],
)
def test_paired_comparison_refuses_incompatible_records(tmp_path, config, section, key, value):
    on = graph_run(tmp_path / "on", config, 0, False)
    off = graph_run(tmp_path / "off", config, 0, True)
    raw = json.loads(off.read_text())
    (raw[section] if section else raw)[key] = value
    off.write_text(json.dumps(raw))
    report = aggregate([on, off], compare_graph=True)
    assert report["started_runs"] == 2
    assert report["graph_comparison"]["groups"] == []
    assert report["graph_comparison"]["unpaired_runs"] == 2
    assert all(run["unpaired_reason"] for run in report["runs"])


def test_unpaired_retries_and_failures_stay_in_overall_totals(tmp_path, config):
    paths = [
        graph_run(tmp_path / "on", config, 0, False),
        graph_run(tmp_path / "off", config, 0, True, task_success=False),
        graph_run(tmp_path / "retry", config, 0, True),
        graph_run(tmp_path / "solo", config, 1, True),
        graph_run(tmp_path / "started", config, 2, False, reason="incomplete"),
        graph_run(tmp_path / "corrupt", config, 2, True),
        recorded_run(tmp_path / "legacy", config, trajectory(), seed=3),
    ]
    (paths[5].parent / "scene-measurements.jsonl").write_text("broken")
    report = aggregate(paths, compare_graph=True)
    assert report["started_runs"] == 7 and report["successful_runs"] == 4
    assert report["incomplete_runs"] == report["verification_error_runs"] == 1
    assert report["graph_comparison"]["matched_pairs"] == 0
    assert report["graph_comparison"]["unpaired_runs"] == 7
    assert all(run["unpaired_reason"] == "duplicate_attempt" for run in report["runs"][:3])
    assert report["runs"][-1]["graph_disabled"] is None


def test_comparison_separates_sources_and_checks_initial_pose(tmp_path, config):
    shifted = [replace(trajectory()[0], object_position=(0.405, 0, 0.02)), *trajectory()[1:]]
    other = [replace(row, source="other_fixture") for row in trajectory()]
    runs = [
        graph_run(tmp_path / "on", config, 4, False),
        graph_run(tmp_path / "off", config, 4, True, rows=shifted),
        graph_run(tmp_path / "other-on", config, 4, False, rows=other, reason="error"),
        graph_run(tmp_path / "other-off", config, 4, True, rows=other),
    ]
    report = aggregate(runs, compare_graph=True)
    assert report["runs"][0]["unpaired_reason"] == "initial_pose_mismatch"
    (group,) = report["graph_comparison"]["groups"]
    assert group["measurement_source"] == "other_fixture"
    assert group["disabled_only"] == 1
    assert group["delta_percentage_points"] == -100


def test_graph_comparison_matches_shift_direction_and_keeps_early_failures(tmp_path, config):
    def disturbed(seed, disabled, dx):
        return graph_run(
            tmp_path / f"shift-{seed}-{disabled}",
            config,
            seed,
            disabled,
            scenario="target-shift",
            perturbation_applied=dx is not None,
            perturbation_offset_m=[dx, 0, 0] if dx is not None else None,
        )

    paths = [
        disturbed(0, False, 0.08),
        disturbed(0, True, -0.08),
        disturbed(1, False, -0.08),
        disturbed(1, True, None),
        graph_run(tmp_path / "on", config, 1, False),
        graph_run(tmp_path / "off", config, 1, True),
    ]
    report = aggregate(paths, compare_graph=True)
    assert report["runs"][0]["unpaired_reason"] == "perturbation_mismatch"
    assert not report["runs"][3]["success"]
    groups = {group["scenario"]: group for group in report["graph_comparison"]["groups"]}
    assert groups["nominal"]["both_succeeded"] == 1
    assert groups["target-shift"]["enabled_only"] == 1


def test_graph_comparison_keeps_distinct_checkpoints_in_separate_groups(tmp_path, config):
    paths = []
    for seed in (0, 1):
        for disabled in (False, True):
            path = graph_run(tmp_path / f"{seed}-{disabled}", config, seed, disabled)
            raw = json.loads(path.read_text())
            raw["policy_metadata"]["checkpoint_sha256"] = str(seed) * 64
            path.write_text(json.dumps(raw))
            paths.append(path)
    report = aggregate(paths, compare_graph=True)
    groups = report["graph_comparison"]["groups"]
    assert len({group["configuration_sha256"] for group in groups}) == 2
    assert all(group["matched_pairs"] == 1 for group in groups)


def test_replay_ignores_recorded_predicates_and_score_claims(config, tmp_path):
    rows = [sample(t / 10, cargo=(0.6, 0, 0.02)) for t in range(9)]
    path = tmp_path / "measurements.jsonl"
    path.write_text(
        "".join(
            json.dumps(
                {**asdict(row), "held": "supported", "at_tray": "supported", "task_success": True}
            )
            + "\n"
            for row in rows
        )
    )
    measured = replay_measurements(path, config)
    assert not measured["task_success"] and not measured["verified_grasp"]
    assert measured["measurement_samples"] == 9


def test_verified_aggregation_keeps_failures_and_separates_scenarios(config, tmp_path):
    good = recorded_run(tmp_path / "good", config, trajectory())
    false_claim = recorded_run(tmp_path / "false-claim", config, [sample(0), sample(0.1)])
    not_applied = recorded_run(
        tmp_path / "not-applied",
        config,
        trajectory(),
        scenario="target-shift",
        perturbation_applied=False,
    )
    disturbed = recorded_run(
        tmp_path / "disturbed",
        config,
        trajectory(),
        scenario="target-shift",
        perturbation_applied=True,
    )
    failed = recorded_run(
        tmp_path / "startup-error", config, [], reason="error", task_success=False
    )
    (failed.parent / "scene-measurements.jsonl").unlink()
    result = aggregate(
        [good, false_claim, not_applied, disturbed, failed], verify_measurements=True
    )
    assert result["started_runs"] == 5 and result["successful_runs"] == 2
    assert result["success_rate"] == 0.4 and result["error_runs"] == 1
    assert result["verification_error_runs"] == 1
    assert result["score_mode"] == "verified_raw_measurements"
    assert not result["runs"][1]["replayed_measurements"]["task_success"]
    assert result["runs"][2]["replayed_measurements"]["task_success"]
    assert not result["runs"][2]["success"]
    assert "verification_error" in result["runs"][-1]
    groups = {(g["scenario"], g["measurement_source"]): g for g in result["groups"]}
    assert groups[("target-shift", "cpu_measurement_fixture")]["success_rate"] == 0.5
    assert groups[("nominal", "cpu_measurement_fixture")]["success_rate"] == 0.5
    # Even reported-only mode must not credit an unapplied disturbance.
    assert aggregate([not_applied])["successful_runs"] == 0


@pytest.mark.parametrize(
    "fault", ["malformed", "missing_field", "nan", "duplicate", "source", "empty"]
)
def test_replay_rejects_invalid_measurements_with_location(config, tmp_path, fault):
    records = [asdict(row) for row in trajectory()]
    if fault == "missing_field":
        records[1].pop("source")
    elif fault == "nan":
        records[1]["timestamp"] = float("nan")
    elif fault == "duplicate":
        records[1] = records[0]
    elif fault == "source":
        records[1]["source"] = "other"
    data = "".join(json.dumps(row) + "\n" for row in records)
    if fault == "malformed":
        data = data.splitlines()[0] + "\n{\n"
    elif fault == "empty":
        data = ""
    path = tmp_path / "measurements.jsonl"
    path.write_text(data)
    with pytest.raises(ValueError, match="no scene measurements" if fault == "empty" else ":2:"):
        replay_measurements(path, config)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("support_force", True),
        ("finger_forces", [True, 2.0]),
        ("finger_forces", ["2", "2"]),
        ("timestamp", False),
    ],
)
def test_replay_requires_numbers_for_physical_measurements(config, tmp_path, field, value):
    rows = [asdict(row) for row in trajectory()]
    rows[0][field] = value
    path = tmp_path / "scene-measurements.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match=rf":1:.*{field}"):
        replay_measurements(path, config)


def test_scene_sample_normalizes_real_numeric_inputs_for_recording():
    row = sample(np.array(0.25), forces=(np.int64(2), Decimal("2.5")), support=np.float32(1.5))
    saved = json.loads(json.dumps(asdict(row)))
    assert saved["timestamp"] == 0.25
    assert saved["finger_forces"] == [2, 2.5]
    assert saved["support_force"] == 1.5


@pytest.mark.parametrize(
    "fault", ["digest", "count", "legacy_count", "truncated", "missing_config"]
)
def test_audit_failure_cannot_remove_a_run_from_the_denominator(config, tmp_path, fault):
    path = recorded_run(
        tmp_path / "run", config, trajectory(), measurement_source="isaac_ground_truth"
    )
    result = json.loads(path.read_text())
    if fault == "digest":
        result["scene_measurements"]["sha256"] = "wrong"
    elif fault == "count":
        result["scene_measurements"]["samples"] += 1
    elif fault == "legacy_count":
        result.pop("scene_measurements")
        result["physical_measurements"] = {"measurement_samples": 100}
    elif fault == "missing_config":
        result.pop("task_config")
    else:
        measurements = path.parent / "scene-measurements.jsonl"
        measurements.write_text("\n".join(measurements.read_text().splitlines()[:-1]) + "\n")
    path.write_text(json.dumps(result))
    score = aggregate([path], verify_measurements=True)
    assert score["started_runs"] == 1 and score["successful_runs"] == 0
    assert score["verification_error_runs"] == 1
    assert score["runs"][0]["measurement_source"] is None
    assert score["groups"][0]["measurement_source"] is None


def test_verified_source_comes_from_replay_even_if_the_summary_label_is_invalid(config, tmp_path):
    path = recorded_run(
        tmp_path / "run", config, trajectory(), physical_measurements={"measurement_source": 17}
    )
    verified = aggregate([path], verify_measurements=True)
    assert verified["successful_runs"] == 1
    assert verified["groups"][0]["measurement_source"] == "cpu_measurement_fixture"
    with pytest.raises(ValueError, match="provenance"):
        aggregate([path])


def test_replay_supports_existing_records_without_artifact_digest(config, tmp_path):
    path = recorded_run(tmp_path / "legacy", config, trajectory())
    result = json.loads(path.read_text())
    result.pop("scene_measurements")
    path.write_text(json.dumps(result))
    assert aggregate([path], verify_measurements=True)["successful_runs"] == 1


def test_result_symlinks_replay_their_own_runs_measurements(config, tmp_path):
    success = recorded_run(tmp_path / "success", config, trajectory())
    stalled = recorded_run(tmp_path / "stalled", config, [sample(0)])
    legacy = json.loads(stalled.read_text())
    legacy.pop("scene_measurements")
    stalled.write_text(json.dumps(legacy))

    success_link = tmp_path / "latest.json"
    success_link.symlink_to(success)
    stalled_link = success.parent / "other-result.json"
    stalled_link.symlink_to(stalled)
    report = aggregate([success_link, stalled_link], verify_measurements=True)
    assert report["verification_error_runs"] == 0
    assert [run["success"] for run in report["runs"]] == [True, False]
    assert report["runs"][1]["replayed_measurements"]["measurement_samples"] == 1
    assert report["runs"][0]["path"] == str(success_link)
    with pytest.raises(ValueError, match="distinct"):
        aggregate([success, success_link], verify_measurements=True)


@pytest.mark.parametrize("mode", ["--verify-measurements", "--compare-graph"])
def test_evaluation_cli_does_not_import_torch_or_isaac(config, tmp_path, mode):
    on = graph_run(tmp_path / "on", config, 0, False)
    off = graph_run(tmp_path / "off", config, 0, True, rows=trajectory()[:3])
    output = tmp_path / "score.json"
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from grounded_vla.benchmarks.isaac_pick_place import main; "
                "main(); assert 'torch' not in sys.modules; assert 'isaacsim' not in sys.modules"
            ),
            str(on),
            str(off),
            mode,
            "--out",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(output.read_text())
    assert report["successful_runs"] == 1
    if mode == "--compare-graph":
        assert report["graph_comparison"]["matched_pairs"] == 1


def test_abrupt_exit_during_startup_leaves_a_countable_result(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("PYTHONPATH", str(root / "src"), prepend=os.pathsep)
    (tmp_path / "isaacsim.py").write_text(
        "import os\ndef SimulationApp(options):\n    os._exit(23)\n"
    )
    out = tmp_path / "run"
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "grounded_vla.pick_place_cli",
            str(root / "configs/isaac-pick-place.example.json"),
            str(root / "configs/pick-place.example.json"),
            "--no-critic",
            "--scenario",
            "target-shift",
            "--seed",
            "7",
            "--out",
            str(out),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert process.returncode == 23, process.stderr
    path = out / "result.json"
    result = json.loads(path.read_text())
    assert result["reason"] == "incomplete" and result["task_success"] is False
    assert result["seed"] == 7 and result["scenario"] == "target-shift"
    assert result["execution_config"]["perturbation"] == {"step": 10, "shift_metres": 0.08}
    report = aggregate([path], verify_measurements=True)
    assert report["started_runs"] == report["incomplete_runs"] == 1
    assert report["successful_runs"] == report["verification_error_runs"] == 0


@pytest.mark.parametrize("verify", [False, True])
def test_incomplete_run_counts_even_with_a_successful_partial_recording(config, tmp_path, verify):
    good = recorded_run(
        tmp_path / "good", config, trajectory(), measurement_source="cpu_measurement_fixture"
    )
    partial = recorded_run(
        tmp_path / "partial",
        config,
        trajectory(),
        reason="incomplete",
        measurement_source="isaac_ground_truth",
    )
    report = aggregate([good, partial], verify_measurements=verify)
    assert report["success_rate"] == 0.5
    assert report["started_runs"] == 2 and report["incomplete_runs"] == 1
    assert report["error_runs"] == report["verification_error_runs"] == 0
    group = next(g for g in report["groups"] if g["measurement_source"] is None)
    assert group["started_runs"] == group["incomplete_runs"] == 1
    assert report["runs"][1]["success"] is False
    assert "replayed_measurements" not in report["runs"][1]


def test_interrupted_result_write_preserves_published_json(tmp_path, monkeypatch):
    from grounded_vla import pick_place_cli

    path = tmp_path / "result.json"
    started = {"reason": "incomplete", "task_success": False}
    pick_place_cli._write_result(path, started)

    def fail_during_write(result, stream, **kwargs):
        stream.write('{"reason":')
        stream.flush()
        assert json.loads(path.read_text()) == started
        raise OSError("interrupted write")

    monkeypatch.setattr(json, "dump", fail_during_write)
    with pytest.raises(OSError, match="interrupted write"):
        pick_place_cli._write_result(path, {"reason": "no_plan", "task_success": True})
    assert json.loads(path.read_text()) == started
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("fail_read", [False, True])
def test_run_cli_saves_replayable_measurements_and_digest(config, tmp_path, monkeypatch, fail_read):
    from grounded_vla import pick_place_cli
    from grounded_vla.backends import isaacsim, openpi

    env = ReplayEnvironment(trajectory())
    reader = ReplayReader(env)
    client = Client()
    sim = isaacsim.IsaacSimConfig(
        stage_path="fixture.usda",
        robot_prim_path="/World/Robot",
        camera_paths={"base_0_rgb": "/World/Camera"},
        joint_names=tuple(f"q{i}" for i in range(9)),
        lower_limits=(-3,) * 9,
        upper_limits=(3,) * 9,
        max_joint_step=(0.1,) * 9,
        physics_dt=0.1,
        steps_per_action=1,
    )
    client.metadata["action_convention"] = sim.action_convention
    client.metadata["graph_disabled"] = True
    closed = []
    client.close = lambda: closed.append("client")
    monkeypatch.setitem(
        sys.modules,
        "isaacsim",
        SimpleNamespace(
            SimulationApp=lambda options: SimpleNamespace(close=lambda: closed.append("app"))
        ),
    )
    monkeypatch.setattr(openpi, "OpenPiTransport", lambda *args, **kwargs: client)
    monkeypatch.setattr(IsaacSceneReader, "attach", lambda *args: reader)

    def create_environment(config, *, scene_setup, action_guard):
        scene_setup(None, None)
        return env

    monkeypatch.setattr(isaacsim.IsaacSimEnvironment, "from_config", create_environment)
    if fail_read:
        original_read = reader.read

        def read(observation):
            if env.index == 3:
                raise RuntimeError("scene read failed")
            return original_read(observation)

        reader.read = read
    sim_path, task_path, out = tmp_path / "sim.json", tmp_path / "task.json", tmp_path / "run"
    sim_path.write_text(json.dumps(asdict(sim)))
    task_path.write_text(json.dumps(asdict(config)))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "grounded-vla-pick-place",
            str(sim_path),
            str(task_path),
            "--out",
            str(out),
            "--no-critic",
            "--max-steps",
            "8",
            "--execute-steps",
            "3",
        ],
    )
    if fail_read:
        with pytest.raises(RuntimeError, match="scene read failed"):
            pick_place_cli.main()
    else:
        pick_place_cli.main()
    assert env.paused and closed == ["client", "app"]
    result = json.loads((out / "result.json").read_text())
    assert result["graph_disabled"] is True
    assert result["execution_config"]["max_steps"] == 8
    assert result["execution_config"]["execute_steps"] == 3
    assert result["execution_config"]["perturbation"] is None
    measurements = (out / "scene-measurements.jsonl").read_bytes()
    assert result["scene_measurements"]["sha256"] == hashlib.sha256(measurements).hexdigest()
    assert result["scene_measurements"]["samples"] == (3 if fail_read else 9)
    audited = aggregate([out / "result.json"], verify_measurements=True)
    assert audited["incomplete_runs"] == 0
    assert audited["error_runs"] == int(fail_read)
    assert audited["verification_error_runs"] == 0
    assert audited["successful_runs"] == (0 if fail_read else 1)
