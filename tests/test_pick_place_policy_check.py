"""First-proposal checks using CPU measurements and a policy transport double."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from grounded_vla import pick_place_cli
from grounded_vla.backends import openpi
from grounded_vla.backends.isaacsim import IsaacSimConfig, IsaacSimEnvironment
from grounded_vla.benchmarks.isaac_pick_place import aggregate
from grounded_vla.perception.isaac_scene import SceneSample

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def probe(tmp_path, monkeypatch):
    sim_path = CONFIGS / "isaac-pick-place.example.json"
    config = IsaacSimConfig.load(sim_path)
    out = tmp_path / "probe"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "grounded-vla-pick-place",
            str(sim_path),
            str(CONFIGS / "pick-place.example.json"),
            "--check-policy",
            "--out",
            str(out),
        ],
    )
    app, world, robot, camera = Mock(), Mock(current_time=0.25), Mock(), Mock()
    monkeypatch.setitem(sys.modules, "isaacsim", SimpleNamespace(SimulationApp=lambda options: app))
    state = np.array([0, -0.4, 0, -2.2, 0, 1.8, 0.8, 0.02, 0.02], dtype=np.float32)
    robot.dof_names = config.joint_names
    robot.get_joint_positions.return_value = state
    camera.get_current_frame.return_value = {
        "rgba": np.full((224, 224, 4), 71, np.uint8),
        "rendering_time": world.current_time,
    }
    reader = Mock()
    reader.read.return_value = SceneSample(
        world.current_time,
        (0.45, 0, 0.42),
        (0.3, 0, 0.6),
        (0.45, 0.15, 0.42),
        (1, 0, 0, 0),
        (0.02, 0.02),
        (0, 0),
        0.8,
        source="cpu_fixture",
    )

    def attach(sim, task, *, action_guard=None):
        environment = IsaacSimEnvironment(
            sim,
            world,
            robot,
            {"base_0_rgb": camera},
            action_factory=Mock(),
            action_guard=action_guard,
        )
        return environment, reader

    monkeypatch.setattr(pick_place_cli, "_attach_scene", attach)
    client = Mock()
    client.metadata = {
        "input_preset": "canonical",
        "action_convention": config.action_convention,
        "state_dim": 9,
        "action_dim": 9,
        "control_period_seconds": config.control_period_seconds,
        "graph_required": True,
        "graph_schema_id": "grounded-vla-belief-v1",
        "graph_feature_dim": 26,
        "graph_relation_types": 8,
        "action_horizon": 3,
    }
    actions = np.tile(state, (3, 1))
    actions[0, 0] = 0.01
    client.infer.return_value = {"actions": actions}
    connect = Mock(return_value=client)
    monkeypatch.setattr(openpi, "OpenPiTransport", connect)
    yield SimpleNamespace(
        out=out,
        client=client,
        connect=connect,
        reader=reader,
        state=state,
        actions=actions,
    )
    robot.apply_action.assert_not_called()
    world.step.assert_not_called()
    world.play.assert_not_called()
    world.reset.assert_not_called()
    if connect.called and connect.side_effect is None:
        client.close.assert_called_once_with()
    if out.exists():
        world.pause.assert_called_once_with()
        app.close.assert_called_once_with()
        assert list(out.iterdir()) == [out / "policy-check.json"]


@pytest.mark.parametrize("disabled", [True, False, None])
def test_policy_check_uses_grounded_first_request_without_submitting_commands(probe, disabled):
    if disabled is not None:
        probe.client.metadata["graph_disabled"] = disabled
    sys.argv.extend(["--uri", "ws://localhost:9123", "--timeout", "2"])
    pick_place_cli.main()
    probe.reader.read.assert_called_once()
    probe.connect.assert_called_once_with("ws://localhost:9123", timeout=2)
    probe.client.infer.assert_called_once()
    payload = probe.client.infer.call_args.args[0]
    np.testing.assert_array_equal(payload["state"], probe.state)
    assert payload["images"]["base_0_rgb"].shape == (224, 224, 3)
    assert np.all(payload["images"]["base_0_rgb"] == 71)
    assert payload["prompt"] == "Open the gripper, grasp the red cube, and lift it upright."
    assert payload["graph"]["features"].shape == (3, 26)
    np.testing.assert_allclose(payload["graph"]["features"][0, :3], [0.45, 0, 0.42])
    path = probe.out / "policy-check.json"
    report = json.loads(path.read_text())
    assert report["ready"] and report["stage"] == "complete"
    assert report["contract"] == "pick:cargo" and report["prompt"] == payload["prompt"]
    assert report["graph_schema_id"] == payload["graph"]["schema_id"]
    assert report["graph_disabled"] is disabled
    assert report["proposed_steps"] == 3 and report["submitted_actions"] == 0
    assert report["first_target"]["panda_joint1"] == pytest.approx(0.01)
    assert report["measurement"]["source"] == "cpu_fixture"
    with pytest.raises(ValueError, match="Unknown pick/place result format"):
        aggregate([path])


@pytest.mark.parametrize(
    ("fault", "error", "stage", "requests"),
    [
        ("scene", "rest on the support", "scene", 0),
        ("connection", "server unavailable", "connection", 0),
        ("order", "action_convention", "policy_metadata", 0),
        ("horizon", "policy horizon", "policy_metadata", 0),
        ("schema", "Graph schema", "graph", 0),
        ("malformed", "Invalid policy action", "inference", 1),
        ("joint_limit", "panda_joint4", "first_target", 1),
        ("max_step", "panda_joint1", "first_target", 1),
    ],
)
def test_policy_check_preserves_rejection_diagnostics(probe, fault, error, stage, requests):
    if fault == "scene":
        probe.reader.read.return_value = replace(probe.reader.read.return_value, support_force=0)
    elif fault == "connection":
        probe.connect.side_effect = openpi.PolicyBackendError("server unavailable")
    elif fault == "order":
        probe.client.metadata["action_convention"] = "different_order"
    elif fault == "horizon":
        probe.client.metadata["action_horizon"] = 2
    elif fault == "schema":
        probe.client.metadata["graph_schema_id"] = "swapped-axes"
    elif fault == "malformed":
        probe.client.infer.return_value = {"actions": [[False] + [0.0] * 8]}
    elif fault == "joint_limit":
        probe.actions[0, 3] = 0
    elif fault == "max_step":
        probe.actions[0, 0] = 0.1
    with pytest.raises((ValueError, openpi.PolicyBackendError), match=error):
        pick_place_cli.main()
    assert probe.client.infer.call_count == requests
    if fault == "scene":
        probe.connect.assert_not_called()
    report = json.loads((probe.out / "policy-check.json").read_text())
    assert not report["ready"] and error in report["error"]
    assert report["stage"] == stage and report["submitted_actions"] == 0
    if fault in {"joint_limit", "max_step"}:
        assert error in report["first_target"]


@pytest.mark.parametrize("reject_hold", [True, False])
def test_guard_can_veto_resume_hold_or_first_target(probe, monkeypatch, reject_hold):
    def guard(state, target):
        if np.array_equal(state, target) == reject_hold:
            raise RuntimeError("guard veto")

    veto = Mock(side_effect=guard)
    monkeypatch.setattr(sys.modules[__name__], "veto", veto, raising=False)
    sys.argv.extend(["--action-guard", f"{__name__}:veto"])
    with pytest.raises(RuntimeError, match="guard veto"):
        pick_place_cli.main()
    assert veto.call_count == (1 if reject_hold else 2)
    report = json.loads((probe.out / "policy-check.json").read_text())
    assert not report["ready"] and report["error"] == "guard veto"
    assert report["stage"] == ("resume_hold" if reject_hold else "first_target")


@pytest.mark.parametrize("args", [["--scenario", "target-shift"], ["--record-critic-context"]])
def test_policy_check_rejects_rollout_only_options(probe, args):
    sys.argv.extend(args)
    with pytest.raises(SystemExit) as exc:
        pick_place_cli.main()
    assert exc.value.code == 2 and not probe.out.exists()
    probe.connect.assert_not_called()
