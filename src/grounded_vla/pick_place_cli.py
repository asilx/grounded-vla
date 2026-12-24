"""Run grounded pick/place in an authored Isaac scene using measured oracle evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from contextlib import closing
from dataclasses import asdict
from pathlib import Path


def _write_result(path, summary):
    """Publish a complete JSON file for readers polling this rollout directory."""
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _attach_scene(sim_config, task_config, *, action_guard=None):
    from grounded_vla.backends.isaacsim import IsaacSimEnvironment
    from grounded_vla.perception.isaac_scene import IsaacSceneReader

    attached = {}

    def setup_scene(world, robot):
        attached["reader"] = IsaacSceneReader.attach(task_config, world, sim_config.joint_names)

    environment = IsaacSimEnvironment.from_config(
        sim_config, scene_setup=setup_scene, action_guard=action_guard
    )
    return environment, attached["reader"]


def _inspect_scene(environment, reader, sim_config, task_config, report):
    from grounded_vla.perception.isaac_scene import validate_initial_sample

    observation = environment.observe()
    report["observation"] = {
        "timestamp": observation.timestamp,
        "joint_positions": dict(
            zip(sim_config.joint_names, observation.state.tolist(), strict=True)
        ),
        "camera_shapes": {name: list(image.shape) for name, image in observation.images.items()},
    }
    sample = reader.read(observation)
    report["measurement"] = asdict(sample)
    report["gripper_width_m"] = sample.width
    validate_initial_sample(sample, task_config)
    sim_config.validate_measured_joint_limits(observation.state)
    return observation, sample


def _check_policy(args, environment, task_config, observation, sample, report):
    """Request the first grounded proposal while physics remains paused."""
    from grounded_vla.backends.openpi import OpenPiTransport
    from grounded_vla.execution import ChunkBinding
    from grounded_vla.grounding.pick_place import PickPlaceGrounder
    from grounded_vla.simulation import CanonicalSimPolicy
    from grounded_vla.tasks.pick_place import PickPlacePlanner

    view = PickPlaceGrounder(task_config).ingest(sample)
    plan = PickPlacePlanner(task_config)(view, observation, None)
    if plan is None or plan.contract.skill != "pick":
        raise ValueError("Expected an initial pick contract for policy inference")
    binding = ChunkBinding.capture("policy-check", plan, view, observation.timestamp)
    report.update(
        contract=plan.contract.key,
        prompt=plan.prompt,
        graph_schema_id=view.snapshot.graph["schema_id"],
        graph_digest=binding.graph_digest,
        execute_steps=args.execute_steps,
        action_guard=args.action_guard,
        stage="connection",
    )
    with closing(OpenPiTransport(args.uri, timeout=args.timeout)) as client:
        report["stage"] = "policy_metadata"
        policy = CanonicalSimPolicy(client, environment.config)
        report["graph_disabled"] = policy.graph_disabled
        report["policy_graph_schema_id"] = policy.meta["graph_schema_id"]
        report["policy_horizon"] = policy.max_horizon
        if not 1 <= args.execute_steps <= policy.max_horizon:
            raise ValueError("execute_steps must be within the policy horizon")
        report["stage"] = "graph"
        policy.validate_graph(view.snapshot, observation.timestamp)
        report["stage"] = "inference"
        actions = policy.infer(observation, view.snapshot, plan.prompt)
        report["proposed_steps"] = len(actions)
        report["first_target"] = dict(
            zip(environment.config.joint_names, actions[0].tolist(), strict=True)
        )
        report["stage"] = "resume_hold"
        environment.validate_hold()
        report["stage"] = "first_target"
        environment.validate_action(actions[0])
        report["stage"] = "cleanup"


def _run_check(args, sim_config, task_config, out):
    """Inspect one observation and optionally one policy response without executing actions."""
    from grounded_vla.isaacsim_cli import _callable

    kind = "policy" if args.check_policy else "scene"
    path = out / f"{kind}-check.json"
    report = {
        "format": f"grounded-vla-pick-place-{kind}-check-v1",
        "ready": False,
        "simulation_config": asdict(sim_config),
        "task_config": asdict(task_config),
    }
    if args.check_policy:
        report.update(stage="scene", submitted_actions=0)
    try:
        from isaacsim import SimulationApp

        with closing(SimulationApp({"headless": not args.gui})):
            environment, reader = _attach_scene(
                sim_config,
                task_config,
                action_guard=_callable(args.action_guard) if args.action_guard else None,
            )
            try:
                observation, sample = _inspect_scene(
                    environment, reader, sim_config, task_config, report
                )
            finally:
                environment.pause()
            if args.check_policy:
                report["stage"] = "grounding"
                _check_policy(args, environment, task_config, observation, sample, report)
        if args.check_policy:
            report["stage"] = "complete"
        report["ready"] = True
    except BaseException as exc:
        report.update(error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        _write_result(path, report)
    print(f"Wrote pick/place {kind} check to {path}")


def add_rollout_arguments(parser):
    """Use the same control budgets and critic choices for single and paired runs."""
    parser.add_argument("simulation_config")
    parser.add_argument("task_config")
    parser.add_argument("--uri", default="ws://localhost:8000")
    parser.add_argument("--out", required=True)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--perturb-step", type=int, default=10)
    parser.add_argument("--shift-metres", type=float, default=0.08)
    parser.add_argument("--max-steps", type=int, default=4000)
    parser.add_argument("--execute-steps", type=int, default=3)
    parser.add_argument("--max-replans", type=int, default=8)
    parser.add_argument("--max-plans", type=int, default=30)
    parser.add_argument("--timeout", type=float, default=10)
    parser.add_argument("--action-guard", help="module:function(state, target); raises to veto")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--critic-checkpoint")
    mode.add_argument("--no-critic", action="store_true")
    parser.add_argument("--critic-device", default="cpu")
    parser.add_argument("--critic-camera", default="base_0_rgb")
    parser.add_argument("--record-critic-context", action="store_true")
    return mode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = add_rollout_arguments(parser)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scenario", choices=("nominal", "target-shift"), default="nominal")
    mode.add_argument(
        "--check-scene",
        action="store_true",
        help="Check initial scene measurements without a policy",
    )
    mode.add_argument(
        "--check-policy",
        action="store_true",
        help="Check one grounded policy response and its first target without applying commands",
    )
    args = parser.parse_args()
    if args.check_scene and (
        args.scenario != "nominal" or args.record_critic_context or args.action_guard
    ):
        parser.error(
            "--check-scene cannot apply a disturbance, record critic context or run an action guard"
        )
    if args.check_policy and (args.scenario != "nominal" or args.record_critic_context):
        parser.error("--check-policy cannot apply a disturbance or record critic context")
    if not args.check_scene and args.seed < 0:
        parser.error("Invalid seed")
    sim_config, task_config = load_configs(parser, args, check_scene=args.check_scene)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    if args.check_scene or args.check_policy:
        _run_check(args, sim_config, task_config, out)
        return
    summary = start_rollout(args, sim_config, task_config, out)
    run_rollout(args, sim_config, task_config, out, summary)


def load_configs(parser, args, *, check_scene=False):
    from grounded_vla.backends.isaacsim import IsaacSimConfig
    from grounded_vla.perception.isaac_scene import PickPlaceConfig

    sim_config = IsaacSimConfig.load(args.simulation_config)
    task_config = PickPlaceConfig.load(args.task_config)
    if sim_config.control_period_seconds > task_config.max_sample_gap:
        parser.error("Control period exceeds the task's maximum sample interval")
    if not check_scene and (
        args.perturb_step < 1
        or not 0 < args.shift_metres <= 0.2
        or args.max_steps < 1
        or args.execute_steps < 1
        or args.max_replans < 0
        or args.max_plans < 1
        or not math.isfinite(args.timeout)
        or args.timeout <= 0
    ):
        parser.error("Invalid budgets, timeout or perturbation magnitude (0, 0.2] m")
    return sim_config, task_config


def start_rollout(args, sim_config, task_config, out, *, episode_timeout=None):
    """Publish an incomplete attempt before launching the simulator."""
    summary = {
        "format": "grounded-vla-pick-place-v1",
        "seed": args.seed,
        "scenario": args.scenario,
        "scope": "Isaac simulator-oracle grounding; no learned perception or safety claim",
        "recording_source": "policy_rollout_with_measured_inspection_holds_not_expert",
        "simulation_config": asdict(sim_config),
        "task_config": asdict(task_config),
        "critic_checkpoint": args.critic_checkpoint,
        "execution_config": {
            "max_steps": args.max_steps,
            "execute_steps": args.execute_steps,
            "max_plans": args.max_plans,
            "max_replans": args.max_replans,
            "timeout_seconds": args.timeout,
            "action_guard": args.action_guard,
            "critic": None,
            "perturbation": (
                {"step": args.perturb_step, "shift_metres": args.shift_metres}
                if args.scenario == "target-shift"
                else None
            ),
        },
        "task_success": False,
        "reason": "incomplete",
        "perturbation_applied": False,
    }
    if episode_timeout is not None:
        summary["execution_config"]["episode_timeout_seconds"] = episode_timeout
    _write_result(out / "result.json", summary)
    return summary


def run_rollout(args, sim_config, task_config, out, summary, *, expected_policy=None):
    result_path = out / "result.json"
    app = environment = client = recorder = critic_recorder = executor = None
    grounder = planner = evaluator = None
    try:
        # Kit starts before importing any Isaac extensions or the torch modules.
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": not args.gui})
        import numpy as np

        from grounded_vla.backends.openpi import OpenPiTransport
        from grounded_vla.benchmarks.isaac_pick_place import PickPlaceEvaluator
        from grounded_vla.isaacsim_cli import _callable
        from grounded_vla.simulation import CanonicalSimPolicy
        from grounded_vla.tasks.pick_place import build_pick_place
        from grounded_vla.training.recording import CriticObservationRecorder, EpisodeRecorder

        environment, reader = _attach_scene(
            sim_config,
            task_config,
            action_guard=_callable(args.action_guard) if args.action_guard else None,
        )
        client = OpenPiTransport(args.uri, timeout=args.timeout)
        canonical = CanonicalSimPolicy(client, sim_config)
        summary["policy_metadata"] = canonical.meta
        summary["graph_disabled"] = canonical.graph_disabled
        if expected_policy is not None:
            from grounded_vla.benchmarks.graph_comparison import policy_identity

            policy_identity(canonical.meta, expected_policy["graph_disabled"])
            if canonical.meta != expected_policy:
                raise ValueError("Policy metadata differs from the planned benchmark session")
        evaluator = PickPlaceEvaluator(task_config)
        executor, policy, grounder, planner = build_pick_place(
            task_config,
            reader,
            canonical,
            evaluator=evaluator,
        )
        recorder = EpisodeRecorder(policy.meta["graph_schema_id"])
        if args.record_critic_context:
            critic_recorder = CriticObservationRecorder(policy.meta["graph_schema_id"])
        monitor = None
        if args.critic_checkpoint:
            from grounded_vla.learning.temporal_vit import TemporalMonitor, ViTWindowPredictor
            from grounded_vla.training.runtime import sha256

            if args.critic_camera not in sim_config.camera_paths:
                raise ValueError("Monitor camera is not configured")
            summary["execution_config"]["critic"] = {
                "checkpoint_sha256": sha256(args.critic_checkpoint),
                "camera": args.critic_camera,
                "device": args.critic_device,
            }
            predictor = ViTWindowPredictor(
                args.critic_checkpoint,
                device=args.critic_device,
                expected_camera=args.critic_camera,
                expected_period=sim_config.control_period_seconds,
            )
            monitor = TemporalMonitor(
                predictor,
                window_size=predictor.config.max_frames,
                period=sim_config.control_period_seconds,
            )
        original_step = environment.step
        submitted = 0
        rng = np.random.default_rng(args.seed)

        def step(action):
            nonlocal submitted
            # A controlled disturbance BEFORE stepping: the resulting cameras,
            # joints and scene measurements refer to the same subsequent tick.
            if args.scenario == "target-shift" and submitted == args.perturb_step - 1:
                positions, orientations = reader.cargo.get_world_poses()
                positions = np.asarray(positions).copy()
                offset = np.array([args.shift_metres * rng.choice((-1, 1)), 0, 0])
                positions[0] += offset
                reader.cargo.set_world_poses(positions=positions, orientations=orientations)
                reader.cargo.set_velocities(np.zeros((1, 6), dtype=np.float32))
                summary["perturbation_applied"] = True
                summary["perturbation_offset_m"] = offset.tolist()
                executor.journal.append(
                    "benchmark_disturbance",
                    before_action=submitted + 1,
                    timestamp=float(environment.world.current_time),
                    offset_m=offset.tolist(),
                )
            observation = original_step(action)
            submitted += 1
            return observation

        # One action predates this exogenous disturbance. Cancellation is checked
        # at the next observation; this benchmark does not claim zero-latency detection.
        environment.step = step
        result = executor.run(
            environment,
            policy,
            max_steps=args.max_steps,
            execute_steps=args.execute_steps,
            max_replans=args.max_replans,
            max_plans=args.max_plans,
            monitor=monitor,
            monitor_camera=args.critic_camera,
            recorder=recorder,
            record_critic_context=args.record_critic_context,
            critic_recorder=critic_recorder,
        )
        summary.update(asdict(result))
        summary.update(evaluator.result())
        summary["planner_stop_reason"] = planner.stop_reason
        summary["pick_attempts"] = planner.pick_attempts
        from grounded_vla.belief import Atom, Truth

        summary["task_success"] = bool(
            evaluator.success
            and grounder.latest is not None
            and grounder.belief.query(
                Atom("at_tray", task_config.object_id), grounder.latest.timestamp
            ).truth
            == Truth.SUPPORTED
            and (args.scenario == "nominal" or summary["perturbation_applied"])
        )
    except BaseException as exc:
        summary.update(
            reason="error", task_success=False, error_type=type(exc).__name__, error=str(exc)
        )
        raise
    finally:
        # Preserve a failure result even if a partial recording cannot be saved.
        try:
            if environment is not None:
                environment.pause()
            if grounder is not None:
                digest = hashlib.sha256()
                with (out / "scene-measurements.jsonl").open("wb") as stream:
                    for row in grounder.records:
                        line = (json.dumps(row, allow_nan=False) + "\n").encode("utf-8")
                        stream.write(line)
                        digest.update(line)
                summary["scene_measurements"] = {
                    "sha256": digest.hexdigest(),
                    "samples": len(grounder.records),
                }
            if executor is not None:
                executor.journal.save(out / "execution-trace.jsonl")
            if evaluator is not None:
                summary["physical_measurements"] = evaluator.result()
            for recording, filename in (
                (recorder, "episode.npz"),
                (critic_recorder, "critic-observations.npz"),
            ):
                if recording is not None and recording.frames:
                    recording.save(out / filename)
        except BaseException as exc:
            summary.update(reason="error", task_success=False, artifact_error=str(exc))
            raise
        finally:
            try:
                _write_result(result_path, summary)
            finally:
                try:
                    if client is not None:
                        client.close()
                finally:
                    if app is not None:
                        app.close()
    print(f"Wrote measured pick/place result to {out}")


if __name__ == "__main__":
    main()
