"""Run paired graph ablations against a single seeded benchmark server."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
from pathlib import Path
from urllib.parse import urlsplit

from grounded_vla import pick_place_cli as rollout
from grounded_vla.backends.openpi import OpenPiTransport
from grounded_vla.benchmarks.graph_comparison import policy_identity
from grounded_vla.benchmarks.graph_session import MAX_SEED, session_path, session_settings
from grounded_vla.benchmarks.isaac_pick_place import aggregate
from grounded_vla.simulation import CanonicalSimPolicy

SCENARIOS = ("nominal", "target-shift")


def _plan(args):
    return {
        "format": "grounded-vla-graph-benchmark-v1",
        "episode_timeout_seconds": args.episode_timeout,
        "attempts": [
            {
                "scenario": scenario,
                "seed": seed,
                "graph_disabled": disabled,
                "directory": f"{scenario}-{seed}-graph-{'off' if disabled else 'on'}",
            }
            for scenario in args.scenarios
            for seed in args.seeds
            for disabled in (False, True)
        ],
    }


def _preflight(args, sim_config):
    """Check both routes without sending images or consuming any policy samples."""
    seed = args.seeds[0]
    common = None
    for disabled in (False, True):
        uri = args.uri + session_path(seed, disabled)
        with OpenPiTransport(uri, timeout=args.timeout) as client:
            policy = CanonicalSimPolicy(client, sim_config)
            if args.execute_steps > policy.max_horizon:
                raise ValueError("execute_steps exceeds the policy horizon")
            for key, value in session_settings(seed, disabled).items():
                if policy.meta.get(key) != value:
                    raise ValueError(f"Expected --graph-benchmark server with matching {key}")
            metadata, _ = policy_identity(policy.meta, disabled)
            if common is not None and metadata != common:
                raise ValueError("Both graph modes must identify the same trained policy")
            common = metadata
    return common


def _launch(args, sim, task, directory, summary, expected):
    # Isaac Kit must start in a fresh interpreter for every episode.
    process = multiprocessing.get_context("spawn").Process(
        target=rollout.run_rollout,
        args=(args, sim, task, directory, summary),
        kwargs={"expected_policy": expected},
    )
    process.start()
    try:
        process.join(args.episode_timeout)
        timed_out = process.is_alive()
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
            if process.is_alive():
                process.kill()
                process.join()
    return process.exitcode, timed_out


def _run(args, sim, task, plan, out):
    common = _preflight(args, sim)
    plan["policy"] = common
    out.mkdir(parents=True, exist_ok=False)
    manifest = out / "manifest.json"
    rollout._write_result(manifest, plan)
    paths = []
    try:
        for attempt in plan["attempts"]:
            seed, disabled = attempt["seed"], attempt["graph_disabled"]
            directory = out / attempt["directory"]
            print(f"Running {directory}", flush=True)
            directory.mkdir()
            options = argparse.Namespace(**vars(args))
            options.seed, options.scenario = seed, attempt["scenario"]
            options.uri = args.uri + session_path(seed, disabled)
            expected = {**common, **session_settings(seed, disabled)}
            summary = rollout.start_rollout(
                options, sim, task, directory, episode_timeout=args.episode_timeout
            )
            result = directory / "result.json"
            paths.append(result)
            code, timed_out = _launch(options, sim, task, directory, summary, expected)
            attempt.update(exit_code=code, timed_out=timed_out)
            if code or timed_out:
                # A crash during simulator shutdown can follow a published success.
                record = json.loads(result.read_text())
                if record["reason"] not in ("error", "incomplete"):
                    record.update(
                        reason="error", task_success=False, error="Rollout process failed"
                    )
                    rollout._write_result(result, record)
            rollout._write_result(manifest, plan)
    finally:
        if paths:
            report = aggregate(paths, compare_graph=True)
            rollout._write_result(out / "comparison.json", report)
    comparison = report["graph_comparison"]
    print(
        f"{comparison['matched_pairs']} matched pairs, {comparison['unpaired_runs']} unpaired "
        f"attempts. See {out / 'comparison.json'}"
    )
    if report["error_runs"] or comparison["unpaired_runs"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    rollout.add_rollout_arguments(parser)
    parser.add_argument("--seeds", type=int, nargs="+", action="extend", required=True)
    parser.add_argument("--scenarios", nargs="+", action="extend", choices=SCENARIOS)
    parser.add_argument(
        "--episode-timeout", type=float, default=3600, help="Wall-clock seconds per Isaac process"
    )
    parser.add_argument("--dry-run", action="store_true", help="Print plan without starting runs")
    args = parser.parse_args()
    args.scenarios = args.scenarios or SCENARIOS
    if len(set(args.seeds)) != len(args.seeds) or not all(0 <= s <= MAX_SEED for s in args.seeds):
        parser.error("Provide distinct unsigned 32-bit seeds")
    if len(set(args.scenarios)) != len(args.scenarios):
        parser.error("Provide distinct scenarios")
    if "target-shift" in args.scenarios and args.perturb_step > args.max_steps:
        parser.error("The target shift must fall within the step budget")
    if not math.isfinite(args.episode_timeout) or args.episode_timeout <= 0:
        parser.error("Provide a finite positive episode timeout")
    uri = urlsplit(args.uri)
    if (
        uri.scheme not in ("ws", "wss")
        or not uri.hostname
        or uri.path not in ("", "/")
        or uri.query
        or uri.fragment
    ):
        parser.error("Use the policy server root ws://host:port or wss://host:port")
    args.uri = args.uri.rstrip("/")
    sim, task = rollout.load_configs(parser, args)
    plan = _plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    out = Path(args.out)
    if out.exists():
        parser.error("Choose a new benchmark output directory")
    _run(args, sim, task, plan, out)


if __name__ == "__main__":
    main()
