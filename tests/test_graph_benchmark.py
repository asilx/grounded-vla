"""CPU tests of paired rollout orchestration. No Isaac or trained model is needed."""

import argparse
import json
import sys
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest

from grounded_vla import pick_place_cli
from grounded_vla.backends import openpi
from grounded_vla.backends.isaacsim import IsaacSimConfig
from grounded_vla.benchmarks import graph_benchmark as benchmark
from grounded_vla.benchmarks.graph_session import parse_session_path, session_settings
from grounded_vla.perception.isaac_scene import PickPlaceConfig, SceneSample
from grounded_vla.training import serve

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SIM = CONFIGS / "isaac-pick-place.example.json"


@pytest.fixture
def batch(monkeypatch, tmp_path):
    out = tmp_path / "paired"
    sim = IsaacSimConfig.load(SIM)
    metadata = {
        "input_preset": "canonical",
        "action_convention": sim.action_convention,
        "state_dim": 9,
        "action_dim": 9,
        "control_period_seconds": sim.control_period_seconds,
        "graph_required": True,
        "graph_schema_id": "grounded-vla-belief-v1",
        "graph_feature_dim": 26,
        "graph_relation_types": 8,
        "action_horizon": 3,
        "checkpoint_sha256": "a" * 64,
        "denoising_steps": 10,
        "inference_precision": "float32",
    }
    sessions = []

    @contextmanager
    def connect(uri, *, timeout):
        seed, disabled = parse_session_path(urlsplit(uri).path)
        meta = {**metadata, **session_settings(seed, disabled)}
        sessions.append(meta)
        yield SimpleNamespace(metadata=meta)

    monkeypatch.setattr(benchmark, "OpenPiTransport", connect)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "grounded-vla-benchmark-pick-place",
            str(SIM),
            str(CONFIGS / "pick-place.example.json"),
            "--out",
            str(out),
            "--no-critic",
            "--uri",
            "ws://localhost:8000/",
        ],
    )
    return SimpleNamespace(out=out, metadata=metadata, sessions=sessions)


def test_dry_run_plans_both_conditions_without_connecting_or_writing(batch, capsys):
    sys.argv.extend(["--seeds", "4", "8", "--dry-run"])
    benchmark.main()
    plan = json.loads(capsys.readouterr().out)
    assert not batch.sessions and not batch.out.exists()
    assert len({entry["directory"] for entry in plan["attempts"]}) == 8
    assert [(e["scenario"], e["seed"], e["graph_disabled"]) for e in plan["attempts"]] == [
        (scenario, seed, disabled)
        for scenario in ("nominal", "target-shift")
        for seed in (4, 8)
        for disabled in (False, True)
    ]


@pytest.mark.parametrize(
    "options",
    [
        "--seeds 1 1",
        "--seeds 1 --seeds 1",
        "--seeds -1",
        "--seeds 4294967296",
        "--seeds 1 --scenarios nominal nominal",
        "--seeds 7 --max-steps 5",
        "--seeds 1 --episode-timeout nan",
        "--seeds 1 --uri ws://host/path",
    ],
)
def test_invalid_plan_is_rejected_before_connecting(batch, options):
    sys.argv.extend(options.split())
    with pytest.raises(SystemExit, match="2"):
        benchmark.main()
    assert not batch.sessions and not batch.out.exists()


@pytest.mark.parametrize("flag", ["--zero-noise", "--disable-graph", "--inference-seed=3"])
def test_benchmark_server_rejects_fixed_settings(monkeypatch, flag):
    monkeypatch.setattr(sys, "argv", ["grounded-vla-serve", "model", "--graph-benchmark", flag])
    with pytest.raises(SystemExit, match="2"):
        serve.main()


def _measured_episode(args, sim, task, directory, summary, *, expected_policy):
    """Run in a fresh child process and deliberately overclaim a one-frame success."""
    seed, disabled = parse_session_path(urlsplit(args.uri).path)
    assert seed == args.seed == expected_policy["inference_seed"]
    assert disabled is expected_policy["graph_disabled"]
    assert json.loads((directory / "result.json").read_text())["reason"] == "incomplete"
    sample = SceneSample(
        0,
        (0.4, 0, 0.02),
        (0.4, 0, 0.2),
        (0.6, 0, 0.02),
        (1, 0, 0, 0),
        (0.04, 0.04),
        (0, 0),
        1,
        source="cpu_fixture",
    )
    (directory / "scene-measurements.jsonl").write_text(json.dumps(asdict(sample)) + "\n")
    summary.update(
        policy_metadata=expected_policy,
        graph_disabled=disabled,
        reason="no_plan",
        task_success=True,
    )
    pick_place_cli._write_result(directory / "result.json", summary)


def test_process_per_condition_and_raw_scoring(batch, monkeypatch):
    monkeypatch.setattr(pick_place_cli, "run_rollout", _measured_episode)
    sys.argv.extend(["--seeds", "2", "5", "--scenarios", "nominal", "--max-steps", "7"])
    benchmark.main()
    assert [m["graph_disabled"] for m in batch.sessions] == [False, True]
    plan = json.loads((batch.out / "manifest.json").read_text())
    assert all(a["exit_code"] == 0 and not a["timed_out"] for a in plan["attempts"])
    report = json.loads((batch.out / "comparison.json").read_text())
    assert report["started_runs"] == 4 and report["successful_runs"] == 0
    assert all(r["reported_success"] for r in report["runs"])
    (group,) = report["graph_comparison"]["groups"]
    assert group["both_failed"] == 2
    assert [p["inference_seed"] for p in group["pairs"]] == [2, 5]
    for run in report["runs"]:
        settings = json.loads(Path(run["path"]).read_text())["execution_config"]
        assert settings["max_steps"] == 7
        assert settings["episode_timeout_seconds"] == plan["episode_timeout_seconds"]
    with pytest.raises(SystemExit, match="2"):
        benchmark.main()
    assert len(batch.sessions) == 2


def test_abrupt_and_late_process_failures_are_counted_and_batch_continues(batch, monkeypatch):
    def launch(args, sim, task, directory, summary, expected):
        if args.seed == 0 and not expected["graph_disabled"]:
            return -9, True
        _measured_episode(args, sim, task, directory, summary, expected_policy=expected)
        return (23 if args.seed == 0 else 0), False

    monkeypatch.setattr(benchmark, "_launch", launch)
    sys.argv.extend(["--seeds", "0", "1", "--scenarios", "target-shift", "--perturb-step", "3"])
    with pytest.raises(SystemExit, match="1"):
        benchmark.main()
    report = json.loads((batch.out / "comparison.json").read_text())
    assert report["started_runs"] == 4 and report["successful_runs"] == 0
    assert report["incomplete_runs"] == report["error_runs"] == 1
    assert report["graph_comparison"]["matched_pairs"] == 1
    assert report["graph_comparison"]["unpaired_runs"] == 2
    plan = json.loads((batch.out / "manifest.json").read_text())
    assert plan["attempts"][0]["timed_out"]
    assert [a["exit_code"] for a in plan["attempts"]] == [-9, 23, 0, 0]


def _stall(*args, **kwargs):
    time.sleep(30)


def test_real_worker_timeout_keeps_start_records(batch, monkeypatch):
    monkeypatch.setattr(pick_place_cli, "run_rollout", _stall)
    sys.argv.extend(["--seeds", "7", "--scenarios", "nominal", "--episode-timeout", "0.05"])
    with pytest.raises(SystemExit, match="1"):
        benchmark.main()
    plan = json.loads((batch.out / "manifest.json").read_text())
    report = json.loads((batch.out / "comparison.json").read_text())
    assert all(a["timed_out"] and a["exit_code"] != 0 for a in plan["attempts"])
    assert report["started_runs"] == report["incomplete_runs"] == 2
    assert report["graph_comparison"]["matched_pairs"] == 0


def test_wrong_server_rejected_before_start(batch, monkeypatch):
    sys.argv.extend(["--seeds", "1"])
    client = SimpleNamespace(metadata={**batch.metadata, "graph_disabled": False})
    monkeypatch.setattr(benchmark, "OpenPiTransport", lambda *a, **kw: nullcontext(client))
    with pytest.raises(ValueError, match="--graph-benchmark"):
        benchmark.main()
    assert not batch.out.exists()


def test_invalid_policy_identity_rejected_before_start(batch):
    sys.argv.extend(["--seeds", "1"])
    batch.metadata["checkpoint_sha256"] = "not-a-digest"
    with pytest.raises(ValueError, match="missing_policy_identity"):
        benchmark.main()
    assert not batch.out.exists()


def test_policy_change_after_preflight_rejected_before_actions(batch, monkeypatch):
    sim = IsaacSimConfig.load(SIM)
    args = argparse.Namespace(uri="ws://localhost:8000", timeout=2, gui=False, action_guard=None)
    env, app, client = Mock(), Mock(), Mock()
    expected = {**batch.metadata, **session_settings(7, False)}
    client.metadata = {**expected, "inference_seed": 8}
    monkeypatch.setitem(sys.modules, "isaacsim", SimpleNamespace(SimulationApp=lambda _: app))
    monkeypatch.setattr(pick_place_cli, "_attach_scene", lambda *a, **kw: (env, None))
    monkeypatch.setattr(openpi, "OpenPiTransport", lambda *a, **kw: client)
    batch.out.mkdir()
    with pytest.raises(ValueError, match="planned benchmark"):
        pick_place_cli.run_rollout(
            args, sim, PickPlaceConfig(), batch.out, {}, expected_policy=expected
        )
    env.step.assert_not_called()
    client.infer.assert_not_called()
    app.close.assert_called_once()
    assert json.loads((batch.out / "result.json").read_text())["reason"] == "error"
