"""Paired graph ablations for independently replayed pick/place attempts."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict


def _digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _positive(value):
    return type(value) in (int, float) and 0 < value < math.inf


def _valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)


def _check_execution(run, settings):
    for key in ("max_steps", "execute_steps", "max_plans", "max_replans"):
        value = settings.get(key)
        if type(value) is not int or value < (0 if key == "max_replans" else 1):
            raise ValueError("invalid_execution_budget")
    if not {"action_guard", "critic", "perturbation"} <= settings.keys() or not _positive(
        settings.get("timeout_seconds")
    ):
        raise ValueError("missing_execution_settings")
    critic = settings["critic"]
    if critic is not None and (
        not isinstance(critic, dict)
        or not {"camera", "device"} <= critic.keys()
        or not _valid_digest(critic.get("checkpoint_sha256"))
    ):
        raise ValueError("invalid_critic_settings")
    if bool(run.get("critic_checkpoint")) != (critic is not None):
        raise ValueError("inconsistent_critic_settings")
    shift = settings["perturbation"]
    if run["scenario"] == "target-shift":
        if (
            not isinstance(shift, dict)
            or type(shift.get("step")) is not int
            or shift["step"] < 1
            or not _positive(shift.get("shift_metres"))
            or shift["shift_metres"] > 0.2
            or type(run.get("perturbation_applied")) is not bool
        ):
            raise ValueError("invalid_perturbation")
        if run["perturbation_applied"]:
            distance = shift["shift_metres"]
            if run.get("perturbation_offset_m") not in ([distance, 0, 0], [-distance, 0, 0]):
                raise ValueError("invalid_perturbation")
    elif shift is not None or run.get("perturbation_applied"):
        raise ValueError("unexpected_perturbation")


def policy_identity(metadata, disabled):
    """Check the same policy fields before collection and during offline replay."""
    if not isinstance(metadata, dict) or metadata.get("graph_disabled") is not disabled:
        raise ValueError("inconsistent_graph_metadata")
    policy = dict(metadata)
    del policy["graph_disabled"]
    seed = policy.pop("inference_seed", None)
    if (
        not _valid_digest(policy.get("checkpoint_sha256"))
        or type(policy.get("denoising_steps")) is not int
        or policy["denoising_steps"] < 1
        or policy.get("inference_precision") not in ("float32", "bfloat16")
        or policy.get("inference_noise") not in ("zero", "gaussian")
        or (seed is not None and type(seed) is not int)
        or (policy["inference_noise"] == "gaussian" and seed is None)
    ):
        raise ValueError("missing_policy_identity")
    return policy, seed


def _conditions(run):
    """Identify the experiment independently of the graph switch and per-pair seed."""
    sim = run.get("simulation_config")
    settings = run.get("execution_config")
    if not isinstance(sim, dict) or not sim or not isinstance(settings, dict):
        raise ValueError("missing_configuration")
    _check_execution(run, settings)
    policy, seed = policy_identity(run.get("policy_metadata"), run["graph_disabled"])
    try:
        signature = _digest([sim, run["task_config"], settings, policy])
    except ValueError as exc:
        raise ValueError("invalid_configuration") from exc
    return signature, seed


def _pair(entries):
    # Never select a winner or a preferred retry from a repeated condition.
    by_mode = {score["graph_disabled"]: (run, score) for run, score in entries}
    if len(entries) != len(by_mode):
        raise ValueError("duplicate_attempt")
    if len(entries) == 1:
        raise ValueError("missing_counterpart")
    on, enabled = by_mode[False]
    off, disabled = by_mode[True]
    signature, inference_seed = _conditions(on)
    other_signature, other_seed = _conditions(off)
    if signature != other_signature or inference_seed != other_seed:
        raise ValueError("configuration_mismatch")
    initial = enabled["replayed_measurements"]["initial_pose"]
    if initial != disabled["replayed_measurements"]["initial_pose"]:
        raise ValueError("initial_pose_mismatch")
    # A run that stops before its scheduled shift still counts as a failure.
    if (
        on.get("perturbation_applied")
        and off.get("perturbation_applied")
        and on["perturbation_offset_m"] != off["perturbation_offset_m"]
    ):
        raise ValueError("perturbation_mismatch")
    return signature, {
        "seed": enabled["seed"],
        "inference_seed": inference_seed,
        "enabled_path": enabled["path"],
        "disabled_path": disabled["path"],
        "enabled_success": enabled["success"],
        "disabled_success": disabled["success"],
    }


def _summarize(pairs):
    n = len(pairs)
    enabled = sum(pair["enabled_success"] for pair in pairs)
    disabled = sum(pair["disabled_success"] for pair in pairs)
    both = sum(pair["enabled_success"] and pair["disabled_success"] for pair in pairs)
    return {
        "matched_pairs": n,
        "enabled_success_rate": enabled / n,
        "disabled_success_rate": disabled / n,
        "delta_percentage_points": 100 * (enabled - disabled) / n,
        "enabled_only": enabled - both,
        "disabled_only": disabled - both,
        "both_succeeded": both,
        "both_failed": n - enabled - disabled + both,
        "pairs": pairs,
    }


def compare_graph_runs(attempts):
    """Annotate excluded runs and leave the all-attempt scores intact."""
    buckets = defaultdict(list)
    for run, score in attempts:
        disabled = run.get("graph_disabled")
        score["graph_disabled"] = disabled if type(disabled) is bool else None
        seed = score["seed"]
        if score["reason"] == "incomplete":
            score["unpaired_reason"] = "incomplete"
        elif "verification_error" in score:
            score["unpaired_reason"] = "verification_error"
        elif type(seed) is not int or seed < 0 or score["scenario"] == "unspecified":
            score["unpaired_reason"] = "missing_scenario_or_seed"
        elif score["graph_disabled"] is None:
            score["unpaired_reason"] = "unknown_graph_mode"
        else:
            buckets[score["scenario"], score["measurement_source"], seed].append((run, score))

    groups = defaultdict(list)
    for (scenario, source, _), entries in sorted(buckets.items()):
        try:
            signature, pair = _pair(entries)
        except ValueError as exc:
            for _, score in entries:
                score["unpaired_reason"] = str(exc)
        else:
            groups[scenario, source, signature].append(pair)

    matched = sum(map(len, groups.values()))
    return {
        "matched_pairs": matched,
        "unpaired_runs": len(attempts) - 2 * matched,
        "groups": [
            {
                "scenario": scenario,
                "measurement_source": source,
                "configuration_sha256": signature,
                **_summarize(pairs),
            }
            for (scenario, source, signature), pairs in groups.items()
        ],
    }
