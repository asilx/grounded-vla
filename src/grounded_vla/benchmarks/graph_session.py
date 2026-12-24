"""Connection settings shared by the Isaac runner and the opt-in policy server."""

import re

PROTOCOL = "graph-benchmark-v1"
MAX_SEED = 2**32 - 1


def session_path(seed: int, disabled: bool) -> str:
    mode = "off" if disabled else "on"
    return f"/{PROTOCOL}/{seed}/{mode}"


def parse_session_path(path: str) -> tuple[int, bool]:
    match = re.fullmatch(rf"/{PROTOCOL}/(0|[1-9][0-9]{{0,9}})/(on|off)", path)
    if not match or int(match[1]) > MAX_SEED:
        raise ValueError("Expected a graph benchmark session with a 32-bit seed")
    return int(match[1]), match[2] == "off"


def session_settings(seed: int, disabled: bool) -> dict:
    return {
        "benchmark_protocol": PROTOCOL,
        "inference_noise": "gaussian",
        "inference_seed": seed,
        "graph_disabled": disabled,
    }
