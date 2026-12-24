# ruff: noqa: E402
import asyncio
import json
from unittest.mock import Mock

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("sentencepiece")
from grounded_vla.belief import Atom, BeliefStore
from grounded_vla.training.data import (
    EpisodeDataset,
    batch_indices,
    collate,
    load_episode,
    load_prepared,
    prepare_dataset,
)
from grounded_vla.training.graph import encode_belief_graph
from grounded_vla.training.recording import EpisodeRecorder
from grounded_vla.training.tokenizer import Pi0Tokenizer


@pytest.fixture
def cpu_policy_inputs(tmp_path, episodes, tokenizer_file, monkeypatch):
    pytest.importorskip("safetensors")
    from grounded_vla.training import inference

    _, prepared = episodes
    meta = load_prepared(prepared)
    base = tmp_path / "base"
    base.write_bytes(b"test model")
    config = inference.TrainConfig(str(prepared), str(base), str(tokenizer_file), str(tmp_path))
    metadata = {
        "step": 1,
        "training_config": config.to_dict(),
        "dataset": meta,
        "identity": {
            "base_checkpoint": inference.sha256(base),
            "tokenizer": inference.sha256(tokenizer_file),
        },
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    monkeypatch.setattr(inference, "verify_runtime", lambda: None)
    monkeypatch.setattr(inference, "build_model", lambda cfg: Mock(adapter_config=cfg.adapter))
    monkeypatch.setattr(inference, "load_file", lambda path: {})
    (tmp_path / "adapter.safetensors").write_bytes(b"first adapter")
    return inference.TrainedPi0Policy, _policy_payload(tmp_path, meta)


def _policy_payload(tmp_path, meta):
    with np.load(tmp_path / "episode-0.npz") as episode:
        return {
            "observation/state": episode["state"][0],
            "observation/image": episode["images/base_0_rgb"][0],
            "observation/wrist_image": episode["images/left_wrist_0_rgb"][0],
            "prompt": str(episode["prompt"][0]),
            "graph": {
                "schema_id": meta["graph_schema"]["id"],
                **{k: episode[f"graph_{k}"][0] for k in ("features", "edges", "valid")},
            },
        }


@pytest.mark.parametrize("disabled", [True, False])
def test_policy_metadata_matches_inference_graph_mask(tmp_path, cpu_policy_inputs, disabled):
    policy_type, payload = cpu_policy_inputs
    policy = policy_type(tmp_path, device="cpu", disable_graph=disabled)
    other = policy_type(tmp_path, device="cpu", disable_graph=not disabled)
    assert policy.metadata["checkpoint_sha256"] == other.metadata["checkpoint_sha256"]
    assert policy.metadata["denoising_steps"] == 10
    (tmp_path / "adapter.safetensors").write_bytes(b"second adapter")
    changed = policy_type(tmp_path, device="cpu", disable_graph=disabled)
    assert policy.metadata["checkpoint_sha256"] != changed.metadata["checkpoint_sha256"]
    _, graph = policy.transform(payload)
    assert policy.metadata["graph_required"] is True
    assert policy.metadata["graph_disabled"] is disabled
    assert graph.valid.any().item() is not disabled


def test_benchmark_sessions_isolate_graph_masks_and_noise_streams(tmp_path, cpu_policy_inputs):
    policy_type, payload = cpu_policy_inputs
    policy = policy_type(tmp_path, device="cpu")
    model = policy.model
    model.grounded_actions.return_value = torch.zeros(1, policy.metadata["action_horizon"], 32)
    before = torch.get_rng_state()
    on = policy.benchmark_session(7, False)
    off = policy.benchmark_session(7, True)
    assert on.model is off.model is model
    assert on._lock is off._lock is policy._lock

    def draw(session):
        session.infer(payload)
        call = model.grounded_actions.call_args
        assert call.args[2].valid.any().item() is not session.metadata["graph_disabled"]
        return call.kwargs["noise"]

    first, second = draw(on), draw(on)
    assert not torch.equal(first, second)
    assert torch.equal(first, draw(off))
    assert not torch.equal(first, draw(policy.benchmark_session(8, True)))
    assert torch.equal(second, draw(off))
    assert torch.equal(first, draw(policy.benchmark_session(7, False)))
    assert torch.equal(before, torch.get_rng_state())
    assert "inference_seed" not in policy.metadata
    assert draw(policy) is None


def test_benchmark_websocket_matches_freshly_seeded_native_pi0(tmp_path, training_config):
    from websockets.asyncio.server import serve

    from grounded_vla.backends.openpi import OpenPiTransport, PolicyBackendError
    from grounded_vla.benchmarks.graph_session import session_path
    from grounded_vla.training.inference import TrainedPi0Policy
    from grounded_vla.training.serve import _benchmark_server
    from grounded_vla.training.train import run

    checkpoint = run(training_config, stop_after=1)
    policy = TrainedPi0Policy(checkpoint, device="cpu", num_steps=2)
    payload = _policy_payload(tmp_path, policy.meta)
    expected = {}
    for disabled in (False, True):
        fixed = TrainedPi0Policy(checkpoint, device="cpu", num_steps=2, disable_graph=disabled)
        torch.manual_seed(7)
        expected[disabled] = fixed.infer(payload)["actions"]

    def check(uri):
        with pytest.raises(PolicyBackendError):
            OpenPiTransport(uri)
        for disabled in (False, True, False):
            with OpenPiTransport(uri + session_path(7, disabled)) as client:
                assert client.metadata["graph_disabled"] is disabled
                assert client.metadata["inference_seed"] == 7
                np.testing.assert_array_equal(client.infer(payload)["actions"], expected[disabled])

    async def listen():
        server = _benchmark_server(policy, "127.0.0.1", 0)
        async with serve(server._handler, "127.0.0.1", 0, compression=None) as transport:
            port = transport.sockets[0].getsockname()[1]
            await asyncio.to_thread(check, f"ws://127.0.0.1:{port}")

    asyncio.run(listen())


def test_stats_are_train_only_and_chunks_do_not_cross_episodes(episodes, tokenizer_file):
    manifest, prepared = episodes
    meta = load_prepared(prepared)
    values = [
        np.load(manifest.parent / e["path"])["actions"]
        for e in meta["episodes"]
        if e["split"] == "train"
    ]
    np.testing.assert_allclose(
        meta["normalization"]["action"]["mean"], np.concatenate(values).mean(0), rtol=1e-6
    )
    dataset = EpisodeDataset(prepared, "train", 5, Pi0Tokenizer(tokenizer_file))
    last = dataset[2]
    assert last["action_mask"].sum() == 7
    assert not last["action_mask"][:, 7:].any()
    assert not last["actions"][1:].any()
    obs, graph, _, _ = collate([dataset[0], dataset[2]])
    assert not obs.image_masks["right_wrist_0_rgb"].any()
    assert obs.images["base_0_rgb"].shape == (2, 3, 224, 224)
    assert graph.features.shape == (2, 2, 26)


@pytest.mark.parametrize(
    "corruption",
    [
        "future_graph",
        "nan_action",
        "boolean_actions",
        "complex_state",
        "bad_relation",
        "no_camera",
        "bad_period",
        "object_prompt",
        "negative_relation",
    ],
)
def test_causal_data_rejections(episodes, corruption):
    manifest, _ = episodes
    raw_meta = json.loads(manifest.read_text())
    path = manifest.parent / raw_meta["episodes"][0]["path"]
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    if corruption == "future_graph":
        data["graph_timestamps"][0] = 1
    elif corruption == "nan_action":
        data["actions"][0, 0] = np.nan
    elif corruption == "boolean_actions":
        data["actions"] = data["actions"] > 0
    elif corruption == "complex_state":
        data["state"] = data["state"] + 1j
    elif corruption == "bad_relation":
        data["graph_edges"][0, 0, 0] = 8
    elif corruption == "negative_relation":
        data["graph_edges"][0, 0, 0] = -1
    elif corruption == "no_camera":
        data = {k: v for k, v in data.items() if not k.startswith("images/")}
    elif corruption == "bad_period":
        data["timestamps"] *= 2
    else:
        data["prompt"] = np.array([object()] * 3, dtype=object)
    np.savez_compressed(path, **data)
    with pytest.raises(ValueError):
        prepare_dataset(manifest, manifest.parent / "invalid.json")


def test_changed_episode_and_duplicate_bytes_rejected(episodes):
    manifest, prepared = episodes
    meta = json.loads(manifest.read_text())
    first = manifest.parent / meta["episodes"][0]["path"]
    alias = manifest.parent / "alias.npz"
    alias.write_bytes(first.read_bytes())
    meta["episodes"].append({"id": "alias", "path": alias.name, "split": "val"})
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_dataset(manifest, manifest.parent / "invalid.json")
    first.write_bytes(first.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="changed"):
        load_prepared(prepared)


def test_stream_resume_is_independent_of_model_rng():
    first, cursor = batch_indices(7, 10, 0, 9)
    tail, _ = batch_indices(7, 5, cursor, 9)
    np.random.seed(321)
    whole, _ = batch_indices(7, 15, 0, 9)
    assert whole == first + tail
    assert len(set(whole[:7])) == 7


def test_graph_evidence_is_fresh_and_observed():
    store = BeliefStore()
    store.add(Atom("clean", "cup"), True, at=0, ttl=1, source="camera")
    store.add(Atom("filled", "cup"), True, at=0, source="model", kind="predicted")
    obj = [{"id": "cup", "position": [0, 0, 0], "visible": True}]
    graph = encode_belief_graph(store, obj, [], now=2)
    np.testing.assert_array_equal(graph["features"][0, 6:11], [0, 0, 1, 0, 1])
    np.testing.assert_array_equal(graph["features"][0, 11:16], [0, 0, 1, 0, 1])


def test_token_budget_is_not_silently_truncated(tokenizer_file):
    tokenizer = Pi0Tokenizer(tokenizer_file)
    with pytest.raises(ValueError, match="budget"):
        tokenizer("clean cup " * 100)


def test_recorder_snapshots_arrays_and_pads_graphs(tmp_path):
    store = BeliefStore()
    graph = encode_belief_graph(store, [{"id": "cup", "position": [1, 0, 0]}], [], now=0)
    recorder = EpisodeRecorder(graph["schema_id"])
    state = np.zeros(8, np.float32)
    kwargs = dict(
        state=state,
        images={"base_0_rgb": np.zeros((224, 224, 3), np.uint8)},
        action=np.ones(7),
        prompt="pick cup",
    )
    recorder.append(**kwargs, graph=graph, timestamp=0, graph_timestamp=0)
    state[:] = 9
    graph["features"][:] = 4
    empty = encode_belief_graph(store, [], [], now=0.05)
    recorder.append(**kwargs, graph=empty, timestamp=0.05, graph_timestamp=0.05)
    out = tmp_path / "record.npz"
    recorder.save(out)
    with np.load(out) as data:
        assert data["graph_schema_id"].item() == graph["schema_id"]
        assert not data["state"][0].any()
        assert data["graph_features"][0, 0, 0] == 1
        assert not data["graph_valid"][1].any()
    with pytest.raises(FileExistsError):
        recorder.save(out)


@pytest.mark.parametrize("field", ["features", "edges", "width"])
def test_recorder_rejects_graph_broadcasting_before_appending(field):
    recorder = EpisodeRecorder("scene-v1")
    graph = {
        "schema_id": "scene-v1",
        "features": np.ones((2, 3), np.float32),
        "edges": np.eye(2, dtype=np.int64),
        "valid": np.ones(2, bool),
    }
    kwargs = dict(state=[0.0], action=[0.0], images={}, prompt="pick", graph=graph)
    recorder.append(**kwargs, timestamp=0, graph_timestamp=0)
    if field == "features":
        graph["features"] = graph["features"][:1]
    elif field == "edges":
        graph["edges"] = graph["edges"][:1, :1]
    else:
        graph["features"] = graph["features"][:, :1]
    with pytest.raises(ValueError, match="Graph"):
        recorder.append(**kwargs, timestamp=1, graph_timestamp=1)
    assert len(recorder.frames) == 1


def test_recorder_rejects_boolean_action_before_float_conversion():
    recorder = EpisodeRecorder("scene-v1")
    graph = {
        "schema_id": "scene-v1",
        "features": np.ones((1, 3)),
        "edges": np.eye(1, dtype=np.int64),
        "valid": np.ones(1, bool),
    }
    with pytest.raises(ValueError, match="action"):
        recorder.append(
            state=[0.0],
            action=[False, 0.02],
            images={},
            prompt="pick",
            graph=graph,
            timestamp=0,
            graph_timestamp=0,
        )
    assert not recorder.frames


@pytest.mark.parametrize("key", ["graph_schema_id", "critic_context/graph_schema_id"])
def test_prepare_rejects_same_width_graph_from_another_schema(episodes, key):
    manifest, _ = episodes
    meta = json.loads(manifest.read_text())
    path = manifest.parent / meta["episodes"][0]["path"]
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    data[key] = np.asarray("swapped-axes")
    np.savez_compressed(path, **data)
    with pytest.raises(ValueError, match="graph schema"):
        prepare_dataset(manifest, manifest.parent / "mismatch.json")


def test_velocity_extension_checks_recorded_source_schema(tmp_path):
    from grounded_vla.training.graph import FEATURES, RELATIONS, SCHEMA_ID
    from grounded_vla.training.velocity_graph import velocity_schema

    graph = encode_belief_graph(BeliefStore(), [{"id": "arm", "position": [0, 0, 0]}], [], now=0)
    recorder = EpisodeRecorder(SCHEMA_ID)
    recorder.append(
        state=np.zeros(9),
        action=np.zeros(9),
        prompt="pick",
        graph=graph,
        images={"base_0_rgb": np.zeros((224, 224, 3), np.uint8)},
        timestamp=0,
        graph_timestamp=0,
    )
    path = tmp_path / "source.npz"
    recorder.save(path)
    source = {"id": SCHEMA_ID, "features": list(FEATURES), "relations": list(RELATIONS)}
    meta = {
        "state_dim": 9,
        "action_dim": 9,
        "control_period_seconds": 0.05,
        "graph_schema": velocity_schema(source, [f"joint_{i}" for i in range(9)]),
        "proprio_velocity_graph": {"source_schema_id": SCHEMA_ID, "robot_node_index": 0},
    }
    assert load_episode(path, meta)["graph_features"].shape == (1, 1, len(FEATURES) + 9)
