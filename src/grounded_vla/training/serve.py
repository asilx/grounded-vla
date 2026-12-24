"""Serve the trained π0 graph adapter through the official openpi websocket protocol."""

import argparse

from grounded_vla.benchmarks.graph_session import parse_session_path


def _benchmark_server(policy, host, port):
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    class BenchmarkServer(WebsocketPolicyServer):
        # Keep the pinned OpenPI handshake, message codec, timing and health check.
        async def _handler(self, websocket):
            try:
                seed, disabled = parse_session_path(websocket.request.path)
            except ValueError as exc:
                await websocket.close(code=1008, reason=str(exc))
                return
            session = policy.benchmark_session(seed, disabled)
            await WebsocketPolicyServer(session, metadata=session.metadata)._handler(websocket)

    return BenchmarkServer(policy, host=host, port=port)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--base-checkpoint")
    parser.add_argument("--tokenizer")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--disable-graph", action="store_true")
    parser.add_argument("--inference-seed", type=int, help="Fixed server seed (default 37)")
    parser.add_argument("--zero-noise", action="store_true")
    parser.add_argument(
        "--graph-benchmark",
        action="store_true",
        help="Only accept seeded graph benchmark sessions, one per rollout",
    )
    args = parser.parse_args()
    if args.graph_benchmark and (
        args.disable_graph or args.zero_noise or args.inference_seed is not None
    ):
        parser.error("--graph-benchmark sets the graph mode and Gaussian seed per connection")

    import torch
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    from grounded_vla.training.inference import TrainedPi0Policy

    policy = TrainedPi0Policy(
        args.checkpoint,
        base_checkpoint=args.base_checkpoint,
        tokenizer=args.tokenizer,
        device=args.device,
        num_steps=args.num_steps,
        disable_graph=args.disable_graph,
        zero_noise=args.zero_noise,
    )
    if args.graph_benchmark:
        _benchmark_server(policy, args.host, args.port).serve_forever()
        return

    seed = 37 if args.inference_seed is None else args.inference_seed
    torch.manual_seed(seed)
    policy.metadata["inference_seed"] = seed
    WebsocketPolicyServer(
        policy, host=args.host, port=args.port, metadata=policy.metadata
    ).serve_forever()


if __name__ == "__main__":
    main()
