"""Compare unchanged PyTorch routing and an isolated fused Triton prototype."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--module", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--trace", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--reps", type=int, default=7)
    p.add_argument("--loops", type=int, default=300)
    args = p.parse_args()
    if args.out.exists():
        p.error("Preserve old results; use a fresh output file")
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def emit(row):
        with args.out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    import torch
    import torch.nn.functional as F
    import triton
    from safetensors import safe_open
    spec = importlib.util.spec_from_file_location("routing_experiment", args.module)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(43)
    torch.backends.cuda.matmul.allow_tf32 = False
    config = json.loads((args.model / "config.json").read_text())
    e, k, h = (config[x] for x in ("num_experts", "num_experts_per_tok", "hidden_size"))
    emit(dict(kind="metadata", args={a: str(v) for a, v in vars(args).items()},
              torch=torch.__version__, triton=triton.__version__, cuda=torch.version.cuda,
              gpu=torch.cuda.get_device_name(), experts=e, top_k=k,
              module_sha256=hashlib.sha256(args.module.read_bytes()).hexdigest(),
              weights_dtype="same as input; matches unchanged xjk, including BF16 cast",
              tie_break="fused chooses smallest index; torch.topk tie order is unspecified"))
    index = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    key = "model.layers.0.mlp.gate.weight"
    with safe_open(args.model / index[key], framework="pt", device="cpu") as f:
        router = f.get_tensor(key).cuda()

    def validate(x, label, normalize=True, warps=1):
        ref_w, ref_i = module.native_route(x, k, norm_topk_prob=normalize)
        got_w, got_i = module.fused_route(x, k, norm_topk_prob=normalize, num_warps=warps)
        probs = x.float().softmax(-1)
        expected = probs.topk(k, -1).values
        selected = probs.gather(1, got_i)
        # Tie-aware correctness: any valid top-K set is allowed on equal probabilities.
        valid_set = torch.equal(selected.sort(-1, descending=True).values, expected)
        selected_weights = selected / selected.sum(-1, keepdim=True) if normalize else selected
        target = selected_weights.to(x.dtype)
        atol = 1e-6 if x.dtype == torch.float32 else .002
        rtol = 1e-5 if x.dtype == torch.float32 else .01
        weight_ok = torch.allclose(got_w, target, atol=atol, rtol=rtol)
        finite = bool(torch.isfinite(got_w).all())
        repeated = module.fused_route(x, k, norm_topk_prob=normalize, num_warps=warps)
        repeatable = torch.equal(got_w, repeated[0]) and torch.equal(got_i, repeated[1])
        all_values = probs.topk(min(k + 1, e), -1).values
        tied_boundary = int((all_values[:, k-1] == all_values[:, k]).sum()) if k < e else 0
        result = dict(kind="correctness", label=label, tokens=x.shape[0], dtype=str(x.dtype),
                      normalize=normalize, warps=warps, finite=finite,
                      topk_set_valid=valid_set, expert_set_exact=torch.equal(got_i.sort(-1).values, ref_i.sort(-1).values),
                      expert_order_exact=torch.equal(got_i, ref_i), tied_boundary_rows=tied_boundary,
                      max_abs_weight_error=(got_w.float()-target.float()).abs().max().item() if x.numel() else 0,
                      weights_bitexact=torch.equal(got_w, target), repeatable=repeatable,
                      pass_check=valid_set and weight_ok and finite and repeatable)
        emit(result)
        if not result["pass_check"]:
            raise AssertionError(f"Invalid routing: {result}")

    def capture(fn):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(5): fn()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            outputs = fn()
        graph.replay()
        torch.cuda.synchronize()
        eager = fn()
        assert all(torch.equal(a, b) for a, b in zip(outputs, eager))
        return graph, outputs

    def measure(fn):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        t0 = time.perf_counter()
        for _ in range(args.loops): fn()
        end.record()
        end.synchronize()
        return dict(cuda_us=start.elapsed_time(end)*1000/args.loops,
                    wall_us=(time.perf_counter()-t0)*1e6/args.loops)

    with torch.inference_mode():
        for dtype in (torch.float32, torch.bfloat16):
            for normalize in (False, True):
                for label, x in (
                    ("random", torch.randn(73, e, device="cuda", dtype=dtype)),
                    ("all_equal", torch.zeros(4, e, device="cuda", dtype=dtype)),
                    ("ties", torch.randint(-2, 3, (31, e), device="cuda").to(dtype)),
                    ("extreme", torch.randn(31, e, device="cuda", dtype=dtype)*100),
                ):
                    validate(x, label, normalize)
        for m in (1, 4, 8, 16, 128, 512):
            x = F.linear(torch.randn(m, h, device="cuda", dtype=torch.bfloat16), router)
            validate(x, "real_router_random_hidden")
            calls = {
                "native": lambda: module.native_route(x, k, norm_topk_prob=True),
                "fused": lambda: module.fused_route(x, k, norm_topk_prob=True),
            }
            for fn in calls.values():
                for _ in range(30): fn()
            torch.cuda.synchronize()
            graphs = {name: capture(fn) for name, fn in calls.items()}
            samples = {(mode, name): [] for mode in ("eager", "graph") for name in calls}
            for rep in range(args.reps):
                order = list(calls) if rep % 2 == 0 else list(reversed(calls))
                for mode in ("eager", "graph"):
                    for name in order:
                        fn = calls[name] if mode == "eager" else graphs[name][0].replay
                        for _ in range(5): fn()
                        torch.cuda.synchronize()
                        samples[mode, name].append(measure(fn))
            for (mode, name), rows in samples.items():
                emit(dict(kind="latency", tokens=m, mode=mode, backend=name, samples=rows,
                          cuda_us_median=statistics.median(r["cuda_us"] for r in rows),
                          cuda_us_min=min(r["cuda_us"] for r in rows),
                          cuda_us_max=max(r["cuda_us"] for r in rows),
                          wall_us_median=statistics.median(r["wall_us"] for r in rows)))
        if args.trace:
            paths = sorted(args.trace.glob("logits-*.pt"))
            if not paths: raise AssertionError("No real trace files")
            for path in paths:
                trace = torch.load(path, weights_only=True, map_location="cpu")
                for tokens, values in trace.items():
                    for i, value in enumerate(values):
                        validate(value.cuda(), f"trace/{path.name}/{tokens}/{i}")
    emit(dict(kind="complete"))


if __name__ == "__main__":
    main()
