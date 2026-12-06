"""Experimental SM89 comparison; never changes the production xjk backend.

Provide the pinned upstream source directory with --sources.
Both backends run in the same interpreter, with the same real TP-sharded
Qwen3 expert weights and routing inputs. Weight-layout conversion is untimed.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--xjk-root", required=True)
    p.add_argument("--sources", required=True)
    p.add_argument("--tokens", default="1,4,8,16,128,512")
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--out", required=True)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--loops", type=int, default=100)
    args = p.parse_args()
    out = Path(args.out)
    if out.exists():
        p.error("Use a fresh output file")
    out.parent.mkdir(parents=True, exist_ok=True)

    def emit(row):
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    sys.path[:0] = [args.xjk_root, args.sources]
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from src.moe.kernels import triton as old
    from src.moe.kernels.cuda import cuda_available, moe_align_block_size
    from upstream.grouped import grouped_gemm
    from upstream.tilelang import fused_moe as original
    from upstream.tilelang_sm89 import fused_moe as candidate

    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path(args.model)
    config = json.loads((root / "config.json").read_text())
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    e, h, k = config["num_experts"], config["hidden_size"], config["num_experts_per_tok"]
    i = config["moe_intermediate_size"] // args.tp
    emit(dict(kind="metadata", args=vars(args), gpu=torch.cuda.get_device_name(),
              capability=torch.cuda.get_device_capability(), cuda=torch.version.cuda,
              versions={x: importlib.metadata.version(x) for x in ("torch", "triton", "tilelang")},
              dimensions=dict(experts=e, hidden=h, local_intermediate=i, top_k=k),
              weight_source="layer 0, TP rank 0; BF16; real router weights; random hidden states",
              comparison="original Triton vs upstream TileLang with SM89 guard only; layout conversion excluded",
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              inventory=subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu", "--format=csv,noheader"], text=True)))
    with ExitStack() as stack:
        handles = {}

        def tensor(key, slices=None):
            shard = index[key]
            if shard not in handles:
                handles[shard] = stack.enter_context(safe_open(root / shard, framework="pt", device="cpu"))
            if slices is None:
                return handles[shard].get_tensor(key)
            return handles[shard].get_slice(key)[slices]

        gates, ups, downs = [], [], []
        for expert in range(e):
            stem = f"model.layers.0.mlp.experts.{expert}."
            gates.append(tensor(stem + "gate_proj.weight", (slice(0, i), slice(None))))
            ups.append(tensor(stem + "up_proj.weight", (slice(0, i), slice(None))))
            downs.append(tensor(stem + "down_proj.weight", (slice(None), slice(0, i))))
        gate, up = torch.stack(gates).cuda(), torch.stack(ups).cuda()
        w2 = torch.stack(downs).cuda().contiguous()
        w_gu = torch.cat([gate, up], 1).contiguous()
        w_ug = torch.cat([up, gate], 1).contiguous()
        router = tensor("model.layers.0.mlp.gate.weight").cuda()
    del gate, up, gates, ups, downs
    emit(dict(kind="cuda_aux", enabled=cuda_available()))
    if not cuda_available():
        raise RuntimeError("Refuse unfair comparison: native CUDA auxiliary kernels unavailable")

    @torch.inference_mode()
    def reference(x, ids, weights):
        result = torch.zeros_like(x, dtype=torch.float32)
        for expert in range(e):
            token, slot = torch.where(ids == expert)
            if token.numel() == 0:
                continue
            gu = F.linear(x[token].float(), w_gu[expert].float())
            g, u = gu.chunk(2, -1)
            y = F.linear(F.silu(g) * u, w2[expert].float())
            result.index_add_(0, token, y * weights[token, slot, None])
        return result

    def accuracy(y, ref):
        delta = y.float() - ref
        rms = ref.square().mean().sqrt().item()
        finite = bool(torch.isfinite(y).all())
        nrmse = delta.square().mean().sqrt().item() / max(rms, 1e-12)
        return dict(finite=finite, max_abs=delta.abs().max().item(),
                    rmse=delta.square().mean().sqrt().item(), reference_rms=rms,
                    normalized_rmse=nrmse, pass_check=finite and nrmse < .03)

    def event_time(fn):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        t0 = time.perf_counter()
        for _ in range(args.loops):
            fn()
        end.record()
        end.synchronize()
        return dict(cuda_us=start.elapsed_time(end) * 1000 / args.loops,
                    wall_us=(time.perf_counter() - t0) * 1e6 / args.loops)

    with torch.inference_mode():
        for m in map(int, args.tokens.split(",")):
            x = torch.randn(m, h, device="cuda", dtype=torch.bfloat16)
            score = F.linear(x, router).float().softmax(-1)
            weights, ids = score.topk(k, -1)
            weights = (weights / weights.sum(-1, keepdim=True)).contiguous()
            ids = ids.contiguous()
            if m == int(args.tokens.split(",")[0]):
                try:
                    original(x, ids, weights, w_gu, w2)
                except ValueError as error:
                    emit(dict(kind="original_compatibility", status="rejected", error=str(error)))
                else:
                    emit(dict(kind="original_compatibility", status="accepted"))
            calls = {
                "triton": lambda: old.forward(hidden_states=x, topk_ids=ids, topk_weights=weights,
                                               w13_weight=w_ug, w2_weight=w2),
                "tilelang_sm89": lambda: candidate(x, ids, weights, w_gu, w2),
            }
            ref = reference(x, ids, weights)
            outputs = {}
            for name, fn in calls.items():
                outputs[name] = fn().clone()
                torch.cuda.synchronize()
                check = accuracy(outputs[name], ref)
                emit(dict(kind="correctness", tokens=m, backend=name, **check))
                if not check["pass_check"]:
                    raise AssertionError(f"Numerical check failed: {name}, M={m}")
            emit(dict(kind="pair_difference", tokens=m, **accuracy(outputs["tilelang_sm89"], outputs["triton"].float())))
            # Separate GEMM-only comparison: sorting/activation/reduction excluded.
            # Native output uses route order; TileLang output uses expert order.
            bm, bn, bk, warps, stages = old._blocks(m, e, k)
            rows = m * k
            if rows * 4 <= e:
                expert_ids = ids.reshape(-1).to(torch.int32)
                grid_tokens = rows * bm
                num_post = torch.full((1,), grid_tokens, dtype=torch.int32, device="cuda")
                sorted_ids, naive = None, True
            else:
                sorted_ids, expert_ids, num_post = moe_align_block_size(ids, bm, e)
                grid_tokens, naive = sorted_ids.numel(), False

            def native_gemm(a, w, row_div, tag):
                return old._gemm(a, w, sorted_ids=sorted_ids, expert_ids=expert_ids,
                                 num_post=num_post, num_valid=rows, row_div=row_div,
                                 block_m=bm, block_n=bn, block_k=bk, warps=warps,
                                 stages=stages, grid_tokens=grid_tokens,
                                 out_key=("bench_" + tag, rows), naive=naive)

            order = torch.argsort(ids.reshape(-1), stable=True)
            counts = torch.bincount(ids.reshape(-1), minlength=e).to(torch.int32)
            offsets = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
            tiles = F.pad(((counts + 15) // 16).cumsum(0, dtype=torch.int32), (1, 0))
            first = grouped_gemm(rows, m, h, 2 * i, e, k, True, "bfloat16")
            second = grouped_gemm(rows, rows, i, h, e, k, False, "bfloat16")
            gu = native_gemm(x, w_gu, k, "gu").clone()
            g, u = gu.chunk(2, -1)
            activation = (F.silu(g) * u).contiguous()
            sorted_activation = activation[order].contiguous()
            component_calls = {
                "gemm1/triton": lambda: native_gemm(x, w_gu, k, "gu"),
                "gemm1/tilelang_sm89": lambda: first(x, w_gu, order, offsets, tiles),
                "gemm2/triton": lambda: native_gemm(activation, w2, 1, "dn"),
                "gemm2/tilelang_sm89": lambda: second(sorted_activation, w2, order, offsets, tiles),
            }
            dn = component_calls["gemm2/triton"]().clone()
            performance_calls = {"full_moe/" + name: fn for name, fn in calls.items()}
            performance_calls.update(component_calls)
            refs = {"full_moe/" + name: ref for name in calls}
            refs.update({"gemm1/triton": gu.float(), "gemm1/tilelang_sm89": gu[order].float(),
                         "gemm2/triton": dn.float(), "gemm2/tilelang_sm89": dn[order].float()})
            for name, fn in component_calls.items():
                check = accuracy(fn(), refs[name])
                emit(dict(kind="component_correctness", tokens=m, component=name, **check))
                if not check["pass_check"]:
                    raise AssertionError(f"GEMM check failed: {name}")
            for fn in performance_calls.values():
                for _ in range(20):
                    fn()
            torch.cuda.synchronize()
            graphs = {}
            for name, fn in performance_calls.items():
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        fn()
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    captured = fn()
                graph.replay()
                torch.cuda.synchronize()
                check = accuracy(captured, refs[name])
                emit(dict(kind="graph_correctness", tokens=m, component=name, **check))
                if not check["pass_check"]:
                    raise AssertionError("Captured graph incorrect")
                graphs[name] = (graph, captured)
            samples = {(mode, name): [] for mode in ("eager", "graph") for name in performance_calls}
            for rep in range(args.reps):
                run_order = list(performance_calls) if rep % 2 == 0 else list(reversed(performance_calls))
                for mode in ("eager", "graph"):
                    for name in run_order:
                        fn = performance_calls[name] if mode == "eager" else graphs[name][0].replay
                        for _ in range(5):
                            fn()
                        torch.cuda.synchronize()
                        sample = event_time(fn)
                        samples[mode, name].append(sample)
            for (mode, name), rows in samples.items():
                scope, backend = name.split("/")
                emit(dict(kind="latency", tokens=m, mode=mode, scope=scope, backend=backend, samples=rows,
                          cuda_us_median=statistics.median(r["cuda_us"] for r in rows),
                          cuda_us_min=min(r["cuda_us"] for r in rows),
                          cuda_us_max=max(r["cuda_us"] for r in rows),
                          wall_us_median=statistics.median(r["wall_us"] for r in rows)))
            del graphs, outputs, captured, ref
    emit(dict(kind="complete"))


if __name__ == "__main__":
    main()
