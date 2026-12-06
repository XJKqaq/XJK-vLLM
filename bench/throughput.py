"""Offline fixed-length throughput; run on the server, never downloads weights."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def percentile(values, p):
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def measure(engine, prompts, output_len):
    import torch
    from src import SamplingParams

    sp = SamplingParams(temperature=0, ignore_eos=True, max_tokens=output_len)
    torch.cuda.synchronize()
    start = time.perf_counter()
    seqs = [engine.add_request(ids, sp) for ids in prompts]
    first, finished = {}, {}
    while engine.has_unfinished():
        engine.step()
        # step returns CPU-visible sampled tokens from every participating rank.
        now = time.perf_counter()
        for seq in seqs:
            if seq.num_completion_tokens:
                first.setdefault(seq.seq_id, now)
            if seq.is_finished:
                finished.setdefault(seq.seq_id, now)
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    counts = [s.num_completion_tokens for s in seqs]
    if counts != [output_len] * len(seqs):
        raise AssertionError(f"Expected {output_len} tokens per request, got {counts}")
    ttft = [(first[s.seq_id] - start) * 1000 for s in seqs]
    tpot = [(finished[s.seq_id] - first[s.seq_id]) * 1000 / (output_len - 1) for s in seqs]
    tokens = [list(s.token_ids[s.num_prompt_tokens:]) for s in seqs]
    return {
        "wall_s": wall, "input_tokens": sum(map(len, prompts)),
        "output_tokens": sum(counts), "output_tok_s": sum(counts) / wall,
        "total_tok_s": (sum(map(len, prompts)) + sum(counts)) / wall,
        "requests_s": len(seqs) / wall,
        "ttft_ms": ttft, "tpot_ms": tpot,
        "output_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        "first_request_tokens": tokens[0],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(Path.home() / "huggingface/Qwen3-30B-A3B"))
    p.add_argument("--batches", default="1,4,8,16")
    p.add_argument("--input-lengths", default="128,512")
    p.add_argument("--output-length", type=int, default=128)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--cg", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--pp", type=int, default=2)
    p.add_argument("--kv-blocks", type=int, default=128)
    p.add_argument("--reference", help="Transformers JSON reference to check before timing")
    args = p.parse_args()
    if Path(args.out).exists():
        p.error("Output file already exists; choose a fresh path to keep each run separate")
    batches = [int(x) for x in args.batches.split(",")]
    lengths = [int(x) for x in args.input_lengths.split(",")]
    if min(batches + lengths + [args.reps, args.warmup]) < 1 or args.output_length < 2:
        p.error("Lengths, batches, warmup and reps must be positive; output length >= 2")
    if max(lengths) + args.output_length > 4096:
        p.error("Input + output exceeds context length 4096")
    required_blocks = max(batches) * ((max(lengths) + args.output_length + 255) // 256)
    if args.kv_blocks < required_blocks:
        p.error(f"Need at least {required_blocks} KV blocks for the largest batch")

    import torch
    from src import Engine, EngineConfig
    from src.moe.kernels.cuda import cuda_available
    from utils.run_utils import dummy_token_ids

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    selected = visible[:args.tp * args.pp] if visible != [""] else [str(i) for i in range(args.tp * args.pp)]
    memory = subprocess.check_output([
        "nvidia-smi", "-i", ",".join(selected), "--query-gpu=memory.used",
        "--format=csv,noheader,nounits"], text=True)
    if any(int(value) > 512 for value in memory.splitlines()):
        raise RuntimeError(f"Selected GPUs are occupied; benchmark needs {args.tp * args.pp} free GPUs")
    if not cuda_available():
        raise RuntimeError("MoE CUDA extension failed to load; fix it before benchmarking")

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256()
    for path in sorted(list((ROOT / "src").rglob("*.py")) + list((ROOT / "src").rglob("*.cu")) + list((ROOT / "utils").rglob("*.py"))):
        source_hash.update(str(path.relative_to(ROOT)).encode())
        source_hash.update(path.read_bytes())
    config = dict(model=str(Path(args.model).expanduser()), dtype="bfloat16",
                  tp_size=args.tp, pp_size=args.pp, dp_size=1,
                  device_ids=list(range(args.tp * args.pp)), context_len=4096,
                  max_num_seqs=max(batches), max_num_batched_tokens=512,
                  num_kvcache_blocks=args.kv_blocks, gpu_memory_utilization=0.85,
                  prefix_backend="none", moe_backend="triton", enforce_eager=not args.cg,
                  torch_compile=False, master_port=port, nccl_port=port)
    nccl_runtime = ctypes.c_int()
    nccl = ctypes.CDLL("libnccl.so.2")
    if nccl.ncclGetVersion(ctypes.byref(nccl_runtime)) != 0:
        raise RuntimeError("Cannot query runtime NCCL version")
    meta = {"kind": "metadata", "schema": 1, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "hostname": socket.gethostname(), "argv": sys.argv,
            "source_sha256": source_hash.hexdigest(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "nccl_compiled": torch.cuda.nccl.version(),
            "nccl_runtime": nccl_runtime.value,
            "moe_cuda_extension": True,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_inventory": subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total,memory.used", "--format=csv,noheader"], text=True),
            "workload": "offline synthetic token IDs, all requests submitted together",
            "timing": "includes enqueue, prefill, decode; excludes model load and per-case warmup",
            "config": config, "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    def write(record):
        with out.open("a") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)

    write(meta)
    engine = Engine(EngineConfig(**config))
    try:
        if args.reference:
            from src import SamplingParams
            reference = json.loads(Path(args.reference).read_text())
            if Path(reference["model"]).resolve() != Path(args.model).expanduser().resolve():
                raise ValueError("Reference checkpoint differs from benchmark model")
            expected = reference["generated_ids"]
            seq = engine.add_request(reference["prompt_ids"], SamplingParams(
                temperature=0, ignore_eos=True, max_tokens=len(expected)))
            while not seq.is_finished:
                engine.step()
            actual = list(seq.token_ids[seq.num_prompt_tokens:])
            write(dict(kind="correctness_reference", passed=actual == expected,
                       expected=expected, actual=actual, prompt=reference["prompt"]))
            if actual != expected:
                raise AssertionError("Full-model greedy tokens differ from Transformers; inspect before benchmarking")
        for length in lengths:
            for batch in batches:
                prompts = [dummy_token_ids(length, salt=1000 + i) for i in range(batch)]
                for _ in range(args.warmup):
                    measure(engine, prompts, args.output_length)
                rows = []
                for rep in range(args.reps):
                    result = measure(engine, prompts, args.output_length)
                    write(dict(kind="sample", input_length=length, output_length=args.output_length,
                               batch=batch, rep=rep, **result))
                    rows.append(result)
                ttft = [v for row in rows for v in row["ttft_ms"]]
                tpot = [v for row in rows for v in row["tpot_ms"]]
                write(dict(kind="summary", input_length=length, output_length=args.output_length,
                           batch=batch, reps=args.reps,
                           output_tok_s_median=statistics.median(r["output_tok_s"] for r in rows),
                           output_tok_s_min=min(r["output_tok_s"] for r in rows),
                           output_tok_s_max=max(r["output_tok_s"] for r in rows),
                           ttft_p50_ms=percentile(ttft, .5), ttft_p95_ms=percentile(ttft, .95),
                           tpot_p50_ms=percentile(tpot, .5), tpot_p95_ms=percentile(tpot, .95),
                           deterministic_outputs=len({r["output_sha256"] for r in rows}) == 1))
    finally:
        engine.destroy()
    write({"kind": "complete"})


if __name__ == "__main__":
    main()
