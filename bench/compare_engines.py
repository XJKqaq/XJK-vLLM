"""Run one engine per process on identical, fixed-length offline workloads.

Native step APIs provide CPU-visible first/last-token timestamps. nano-vLLM
does not accept temperature=0; temperature=1e-6 retains its native sampler.
Prefix reuse is disabled (nano's idle hash index is cleared before each batch).
"""
from __future__ import annotations

import argparse
import atexit
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def inventory():
    return subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
        "--format=csv,noheader",
    ], text=True)


class Adapter:
    def __init__(self, args):
        self.args = args
        self.serial = 0
        if args.engine == "xjk":
            sys.path[:0] = [args.xjk_root]
            from src import Engine, EngineConfig, SamplingParams
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            self.config = dict(
                model=args.model, dtype="bfloat16", tp_size=args.tp,
                pp_size=args.pp, dp_size=1, device_ids=list(range(args.tp * args.pp)),
                context_len=4096, max_num_seqs=max(args.batches),
                max_num_batched_tokens=512, kvcache_block_size=256,
                num_kvcache_blocks=128, gpu_memory_utilization=.85,
                prefix_backend="none", moe_backend="triton", enable_ep=False,
                enforce_eager=not args.cg, torch_compile=args.compile_model,
                master_addr="127.0.0.1", master_port=port, nccl_port=port,
            )
            if args.compile_model:
                # Match the existing MoE compile entry: static prefill shapes;
                # decode CUDA Graph remains explicitly managed by ModelRunner.
                self.config.update(compile_dynamic=False,
                                   compile_mode="max-autotune-no-cudagraphs")
            self.engine = Engine(EngineConfig(**self.config))
            self.sampling = SamplingParams
        elif args.engine == "nano":
            if args.pp != 1:
                raise ValueError("Unmodified nano-vLLM supports TP only, no PP")
            sys.path.insert(0, args.nano_root)
            from nanovllm import LLM, SamplingParams
            self.config = dict(
                model=args.model, tensor_parallel_size=args.tp,
                max_model_len=4096, max_num_seqs=max(args.batches),
                max_num_batched_tokens=512, kvcache_block_size=256,
                gpu_memory_utilization=.85, enforce_eager=not args.cg,
            )
            self.engine = LLM(**self.config)
            self.sampling = SamplingParams
        else:
            from vllm import LLM, SamplingParams
            self.config = dict(
                model=args.model, dtype="bfloat16", tensor_parallel_size=args.tp,
                pipeline_parallel_size=args.pp, distributed_executor_backend="mp",
                max_model_len=4096, max_num_seqs=max(args.batches),
                max_num_batched_tokens=512, gpu_memory_utilization=.85,
                enable_prefix_caching=False, enforce_eager=not args.cg,
                disable_log_stats=True, seed=0,
            )
            # Hold decode capture mode fixed when comparing model compilation.
            self.config["compilation_config"] = dict(
                mode=3 if args.compile_model else 0,
                cudagraph_mode="FULL_DECODE_ONLY" if args.cg else "NONE",
                cudagraph_capture_sizes=[1, 2, 4, 8, 16] if args.cg else [],
            )
            self.engine = LLM(**self.config)
            self.sampling = SamplingParams

    def measure(self, prompts, length):
        import torch
        nano = self.args.engine == "nano"
        official = self.args.engine == "vllm"
        if nano:
            manager = self.engine.scheduler.block_manager
            assert not manager.used_block_ids
            manager.hash_to_block_id.clear()
        params = self.sampling(
            temperature=1e-6 if nano else 0., max_tokens=length, ignore_eos=True,
        )
        torch.cuda.synchronize()
        start = time.perf_counter()
        seqs, ids = [], []
        for prompt in prompts:
            if official:
                key = str(self.serial)
                self.serial += 1
                self.engine.llm_engine.add_request(key, {"prompt_token_ids": prompt}, params)
            elif nano:
                self.engine.add_request(prompt, params)
                seq = self.engine.scheduler.waiting[-1]
                seqs.append(seq)
                key = seq.seq_id
            else:
                seq = self.engine.add_request(prompt, params)
                seqs.append(seq)
                key = seq.seq_id
            ids.append(key)
        first, last, tokens = {}, {}, {}
        while len(last) < len(prompts):
            if official:
                outputs = self.engine.llm_engine.step()
                now = time.perf_counter()
                for out in outputs:
                    if not out.outputs:
                        continue
                    key = out.request_id
                    token_ids = list(out.outputs[0].token_ids)
                    if token_ids:
                        first.setdefault(key, now)
                    if out.finished:
                        last[key] = now
                        tokens[key] = token_ids
            else:
                self.engine.step()
                now = time.perf_counter()
                for seq in seqs:
                    if seq.num_completion_tokens:
                        first.setdefault(seq.seq_id, now)
                    if seq.is_finished:
                        last.setdefault(seq.seq_id, now)
                        tokens[seq.seq_id] = list(seq.token_ids[seq.num_prompt_tokens:])
        torch.cuda.synchronize()
        wall = time.perf_counter() - start
        ordered = [tokens[key] for key in ids]
        counts = [len(row) for row in ordered]
        if counts != [length] * len(prompts):
            raise AssertionError(f"Unexpected actual output lengths: {counts}")
        if self.args.engine == "xjk":
            for key in ids:
                self.engine._seqs.pop(key, None)
        return dict(
            wall_s=wall, input_tokens=sum(map(len, prompts)), output_tokens=sum(counts),
            output_tok_s=sum(counts) / wall,
            ttft_ms=[(first[key] - start) * 1000 for key in ids],
            tpot_ms=[(last[key] - first[key]) * 1000 / (length - 1) for key in ids],
            output_sha256=digest(ordered), output_ids=ordered,
        )

    def close(self):
        if self.args.engine == "xjk":
            self.engine.destroy()
        elif self.args.engine == "nano":
            atexit.unregister(self.engine.exit)
            self.engine.exit()
        else:
            shutdown = getattr(self.engine.llm_engine.engine_core, "shutdown", None)
            if shutdown:
                shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", required=True, choices=("xjk", "nano", "vllm"))
    p.add_argument("--model", required=True)
    p.add_argument("--xjk-root", default=str(Path(__file__).resolve().parents[1]))
    p.add_argument("--nano-root", default=str(Path.home() / "nano-vllm"))
    p.add_argument("--batches", default="1,4,8,16")
    p.add_argument("--input-lengths", default="128,512")
    p.add_argument("--output-length", type=int, default=128)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--cg", action="store_true")
    p.add_argument("--compile", dest="compile_model", action="store_true",
                   help="enable xjk static prefill compile / official VLLM_COMPILE; requires --cg")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if args.compile_model and (not args.cg or args.engine == "nano"):
        p.error("--compile requires --cg and engine xjk or vllm")
    args.batches = list(map(int, args.batches.split(",")))
    lengths = list(map(int, args.input_lengths.split(",")))
    if min(args.batches + lengths + [args.warmup, args.reps]) < 1 or args.output_length < 2:
        p.error("Positive batches, lengths, warmup and reps; output length >= 2 required")
    if max(lengths) > 512 or max(lengths) + args.output_length > 4096:
        p.error("Input must fit the 512-token scheduling budget and context")
    out = Path(args.out)
    if out.exists():
        p.error("Use a fresh output path to preserve earlier runs")
    out.parent.mkdir(parents=True, exist_ok=True)

    def write(row):
        with out.open("a") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        if row["kind"] != "sample":
            print(json.dumps(row, ensure_ascii=False), flush=True)

    import torch
    torch.manual_seed(0)
    versions = {}
    for name in ("torch", "vllm", "transformers", "triton", "flash-attn"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    write(dict(kind="metadata", argv=sys.argv, args=vars(args), versions=versions,
               cuda=torch.version.cuda, inventory=inventory(), hostname=socket.gethostname(),
               benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               timing="enqueue + prefill + decode, CPU-visible tokens; excludes loading/warmup/tokenization",
               prefix="none; nano idle hash index cleared before every batch",
               memory="xjk: fixed 128x256 KV blocks; nano/vllm: native .85 memory budget"))
    adapter = Adapter(args)
    write(dict(kind="initialized", config=adapter.config, inventory=inventory()))
    try:
        # Identical natural-language smoke check, saved for cross-engine comparison.
        prompt = "The capital of France is"
        ids = adapter.engine.tokenizer.encode(prompt) if args.engine != "vllm" else adapter.engine.get_tokenizer().encode(prompt)
        check = adapter.measure([ids], 8)
        write(dict(kind="correctness", prompt=prompt, prompt_ids=ids, **check))
        for length in lengths:
            for batch in args.batches:
                prompts = [
                    [((i * 7919 + 10007 + (1000 + request) * 97) % 100000) + 100
                     for i in range(length)]
                    for request in range(batch)
                ]
                for _ in range(args.warmup):
                    adapter.measure(prompts, args.output_length)
                rows = []
                for rep in range(args.reps):
                    row = adapter.measure(prompts, args.output_length)
                    write(dict(kind="sample", input_length=length, batch=batch, rep=rep,
                               prompt_sha256=digest(prompts), **row))
                    rows.append(row)
                write(dict(kind="summary", input_length=length, batch=batch,
                           output_length=args.output_length, reps=args.reps,
                           output_tok_s_median=statistics.median(r["output_tok_s"] for r in rows),
                           output_tok_s_min=min(r["output_tok_s"] for r in rows),
                           output_tok_s_max=max(r["output_tok_s"] for r in rows),
                           ttft_p50_ms=statistics.median(v for r in rows for v in r["ttft_ms"]),
                           tpot_p50_ms=statistics.median(v for r in rows for v in r["tpot_ms"]),
                           deterministic_outputs=len({r["output_sha256"] for r in rows}) == 1,
                           output_hashes=sorted({r["output_sha256"] for r in rows}),
                           inventory=inventory()))
    finally:
        adapter.close()
    write(dict(kind="complete"))


if __name__ == "__main__":
    main()
