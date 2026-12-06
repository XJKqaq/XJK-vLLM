"""Compare actual xjk prefill/KV-cache decode logits against Transformers.

Models run sequentially to avoid holding both sets of weights on the GPU.
The reference consumes xjk's generated tokens, so every step has the same input
even if floating-point differences change a near-tied greedy decision.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def check_logits(actual: list[torch.Tensor], reference: list[torch.Tensor], *, atol: float, rtol: float) -> list[dict]:
    assert actual and len(actual) == len(reference), "Missing prefill or decode logits"
    rows = []
    for step, (got, want) in enumerate(zip(actual, reference)):
        torch.testing.assert_close(got.float(), want.float(), atol=atol, rtol=rtol, msg=lambda msg: f"step {step}: {msg}")
        error = (got.float() - want.float()).abs()
        rows.append({
            "step": step, "phase": "prefill" if step == 0 else "decode",
            "max_abs_error": error.max().item(), "mean_abs_error": error.mean().item(),
            "greedy_match": bool(torch.equal(got.argmax(-1), want.argmax(-1))),
        })
    return rows


def validation_capacity(prompt_tokens: int, steps: int, max_positions: int) -> tuple[int, int]:
    required = prompt_tokens + steps
    if prompt_tokens < 1 or steps < 2 or required > max_positions:
        raise ValueError("Need a nonempty prompt, >=2 steps, and prompt + steps within model context")
    return max(256, required), max(8, (required + 255) // 256)


def run_xjk(model_path: Path, prompt_ids: list[int], steps: int, *, cg: bool, backend: str) -> tuple[list[int], list[torch.Tensor], list[dict], float]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src import Engine, EngineConfig, SamplingParams
    from src.moe import clear_fused_state

    hf = AutoConfig.from_pretrained(model_path)
    context_len, num_blocks = validation_capacity(len(prompt_ids), steps, hf.max_position_embeddings)
    torch.cuda.reset_peak_memory_stats()
    config = EngineConfig(
        model=str(model_path), enforce_eager=not cg, torch_compile=False,
        context_len=context_len, max_num_seqs=1,
        max_num_batched_tokens=max(256, len(prompt_ids)), num_kvcache_blocks=num_blocks,
        prefix_backend="none", dtype="bfloat16", moe_backend=backend,
    )
    engine = Engine(config)
    logits: list[torch.Tensor] = []
    routes: list[dict] = []
    handles = []
    try:
        model = engine._client.engine_core.executor.worker.model
        if model is None:
            raise RuntimeError("xjk worker model has not been initialized")

        # TP=1 only: retain exact greedy behavior while collecting full logits.
        # LM head/argmax run outside the decode CUDA Graph in this engine.
        def capture_argmax(hidden: torch.Tensor) -> torch.Tensor:
            result = model.compute_logits(hidden)
            logits.append(result.detach().float().cpu())
            return result.argmax(dim=-1)

        model.argmax = capture_argmax
        if not cg:
            def router_hook(layer: int):
                def record(module, inputs, output):
                    routes.append({
                        "layer": layer, "tokens": int(output.shape[0]),
                        "first_token_experts": output[0].float().topk(config.hf_config.num_experts_per_tok).indices.cpu().tolist(),
                    })
                return record
            for layer, block in enumerate(model.model.layers):
                handles.append(block.mlp.gate.register_forward_hook(router_hook(layer)))
        seq = engine.add_request(prompt_ids, SamplingParams(temperature=0.0, max_tokens=steps, ignore_eos=True))
        while not seq.is_finished:
            engine.step()
        tokens = list(seq.token_ids[seq.num_prompt_tokens:])
        if len(tokens) != steps or len(logits) != steps:
            raise AssertionError(f"Expected {steps} steps, got {len(tokens)} tokens/{len(logits)} logits")
        peak = torch.cuda.max_memory_allocated() / 1024**3
    finally:
        for handle in handles:
            handle.remove()
        engine.destroy()
        clear_fused_state()
    return tokens, logits, routes, peak


@torch.inference_mode()
def run_reference(model_path: Path, prompt_ids: list[int], tokens: list[int]) -> list[torch.Tensor]:
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda").eval()
    reference = []
    cache = None
    for step in range(len(tokens)):
        ids = prompt_ids if step == 0 else [tokens[step - 1]]
        out = model(torch.tensor([ids], device="cuda"), past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        reference.append(out.logits[:, -1].float().cpu())
    return reference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompt", default="Hello, my name is")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--cg", action="store_true", help="Validate xjk decode CUDA Graph replay")
    parser.add_argument("--moe-backend", choices=("triton", "cutlass", "auto"), default="triton")
    parser.add_argument("--atol", type=float, default=0.08)
    parser.add_argument("--rtol", type=float, default=0.03)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("--steps must be >=2 to check both prefill and decode")
    if not torch.cuda.is_available():
        parser.error("CUDA GPU required; use the CPU unit tests for lightweight local checks")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    path = args.model.expanduser().resolve()
    hf = AutoConfig.from_pretrained(path)
    if hf.model_type != "qwen3_moe":
        parser.error("--model must be a qwen3_moe checkpoint")
    prompt_ids = AutoTokenizer.from_pretrained(path).encode(args.prompt)
    try:
        validation_capacity(len(prompt_ids), args.steps, hf.max_position_embeddings)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"xjk: prefill {len(prompt_ids)} tokens, then {args.steps - 1} cached decode steps", flush=True)
    tokens, actual, routes, peak = run_xjk(path, prompt_ids, args.steps, cg=args.cg, backend=args.moe_backend)
    gc.collect()
    torch.cuda.empty_cache()
    print("Transformers: same checkpoint, same token inputs, separate KV cache", flush=True)
    reference = run_reference(path, prompt_ids, tokens)
    rows = check_logits(actual, reference, atol=args.atol, rtol=args.rtol)
    report = {
        "passed": True, "model": str(path), "gpu": torch.cuda.get_device_name(),
        "num_hidden_layers": hf.num_hidden_layers, "num_experts": hf.num_experts,
        "top_k": hf.num_experts_per_tok, "cuda_graph": args.cg,
        "moe_backend": args.moe_backend, "atol": args.atol, "rtol": args.rtol,
        "prompt_ids": prompt_ids, "generated_ids": tokens, "xjk_peak_allocated_gib": peak,
        "steps": rows, "routing": routes,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    for row in rows:
        print(f"PASS step={row['step']} {row['phase']}: max_abs={row['max_abs_error']:.6f}, mean_abs={row['mean_abs_error']:.6f}, greedy_match={row['greedy_match']}")
    if routes:
        print("First routing sample:", json.dumps(routes[0]))
    print(f"PASS: {len(rows)} steps; xjk peak allocated {peak:.3f} GiB")


if __name__ == "__main__":
    main()
