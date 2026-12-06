"""Create random HF Qwen3-MoE weights, changing only the number of layers.

No official weights are downloaded. CPU tensors are initialized and saved in
shards; even the complete checkpoint need not fit in CPU memory at once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer, GenerationConfig, Qwen3MoeConfig, Qwen3MoeForCausalLM

SOURCE_CONFIG = Path(__file__).with_name("qwen3_30b_a3b_config.json")
SOURCE_URL = "https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json"


def build_config(layers: int = 2) -> Qwen3MoeConfig:
    source = json.loads(SOURCE_CONFIG.read_text())
    if not 1 <= layers <= source["num_hidden_layers"]:
        raise ValueError("layers must be between 1 and 48")
    source["num_hidden_layers"] = layers
    return Qwen3MoeConfig(**source)


def _weight_shapes(config: Qwen3MoeConfig) -> dict[str, torch.Tensor]:
    # Use the upstream model to define names/shapes without allocating weights.
    with torch.device("meta"):
        model = Qwen3MoeForCausalLM(config)
    return model.state_dict()


def parameter_count(config: Qwen3MoeConfig) -> int:
    return sum(t.numel() for t in _weight_shapes(config).values())


def write_checkpoint(
    config: Qwen3MoeConfig,
    output: Path,
    *,
    tokenizer_source: str,
    seed: int = 42,
    dtype: torch.dtype = torch.bfloat16,
) -> dict:
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}; choose a new directory")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    if len(tokenizer) > config.vocab_size:
        raise ValueError(f"Tokenizer has {len(tokenizer)} entries, model has {config.vocab_size}")
    if tokenizer.eos_token_id != config.eos_token_id:
        raise ValueError("Tokenizer EOS ID does not match the model config")
    shapes = _weight_shapes(config)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish the directory only after every shard and metadata file is complete.
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as tmp:
        staging = Path(tmp) / "model"
        staging.mkdir()
        # HF 4.x serializes torch_dtype; HF 5.x renamed the field to dtype.
        if hasattr(config, "dtype"):
            config.dtype = dtype
        else:
            config.torch_dtype = dtype
        config.save_pretrained(staging)
        tokenizer.save_pretrained(staging)
        GenerationConfig(
            bos_token_id=config.bos_token_id, eos_token_id=config.eos_token_id,
            pad_token_id=config.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id,
            do_sample=False,
        ).save_pretrained(staging)
        shard: dict[str, torch.Tensor] = {}
        weight_map: dict[str, str] = {}
        shard_bytes = total_bytes = shard_id = 0
        max_shard_bytes = 512 * 1024**2

        def flush() -> None:
            nonlocal shard_bytes, shard_id
            if not shard:
                return
            shard_id += 1
            name = f"model-{shard_id:05d}.safetensors"
            save_file(shard, staging / name, metadata={"format": "pt"})
            weight_map.update({key: name for key in shard})
            shard.clear()
            shard_bytes = 0

        for name, shape in shapes.items():
            size = shape.numel() * dtype.itemsize
            if shard and shard_bytes + size > max_shard_bytes:
                flush()
            tensor = torch.empty(shape.shape, dtype=dtype, device="cpu")
            if name.endswith("norm.weight"):
                tensor.fill_(1)
            else:
                tensor.normal_(mean=0, std=config.initializer_range, generator=rng)
            shard[name] = tensor
            shard_bytes += size
            total_bytes += size
        flush()
        index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
        (staging / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
        manifest = {
            "source_config": SOURCE_URL, "seed": seed, "trained": False,
            "num_hidden_layers": config.num_hidden_layers,
            "num_parameters": sum(t.numel() for t in shapes.values()),
            "weight_bytes": total_bytes, "dtype": str(dtype),
            "tokenizer_source": tokenizer_source,
            "transformers_version": __import__("transformers").__version__,
        }
        (staging / "shallow_model.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (staging / "README.md").write_text(
            "# Shallow random Qwen3-MoE\n\n"
            "Random weights for inference-engine learning and correctness checks. "
            "No training or useful language capability.\n\n"
            "Only depth is reduced from the bundled Qwen3-30B-A3B config; "
            "single-layer geometry and tokenizer are retained. "
            "Performance is not representative of the full 48-layer model.\n"
        )
        if output.exists():
            raise FileExistsError(f"Output appeared during generation: {output}")
        staging.rename(output)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path.home() / "huggingface/Qwen3-MoE-2L-Random")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-30B-A3B", help="HF repo or local Qwen3 tokenizer directory")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--dry-run", action="store_true", help="Print geometry and weight size without writing files")
    args = parser.parse_args()
    config = build_config(args.layers)
    dtype = getattr(torch, args.dtype)
    count = parameter_count(config)
    print(f"{args.layers} layers; {count:,} parameters; {count * dtype.itemsize / 1024**3:.3f} GiB weights", flush=True)
    if not args.dry_run:
        manifest = write_checkpoint(config, args.output, tokenizer_source=args.tokenizer, seed=args.seed, dtype=dtype)
        print(json.dumps(manifest, indent=2))
        print(f"Saved: {args.output.expanduser().resolve()}")


if __name__ == "__main__":
    main()
