"""Create two isolated source snapshots for a xjk backend experiment.

Run on the server with --repo . --experiment ~/bench-tilelang.
The production repository is read only. The experiment must already contain
the pinned upstream/ sources and compare_engines.py.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--experiment", type=Path, required=True)
    args = p.parse_args()
    native = args.experiment / "native"
    adapted = args.experiment / "tilelang-xjk"
    if native.exists() or adapted.exists():
        p.error("Use a fresh experiment directory")
    hashes = {}
    for subtree in ("utils", "src"):
        for source in (args.repo / subtree).rglob("*"):
            if not source.is_file() or source.suffix not in (".py", ".cu", ".cuh", ".cpp", ".h"):
                continue
            relative = source.relative_to(args.repo)
            target = native / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            hashes[str(relative)] = hashlib.sha256(source.read_bytes()).hexdigest()
    shutil.copytree(native, adapted)
    kernels = adapted / "src/moe/kernels"
    shutil.copyfile(args.experiment / "upstream/grouped.py", kernels / "grouped.py")
    wrapper = (args.experiment / "upstream/tilelang_sm89.py").read_text()
    # Old xjk loads [up, gate]. Interpret these two halves accordingly; no
    # extra weight copy, launch or change to the GEMM schedule is introduced.
    wrapper = wrapper.replace("gate, up = first(", "up, gate = first(")
    wrapper += '''

def forward(*, hidden_states, topk_ids, topk_weights, w13_weight, w2_weight):
    return fused_moe(hidden_states, topk_ids, topk_weights, w13_weight, w2_weight)
'''
    (kernels / "tilelang_sm89.py").write_text(wrapper)
    fused = adapted / "src/moe/fused.py"
    text = fused.read_text()
    text = text.replace("from .kernels import triton as triton_moe",
                        "from .kernels import triton as triton_moe\nfrom .kernels import tilelang_sm89 as experimental_tilelang")
    assert text.count("return triton_moe.forward(") == 1
    text = text.replace("return triton_moe.forward(", "return experimental_tilelang.forward(")
    fused.write_text(text)
    # The original CLI still calls its backend 'triton'; record the actual
    # backend explicitly in metadata and initialization records.
    runner = (args.experiment / "compare_engines.py").read_text()
    runner = runner.replace('"flash-attn"):', '"flash-attn", "tilelang"):')
    runner = runner.replace('prefix="none; nano idle hash index cleared before every batch",',
                            'experiment_backend=os.environ["MOE_EXPERIMENT_BACKEND"],\n               prefix="none; nano idle hash index cleared before every batch",')
    runner = runner.replace('write(dict(kind="initialized", config=adapter.config, inventory=inventory()))',
                            'write(dict(kind="initialized", actual_moe_backend=os.environ["MOE_EXPERIMENT_BACKEND"], config=adapter.config, inventory=inventory()))')
    (args.experiment / "compare_engines_experiment.py").write_text(runner)
    (args.experiment / "snapshot-manifest.json").write_text(json.dumps(dict(
        original_files=hashes,
        adapted_files={str(f.relative_to(adapted)): hashlib.sha256(f.read_bytes()).hexdigest()
                       for f in adapted.rglob("*") if f.is_file()},
        changes=["SM120 guard -> SM89", "interpret old xjk [up, gate] layout",
                 "redirect triton dispatch in isolated copy to experimental TileLang forward"],
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
