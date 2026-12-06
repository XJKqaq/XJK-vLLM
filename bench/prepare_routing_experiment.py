"""Readonly snapshot of xjk; override only routing inside an experiment copy."""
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
    target = args.experiment / "source"
    if target.exists():
        p.error("Use a fresh experiment source directory")
    original = {}
    for subtree in ("utils", "src"):
        for source in (args.repo / subtree).rglob("*"):
            if source.is_file() and source.suffix in (".py", ".cu", ".cuh", ".cpp", ".h"):
                relative = source.relative_to(args.repo)
                out = target / relative
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, out)
                original[str(relative)] = hashlib.sha256(source.read_bytes()).hexdigest()
    block = target / "src/moe/block.py"
    text = block.read_text()
    assert text.count("class SparseMoeBlock") == 1
    text = text.replace("class SparseMoeBlock", "from .kernels.routing_experiment import route_experts\n\n\nclass SparseMoeBlock")
    block.write_text(text)
    shutil.copyfile(args.experiment / "routing_experiment.py", target / "src/moe/kernels/routing_experiment.py")
    runner = (args.experiment / "compare_engines.py").read_text()
    runner = runner.replace('"flash-attn"):', '"flash-attn", "flashinfer-python"):')
    runner = runner.replace('prefix="none; nano idle hash index cleared before every batch",',
                            'routing_backend=os.environ["MOE_ROUTING_BACKEND"],\n               prefix="none; nano idle hash index cleared before every batch",')
    runner = runner.replace('write(dict(kind="initialized", config=adapter.config, inventory=inventory()))',
                            'write(dict(kind="initialized", routing_backend=os.environ["MOE_ROUTING_BACKEND"], config=adapter.config, inventory=inventory()))')
    (args.experiment / "compare_engines_routing.py").write_text(runner)
    manifest = dict(original_files=original,
                    experiment_files={str(x.relative_to(target)): hashlib.sha256(x.read_bytes()).hexdigest()
                                      for x in target.rglob("*") if x.is_file()},
                    changes=["Override route_experts via experimental import in isolated block.py",
                             "Add routing_experiment.py; all GEMM/activation/reduction/communication sources unchanged"])
    (args.experiment / "snapshot-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(copied_files=len(original), source=str(target))))


if __name__ == "__main__":
    main()
