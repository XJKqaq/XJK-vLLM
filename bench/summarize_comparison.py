"""Validate raw comparison samples and export CSV/JSON without rounding inputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


def load_run(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or rows[-1]["kind"] != "complete":
        raise ValueError(f"Incomplete run: {path}")
    meta = rows[0]
    args = meta["args"]
    summaries = [row for row in rows if row["kind"] == "summary"]
    expected = len(args["batches"]) * len(args["input_lengths"].split(","))
    if len(summaries) != expected:
        raise ValueError(f"Expected {expected} cases in {path}, got {len(summaries)}")
    expected_keys = {(length, batch) for length in map(int, args["input_lengths"].split(","))
                     for batch in args["batches"]}
    assert {(r["input_length"], r["batch"]) for r in summaries} == expected_keys
    samples = {}
    result = []
    for summary in summaries:
        key = (summary["input_length"], summary["batch"])
        case = [r for r in rows if r["kind"] == "sample"
                and (r["input_length"], r["batch"]) == key]
        assert len(case) == args["reps"]
        assert {row["rep"] for row in case} == set(range(args["reps"]))
        assert len({row["prompt_sha256"] for row in case}) == 1
        for row in case:
            assert len(row["output_ids"]) == key[1]
            assert row["output_tokens"] == key[1] * args["output_length"]
            assert all(len(tokens) == args["output_length"] for tokens in row["output_ids"])
            assert row["output_sha256"] == hashlib.sha256(json.dumps(row["output_ids"]).encode()).hexdigest()
            assert math.isclose(row["output_tok_s"], row["output_tokens"] / row["wall_s"])
        assert math.isclose(summary["output_tok_s_median"], statistics.median(r["output_tok_s"] for r in case))
        assert math.isclose(summary["output_tok_s_min"], min(r["output_tok_s"] for r in case))
        assert math.isclose(summary["output_tok_s_max"], max(r["output_tok_s"] for r in case))
        for metric in ("ttft", "tpot"):
            assert all(len(r[f"{metric}_ms"]) == key[1] for r in case)
            assert math.isclose(summary[f"{metric}_p50_ms"],
                                statistics.median(v for r in case for v in r[f"{metric}_ms"]))
        assert summary["deterministic_outputs"] == (len({r["output_sha256"] for r in case}) == 1)
        samples[key] = case
        # Preserve all native readings, but extract only GPUs used by this engine.
        devices = meta["args"]["tp"] * meta["args"]["pp"]
        memories = [float(line.split(",")[3].strip().split()[0])
                    for line in summary["inventory"].splitlines()[:devices]]
        result.append(dict(
            run=path.stem, model=Path(args["model"]).name,
            engine=args["engine"], mode="cg" if args["cg"] else "eager",
            tp=args["tp"], pp=args["pp"], input_length=key[0], batch=key[1],
            output_length=args["output_length"], reps=args["reps"],
            output_tok_s=summary["output_tok_s_median"],
            output_tok_s_min=summary["output_tok_s_min"],
            output_tok_s_max=summary["output_tok_s_max"],
            ttft_ms=summary["ttft_p50_ms"], tpot_ms=summary["tpot_p50_ms"],
            gpu_memory_mib=memories, gpu_memory_sum_mib=sum(memories),
            deterministic_outputs=summary["deterministic_outputs"],
        ))
    return dict(metadata=meta, cases=result, samples=samples,
                correctness=next(row for row in rows if row["kind"] == "correctness"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    runs, issues = {}, []
    for path in sorted(args.directory.glob("*.jsonl")):
        try:
            runs[path.stem] = load_run(path)
        except ValueError as exc:
            issues.append(str(exc))
    comparisons = []
    names = list(runs)
    for index, left_name in enumerate(names):
        left = runs[left_name]
        for right_name in names[index + 1:]:
            right = runs[right_name]
            la, ra = left["metadata"]["args"], right["metadata"]["args"]
            if (la["model"], la["tp"], la["pp"]) != (ra["model"], ra["tp"], ra["pp"]):
                continue
            for key in left["samples"].keys() & right["samples"].keys():
                ls, rs = left["samples"][key], right["samples"][key]
                assert ls[0]["prompt_sha256"] == rs[0]["prompt_sha256"]
                exact = all(a["output_ids"] == b["output_ids"] for a, b in zip(ls, rs))
                equal = total = 0
                for a, b in zip(ls, rs):
                    for x, y in zip(a["output_ids"], b["output_ids"]):
                        equal += sum(p == q for p, q in zip(x, y))
                        total += len(x)
                comparisons.append(dict(
                    left=left_name, right=right_name, input_length=key[0], batch=key[1],
                    exact_output_match=exact, token_position_match=equal / total,
                    right_over_left_throughput=statistics.median(r["output_tok_s"] for r in rs)
                    / statistics.median(r["output_tok_s"] for r in ls),
                ))
    cases = [case for run in runs.values() for case in run["cases"]]
    report = dict(
        cases=cases, comparisons=comparisons, issues=issues,
        smoke_tokens={name: run["correctness"]["output_ids"] for name, run in runs.items()},
        environments={name: run["metadata"]["versions"] for name, run in runs.items()},
        caveats=[
            "nano has no MoE/PP implementation; Dense results do not predict MoE performance",
            "native nano temperature=1e-6 versus greedy=0 for xjk/vLLM",
            "prefix misses in all timed runs; radix/hash hit performance is not measured",
            "xjk fixed 128x256 KV blocks; nano/vLLM .85 native KV allocation; memory is reservation, not minimum need",
            "CPU-visible first/last tokens, includes enqueue/prefill/decode, excludes load/warmup/tokenization",
            "shared CPU/PCIe resources and power can affect timing; record device isolation for each run",
            "only three timing repetitions; token equality is a limited numerical check, not a task accuracy evaluation",
            "sequential timing order; GPU temperature and CPU load may vary",
            "Torch/CUDA versions can differ across engines; environments are recorded separately",
            "check per-run compile configuration; nano retains its native compiled sampler",
            "inspect official MoE logs for missing tuning configurations and backend fallbacks",
        ],
    )
    (args.directory / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    if cases:
        with (args.directory / "comparison.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(cases[0]))
            writer.writeheader()
            writer.writerows(cases)
    print(f"Validated {len(runs)} complete runs, {len(cases)} cases, {len(comparisons)} output comparisons")
    for issue in issues:
        print(issue)


if __name__ == "__main__":
    main()
