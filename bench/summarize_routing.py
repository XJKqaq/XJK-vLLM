"""Check experiment completeness and export fused-routing paired results."""
import argparse
import csv
import json
from pathlib import Path


def load(path):
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    assert rows[-1]["kind"] == "complete", f"Incomplete experiment: {path}"
    return rows


def save_csv(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    root = args.directory
    operator = load(root / "routing.jsonl")
    checks = [x for x in operator if x["kind"] == "correctness"]
    assert checks and all(x["pass_check"] for x in checks)
    traces = [x for x in checks if x["label"].startswith("trace/")]
    assert traces, "Real router inputs must be checked"
    timings = {(x["tokens"], x["mode"], x["backend"]): x for x in operator if x["kind"] == "latency"}
    assert len(timings) == 24
    pairs = []
    for m in (1, 4, 8, 16, 128, 512):
        for mode in ("graph", "eager"):
            a, b = (timings[m, mode, backend] for backend in ("native", "fused"))
            pairs.append(dict(tokens=m, mode=mode,
                              native_us=a["cuda_us_median"], fused_us=b["cuda_us_median"],
                              speedup=a["cuda_us_median"] / b["cuda_us_median"],
                              native_min_us=a["cuda_us_min"], native_max_us=a["cuda_us_max"],
                              fused_min_us=b["cuda_us_min"], fused_max_us=b["cuda_us_max"]))
    runs = {(backend, mode): load(root / f"end-to-end-{backend}-{mode}.jsonl")
            for backend in ("native", "fused") for mode in ("cg", "eager")}
    full = []
    for (backend, mode), rows in runs.items():
        metadata = next(x for x in rows if x["kind"] == "metadata")
        assert metadata["routing_backend"] == backend
        assert len([x for x in rows if x["kind"] == "sample"]) == 10
    for mode in ("cg", "eager"):
        for length in (128, 512):
            aa, bb = [[x for x in runs[backend, mode] if x["kind"] == "sample" and x["input_length"] == length]
                      for backend in ("native", "fused")]
            assert len(aa) == len(bb) == 5
            assert all(x["prompt_sha256"] == y["prompt_sha256"] for x, y in zip(aa, bb))
            assert all(x["output_tokens"] == 512 for x in aa + bb)
            a, b = [next(x for x in runs[backend, mode] if x["kind"] == "summary" and x["input_length"] == length)
                    for backend in ("native", "fused")]
            first = [next((i+1 for i, (x, y) in enumerate(zip(ax, bx)) if x != y), None)
                     for ax, bx in zip(aa[0]["output_ids"], bb[0]["output_ids"])]
            full.append(dict(mode=mode, input_length=length, batch=4, output_length=128,
                             native_tok_s=a["output_tok_s_median"], fused_tok_s=b["output_tok_s_median"],
                             throughput_change_pct=(b["output_tok_s_median"] / a["output_tok_s_median"] - 1)*100,
                             native_min_tok_s=a["output_tok_s_min"], native_max_tok_s=a["output_tok_s_max"],
                             fused_min_tok_s=b["output_tok_s_min"], fused_max_tok_s=b["output_tok_s_max"],
                             native_ttft_ms=a["ttft_p50_ms"], fused_ttft_ms=b["ttft_p50_ms"],
                             native_tpot_ms=a["tpot_p50_ms"], fused_tpot_ms=b["tpot_p50_ms"],
                             exact_output_match=all(x["output_ids"] == y["output_ids"] for x, y in zip(aa, bb)),
                             native_repeatable=a["deterministic_outputs"], fused_repeatable=b["deterministic_outputs"],
                             first_divergence_positions=json.dumps(first)))
    report = dict(operator=pairs, numerical=checks, end_to_end=full,
                  checks=dict(numerical_checks=len(checks), real_trace_checks=len(traces),
                              real_trace_rows=sum(x["tokens"] for x in traces),
                              trace_expert_set_mismatches=sum(not x["expert_set_exact"] for x in traces),
                              trace_expert_order_mismatches=sum(not x["expert_order_exact"] for x in traces),
                              trace_weight_nonbitexact=sum(not x["weights_bitexact"] for x in traces),
                              max_trace_weight_error=max(x["max_abs_weight_error"] for x in traces),
                              all_numerical_pass=True, operator_latency_records=24,
                              end_to_end_runs=4, end_to_end_samples=40, same_prompt_hashes=True),
                  metadata=operator[0])
    (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    save_csv(root / "routing-comparison.csv", pairs)
    save_csv(root / "end-to-end-comparison.csv", full)
    print(json.dumps(report["checks"]))
    for row in full: print(json.dumps(row))


if __name__ == "__main__":
    main()
