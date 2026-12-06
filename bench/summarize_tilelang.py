"""Validate completed TileLang experiments and export paired measurements."""
import argparse
import csv
import json
from pathlib import Path


def read(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[-1]["kind"] == "complete", f"Incomplete run: {path}"
    return rows


def csv_file(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    operator = read(root / "operator-013.jsonl")
    numerical = [r for r in operator if "pass_check" in r]
    assert all(r["pass_check"] for r in numerical)
    latency = {(r["tokens"], r["scope"], r["mode"], r["backend"]): r
               for r in operator if r["kind"] == "latency"}
    assert len(latency) == 72
    pairs = []
    for tokens in (1, 4, 8, 16, 128, 512):
        for scope in ("full_moe", "gemm1", "gemm2"):
            for mode in ("graph", "eager"):
                a, b = [latency[tokens, scope, mode, backend] for backend in ("triton", "tilelang_sm89")]
                pairs.append(dict(tokens=tokens, scope=scope, mode=mode,
                                  triton_us=a["cuda_us_median"], tilelang_us=b["cuda_us_median"],
                                  tilelang_latency_change_pct=(b["cuda_us_median"] / a["cuda_us_median"] - 1) * 100,
                                  speedup=a["cuda_us_median"] / b["cuda_us_median"],
                                  triton_min_us=a["cuda_us_min"], triton_max_us=a["cuda_us_max"],
                                  tilelang_min_us=b["cuda_us_min"], tilelang_max_us=b["cuda_us_max"]))
    runs, end_to_end = {}, []
    for backend in ("triton", "tilelang_sm89"):
        for mode in ("cg", "eager"):
            rows = read(root / f"end-to-end-{backend}-{mode}.jsonl")
            assert len([r for r in rows if r["kind"] == "sample"]) == 6
            metadata = next(r for r in rows if r["kind"] == "metadata")
            assert metadata["experiment_backend"] == backend
            runs[backend, mode] = rows
    for mode in ("cg", "eager"):
        for length in (128, 512):
            a, b = [next(r for r in runs[backend, mode] if r["kind"] == "summary" and r["input_length"] == length)
                    for backend in ("triton", "tilelang_sm89")]
            aa, bb = [[r for r in runs[backend, mode] if r["kind"] == "sample" and r["input_length"] == length]
                      for backend in ("triton", "tilelang_sm89")]
            assert all(x["prompt_sha256"] == y["prompt_sha256"] for x, y in zip(aa, bb))
            assert all(x["output_tokens"] == 512 for x in aa + bb)
            first = [next((i + 1 for i, (x, y) in enumerate(zip(ax, bx)) if x != y), None)
                     for ax, bx in zip(aa[0]["output_ids"], bb[0]["output_ids"])]
            end_to_end.append(dict(mode=mode, batch=4, input_length=length, output_length=128,
                                   triton_tok_s=a["output_tok_s_median"], tilelang_tok_s=b["output_tok_s_median"],
                                   throughput_change_pct=(b["output_tok_s_median"] / a["output_tok_s_median"] - 1) * 100,
                                   triton_min_tok_s=a["output_tok_s_min"], triton_max_tok_s=a["output_tok_s_max"],
                                   tilelang_min_tok_s=b["output_tok_s_min"], tilelang_max_tok_s=b["output_tok_s_max"],
                                   triton_ttft_ms=a["ttft_p50_ms"], tilelang_ttft_ms=b["ttft_p50_ms"],
                                   triton_tpot_ms=a["tpot_p50_ms"], tilelang_tpot_ms=b["tpot_p50_ms"],
                                   exact_output_match=all(x["output_ids"] == y["output_ids"] for x, y in zip(aa, bb)),
                                   triton_repeatable=a["deterministic_outputs"], tilelang_repeatable=b["deterministic_outputs"],
                                   first_divergence_positions=json.dumps(first)))
    smoke = {f"{backend}/{mode}": next(r for r in rows if r["kind"] == "correctness")["output_ids"]
             for (backend, mode), rows in runs.items()}
    report = dict(operator_pairs=pairs, numerical_checks=numerical, end_to_end=end_to_end,
                  metadata=operator[0], smoke_outputs=smoke,
                  checks=dict(operator_complete=True, operator_numerical_count=len(numerical),
                              end_to_end_runs=4, end_to_end_samples=24, same_prompt_hashes=True))
    (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    csv_file(root / "operator-comparison.csv", pairs)
    csv_file(root / "end-to-end-comparison.csv", end_to_end)
    print(json.dumps(report["checks"]))
    for row in end_to_end:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
