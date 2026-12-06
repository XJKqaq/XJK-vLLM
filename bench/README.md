"""Bench vs official vLLM + MoE e2e latency.

Install official vLLM in a **separate** env (do not mix into this project's
Torch/FlashInfer stack)::

    # example
    uv venv ~/venvs/vllm-official
    uv pip install vllm --python ~/venvs/vllm-official/bin/python

Then::

    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    # our engine
    PYTHONPATH=. python bench/moe_e2e.py --devices 1
    # compare (uses VLLM_BIN or python -c import vllm)
    PYTHONPATH=. python bench/vs_vllm.py --model dense --devices 1 \\
        --vllm-python ~/venvs/vllm-official/bin/python
    PYTHONPATH=. python bench/vs_vllm.py --model moe --devices 1 \\
        --vllm-python ~/venvs/vllm-official/bin/python

Metrics (both engines, same prompt / max_tokens / greedy)::

    ttft_ms, decode_tok_s, e2e_tok_s, tokens (for correctness spot-check)

MoE matrix (TP / EP / CUDA Graph)::

    bash bench/run_moe_matrix.sh
    # or single cell:
    PYTHONPATH=. python bench/moe_e2e.py --devices 0 --tp 1 --cg --moe-backend triton
    PYTHONPATH=. python bench/moe_e2e.py --devices 0,1 --tp 2 --ep --eager
"""

## Full Qwen3-30B-A3B throughput on four GPUs

From the repository root, activate the server environment and expose four free
GPUs. Weights must already exist on the server; these scripts never download them.
The optional Transformers reference needs `accelerate` and `psutil` (install them in the active environment).

```bash
mkdir -p results
python tools/reference_qwen3_30b.py > results/reference.log 2>&1
python bench/throughput.py \
  --reference results/full-transformers-reference.json \
  --out results/throughput-eager.jsonl > results/throughput-eager.log 2>&1
python bench/throughput.py --cg \
  --reference results/full-transformers-reference.json \
  --out results/throughput-cg.jsonl > results/throughput-cg.log 2>&1
```

Defaults: BF16, TP2×PP2, Triton MoE, prefix cache off, compile off, 128/512 input
tokens, 128 output tokens, batches 1/4/8/16. Each case has two full warmups and
three measured repetitions. Synthetic token IDs are deterministic; EOS is ignored
and actual completion lengths are checked. This is an **offline fixed-length
batch benchmark**, not an online serving capacity measurement.

The main metric is `output_tok_s_median`: total generated tokens divided by batch
wall time, then the median across repetitions. `total_tok_s` includes input too;
do not mix the two. Timing includes enqueue, prefill and decode, and excludes
model loading, warmup, tokenization and network traffic. TTFT includes waiting
within the submitted batch. TPOT is each request's average time after the first
token. Percentiles use the small set of measured requests, not production traffic.

Each JSONL file contains configuration, source and benchmark hashes, GPU inventory,
raw samples, per-case summaries and output hashes. Existing output files are
rejected. A run succeeds only when its final record is `kind=complete`. Compare
the per-repetition hashes across eager/Graph before claiming an equivalent-output
speedup. The eight-token Transformers check is a correctness spot-check, not a
performance baseline or comprehensive model evaluation. GPU inventory records
startup memory only; measure peak usage separately if reporting it.
The script refuses to start when a selected GPU uses more than 512 MiB, or when
the MoE CUDA auxiliary extension cannot load. This preflight does not reserve GPUs;
use an exclusive allocation for strict performance comparisons on a shared server.

## Cross-engine comparison

`compare_engines.py` runs one engine per process using the native step API.
Use separate interpreters for xjk/nano and official vLLM. Dense Qwen3 can be
compared across all three; the supplied nano-vLLM has no MoE or PP implementation.

```bash
python bench/compare_engines.py --engine xjk \
  --model ~/huggingface/Qwen3-30B-A3B --tp 2 --pp 2 --cg \
  --out results/moe-xjk-cg.jsonl
python bench/summarize_comparison.py results
```

Defaults are batches 1/4/8/16, input lengths 128/512, output length 128, two
warmups and three repetitions. Compilation is disabled for xjk and official
vLLM; `--cg` enables decode CUDA Graphs. nano retains its native compiled sampler
and uses temperature 1e-6 because its API rejects greedy temperature zero.
Its idle prefix hash index is cleared outside timing before every batch;
xjk/official prefix caching is disabled. Each result includes full output IDs.

This script does not reserve GPUs or stop existing processes. Run engines
sequentially on idle devices. xjk uses 128 fixed KV blocks; nano/official use
their native 85% memory budget, so memory readings describe reservations,
not the minimum memory needed for the workload. The summarizer validates token
counts, hashes and throughput arithmetic, exports CSV/JSON, and marks exact
output matches separately from throughput ratios.

