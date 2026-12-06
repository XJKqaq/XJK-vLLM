"""Small correctness reference on the server; not a performance baseline."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
path = str(Path.home() / "huggingface/Qwen3-30B-A3B")
tokenizer = AutoTokenizer.from_pretrained(path)
prompt = "The capital of France is"
ids = tokenizer.encode(prompt)
model = AutoModelForCausalLM.from_pretrained(
    path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto",
    max_memory={i: "20GiB" for i in range(4)},
).eval()
tokens = []
past = None
inputs = torch.tensor([ids], device=model.get_input_embeddings().weight.device)
with torch.inference_mode():
    for _ in range(8):
        result = model(input_ids=inputs, past_key_values=past, use_cache=True)
        token = int(result.logits[0, -1].argmax())
        tokens.append(token)
        past = result.past_key_values
        inputs = torch.tensor([[token]], device=model.get_input_embeddings().weight.device)
record = {"model": path, "prompt": prompt, "prompt_ids": ids,
          "generated_ids": tokens, "generated_text": tokenizer.decode(tokens),
          "dtype": "bfloat16", "implementation": "Transformers SDPA", "torch": torch.__version__}
out = ROOT / "results/full-transformers-reference.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record), flush=True)
