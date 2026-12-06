"""Run without pytest: python -m unittest discover -s tests/unit -p test_shallow_qwen3_moe.py."""

from pathlib import Path
import sys
import tempfile
import unittest

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, PreTrainedTokenizerFast, Qwen3MoeConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
try:
    import make_shallow_qwen3_moe as shallow
except ModuleNotFoundError:
    shallow = None
try:
    import check_shallow_qwen3_moe as checker
except ModuleNotFoundError:
    checker = None


class ShallowCheckpointTests(unittest.TestCase):
    def test_generator_available(self):
        self.assertIsNotNone(shallow, "The shallow Qwen3-MoE checkpoint generator is missing")

    @unittest.skipIf(shallow is None, "generator not implemented")
    def test_only_depth_changes_and_real_geometry_is_preserved(self):
        config = shallow.build_config(layers=2)
        source = shallow.build_config(layers=48)
        a, b = config.to_dict(), source.to_dict()
        a.pop("num_hidden_layers")
        b.pop("num_hidden_layers")
        self.assertEqual(a, b)
        self.assertEqual(config.num_experts, 128)
        self.assertEqual(config.num_experts_per_tok, 8)
        # Includes a 2048 x 128 router matrix in each layer.
        self.assertEqual(shallow.parameter_count(config), 1_868_573_184)
        for layers in (0, -1, 49):
            with self.assertRaises(ValueError):
                shallow.build_config(layers=layers)

    @unittest.skipIf(shallow is None, "generator not implemented")
    def test_checkpoint_reloads_and_decode_matches_full_prefix(self):
        # Small geometry keeps this serialization/initialization test CPU-only.
        config = Qwen3MoeConfig(
            hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            num_experts=8, num_experts_per_tok=2, num_hidden_layers=2,
            vocab_size=64, bos_token_id=1, eos_token_id=2, pad_token_id=0,
            tie_word_embeddings=False, norm_topk_prob=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(WordLevel(
                    {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3,
                     **{f"t{i}": i for i in range(4, 64)}}, unk_token="[UNK]")),
                bos_token="[BOS]", eos_token="[EOS]", pad_token="[PAD]", unk_token="[UNK]",
            )
            tokenizer.save_pretrained(root / "tokenizer")
            for name in ("a", "b"):
                shallow.write_checkpoint(
                    config, root / name, tokenizer_source=str(root / "tokenizer"),
                    seed=42, dtype=torch.float32,
                )
            model = AutoModelForCausalLM.from_pretrained(root / "a").eval()
            other = AutoModelForCausalLM.from_pretrained(root / "b").eval()
            self.assertTrue(all(torch.equal(p, other.state_dict()[n]) for n, p in model.state_dict().items()))
            self.assertTrue(all(torch.equal(p, torch.ones_like(p)) for n, p in model.named_parameters() if "norm.weight" in n))
            self.assertGreater(model.model.embed_tokens.weight.std().item(), 0.01)
            self.assertEqual(len(AutoTokenizer.from_pretrained(root / "a")), 64)
            self.assertEqual(GenerationConfig.from_pretrained(root / "a").pad_token_id, 0)
            with torch.inference_mode():
                prefill = model(torch.tensor([[4, 5, 6]]), use_cache=True)
                decode = model(torch.tensor([[7]]), past_key_values=prefill.past_key_values, use_cache=True)
                full = model(torch.tensor([[4, 5, 6, 7]]), use_cache=False)
            torch.testing.assert_close(decode.logits[:, -1], full.logits[:, -1], atol=1e-5, rtol=1e-5)
            with self.assertRaises(FileExistsError):
                shallow.write_checkpoint(config, root / "a", tokenizer_source=str(root / "tokenizer"))


class LogitComparisonTests(unittest.TestCase):
    def test_checker_available(self):
        self.assertIsNotNone(checker, "The xjk/Transformers forward checker is missing")

    @unittest.skipIf(checker is None, "checker not implemented")
    def test_long_inputs_get_enough_kv_blocks_and_oversize_is_rejected(self):
        self.assertTrue(hasattr(checker, "validation_capacity"), "KV validation capacity calculation is missing")
        self.assertEqual(checker.validation_capacity(2040, 16, 40960), (2056, 9))
        self.assertEqual(checker.validation_capacity(5, 8, 40960), (256, 8))
        for prompt, steps in ((40960, 8), (0, 8), (5, 1)):
            with self.assertRaises(ValueError):
                checker.validation_capacity(prompt, steps, 40960)

    @unittest.skipIf(checker is None, "checker not implemented")
    def test_checks_each_decode_step_and_rejects_missing_or_bad_values(self):
        reference = [torch.tensor([[1.0, 2.0]]), torch.tensor([[3.0, 4.0]])]
        rows = checker.check_logits(reference, reference, atol=0.001, rtol=0.001)
        self.assertEqual([r["phase"] for r in rows], ["prefill", "decode"])
        with self.assertRaises(AssertionError):
            checker.check_logits(reference[:1], reference, atol=0.001, rtol=0.001)
        with self.assertRaises(AssertionError):
            checker.check_logits([reference[0], torch.zeros(1, 2)], reference, atol=0.001, rtol=0.001)
        with self.assertRaises(AssertionError):
            checker.check_logits([], [], atol=0.001, rtol=0.001)


if __name__ == "__main__":
    unittest.main()
