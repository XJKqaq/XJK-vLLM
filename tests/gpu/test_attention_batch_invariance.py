"""Decode attention valid rows must not change when empty requests are padded."""
import pytest
import torch
from src.compute.layers.attention import AttnMetadata, attention, attention_context

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


@torch.inference_mode()
def test_decode_attention_padding_with_full_context_block_table():
    torch.manual_seed(19)
    dtype, device = torch.bfloat16, 'cuda'
    q = torch.randn(16, 16, 128, device=device, dtype=dtype)
    k = torch.randn(16, 2, 128, device=device, dtype=dtype)
    v = torch.randn_like(k)
    pool = torch.randn(2, 1, 128, 256, 2, 128, device=device, dtype=dtype)
    blocks = torch.full((16, 16), -1, device=device, dtype=torch.int32)
    blocks[:, :3] = torch.arange(48, device=device, dtype=torch.int32).view(16, 3)
    lengths = torch.full((16,), 523, device=device, dtype=torch.int32)
    slots = blocks[:, 2] * 256 + 10
    with attention_context(AttnMetadata(pool)):
        for bs in [3, 5, 7, 9, 15]:
            pad = next(n for n in [4, 8, 16] if n >= bs)
            expected = attention(q[:bs], k[:bs], v[:bs], slots[:bs], False,
                                 None, None, 0, 0, blocks[:bs], lengths[:bs], 0, 16, 2, 128)
            pad_slots = slots[:pad].clone(); pad_slots[bs:] = -1
            pad_lengths = lengths[:pad].clone(); pad_lengths[bs:] = 0
            pad_blocks = blocks[:pad].clone(); pad_blocks[bs:] = -1
            actual = attention(q[:pad], k[:pad], v[:pad], pad_slots, False,
                               None, None, 0, 0, pad_blocks, pad_lengths, 0, 16, 2, 128)
            torch.testing.assert_close(actual[:bs], expected, atol=0, rtol=0,
                                       msg=lambda msg: f'batch={bs} padded={pad}: {msg}')
