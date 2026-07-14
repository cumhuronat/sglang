import torch

from sglang.srt.speculative.eagle_worker_v2 import _slice_fp8_lm_head


def test_slice_fp8_hot_lm_head_preserves_transposed_layout():
    vocab, hidden = 32, 16
    rows = torch.arange(vocab * hidden, device="cuda", dtype=torch.uint8).reshape(vocab, hidden)
    target = torch.nn.Module()
    target.weight = torch.nn.Parameter(rows.view(torch.float8_e4m3fn).t(), requires_grad=False)
    target.weight_scale = torch.nn.Parameter(
        torch.arange(vocab, device="cuda", dtype=torch.float32).reshape(vocab, 1),
        requires_grad=False,
    )
    target.input_scale = None
    hot_ids = torch.tensor([1, 7, 19, 31], device="cuda")

    hot = _slice_fp8_lm_head(target, hot_ids)

    assert hot.weight.shape == (hidden, len(hot_ids))
    assert hot.weight.stride(0) == 1
    assert torch.equal(hot.weight.t().contiguous().view(torch.uint8), rows[hot_ids])
    assert torch.equal(hot.weight_scale, target.weight_scale[hot_ids])
