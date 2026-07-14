import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp8LinearMethod
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP


class _Projection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        )
        self.quant_method = object()


def _make_draft():
    draft = Qwen3_5ForCausalLMMTP.__new__(Qwen3_5ForCausalLMMTP)
    torch.nn.Module.__init__(draft)
    draft.model = torch.nn.Module()
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.gate_up_proj = _Projection()
    layer.mlp.down_proj = _Projection()
    layer.self_attn = torch.nn.Module()
    layer.self_attn.qkv_proj = _Projection()
    layer.self_attn.o_proj = _Projection()
    draft.model.layers = torch.nn.ModuleList([layer])
    return draft


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("scope,expected", [("mlp", 2), ("body", 4)])
def test_qwen35_mtp_online_fp8(scope: str, expected: int):
    draft = _make_draft()
    with envs.SGLANG_EAGLE_DRAFT_FP8_SCOPE.override(scope):
        draft._maybe_online_quantize_draft_fp8()

    converted = [
        module
        for module in draft.modules()
        if isinstance(getattr(module, "quant_method", None), ModelOptFp8LinearMethod)
    ]
    assert len(converted) == expected
    for layer in converted:
        assert layer.weight.dtype == torch.float8_e4m3fn
        assert layer.weight.stride(0) == 1
        assert layer.input_scale is None
        assert layer._online_fp8_ready
        # The generic loader's post-load pass must leave ready tensors alone.
        weight = layer.weight
        layer.quant_method.process_weights_after_loading(layer)
        assert layer.weight is weight
