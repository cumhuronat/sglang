from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    apply_fp4_marlin_linear,
    prepare_nvfp4_layer_for_marlin,
)
from sglang.srt.speculative.eagle_worker_v2 import (
    _release_raw_nvfp4_lm_head_sidecar,
    _slice_raw_nvfp4_lm_head_for_marlin,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_slice_raw_nvfp4_lm_head_for_marlin():
    torch.manual_seed(2026)
    n, k = 128, 128
    layer = torch.nn.Module().cuda()
    layer.input_size_per_partition = k
    layer.output_size_per_partition = n
    layer.logical_widths = [n]
    layer.params_dtype = torch.bfloat16
    layer.quant_config = SimpleNamespace(group_size=16)
    layer.weight = torch.nn.Parameter(
        torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8),
        requires_grad=False,
    )
    scale_bytes = torch.randint(
        112, 124, (n, k // 16), device="cuda", dtype=torch.uint8
    )
    layer.weight_scale = torch.nn.Parameter(
        scale_bytes.view(torch.float8_e4m3fn), requires_grad=False
    )
    layer.weight_global_scale = torch.nn.Parameter(
        torch.tensor(1.0, device="cuda"), requires_grad=False
    )
    layer._eagle_raw_nvfp4_weight = layer.weight.detach().clone()
    layer._eagle_raw_nvfp4_weight_scale = layer.weight_scale.detach().clone()
    layer._eagle_raw_nvfp4_global_scale = layer.weight_global_scale.detach().clone()

    hot_ids = torch.arange(0, n, 2, device="cuda", dtype=torch.int64)
    hot = _slice_raw_nvfp4_lm_head_for_marlin(layer, hot_ids)
    prepare_nvfp4_layer_for_marlin(layer)
    x = torch.randn(16, k, device="cuda", dtype=torch.bfloat16)

    def apply(module):
        return apply_fp4_marlin_linear(
            x,
            module.weight,
            module.weight_scale,
            module.weight_global_scale,
            module.workspace,
            module.output_size_per_partition,
            module.input_size_per_partition,
        )

    torch.testing.assert_close(apply(hot), apply(layer)[:, hot_ids], rtol=0, atol=0)
    _release_raw_nvfp4_lm_head_sidecar(layer)
    assert not hasattr(layer, "_eagle_raw_nvfp4_weight")
