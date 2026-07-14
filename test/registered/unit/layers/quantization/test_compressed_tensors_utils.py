from torch.nn import Module

from sglang.srt.layers.quantization.compressed_tensors.utils import (
    find_matched_target,
    should_ignore_layer,
)


def test_fused_linear_regex_targets_use_fallback_mapping():
    targets = [r"re:.*mlp\.(gate|up)_proj$"]
    layer_name = "model.language_model.layers.0.mlp.gate_up_proj"

    assert find_matched_target(layer_name, Module(), targets) == targets[0]


def test_fused_linear_ignore_uses_fallback_mapping():
    layer_name = "model.language_model.layers.0.mlp.gate_up_proj"
    ignore = [
        "model.language_model.layers.0.mlp.gate_proj",
        "model.language_model.layers.0.mlp.up_proj",
    ]

    assert should_ignore_layer(layer_name, ignore)
