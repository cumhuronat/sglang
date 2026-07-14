from torch.nn import Module

from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.compressed_tensors.utils import (
    find_matched_target,
    should_ignore_layer,
)


def test_fused_linear_regex_targets_use_fallback_mapping():
    targets = [r"re:.*mlp\.(gate|up)_proj$"]
    layer_name = "model.language_model.layers.0.mlp.gate_up_proj"

    assert find_matched_target(layer_name, Module(), targets) == targets[0]


def test_fused_gdn_regex_targets_use_fallback_mapping():
    targets = [r"re:.*linear_attn\.(in_proj_qkv|in_proj_z)$"]
    layer_name = "model.language_model.layers.0.linear_attn.in_proj_qkvz"

    assert find_matched_target(layer_name, Module(), targets) == targets[0]


def test_fused_linear_ignore_uses_fallback_mapping():
    layer_name = "model.language_model.layers.0.mlp.gate_up_proj"
    ignore = [
        "model.language_model.layers.0.mlp.gate_proj",
        "model.language_model.layers.0.mlp.up_proj",
    ]

    assert should_ignore_layer(layer_name, ignore)


def test_parent_module_ignore_does_not_suppress_child_linear():
    assert not should_ignore_layer(
        "model.language_model.layers.0.linear_attn.out_proj",
        ["model.language_model.layers.0.linear_attn"],
    )


def test_mixed_precision_config_uses_per_group_format():
    quant_args = {
        "num_bits": 4,
        "type": "float",
        "strategy": "tensor_group",
        "group_size": 16,
        "symmetric": True,
        "dynamic": False,
    }
    activation_args = {**quant_args, "dynamic": "local"}
    config = {
        "format": "mixed-precision",
        "config_groups": {
            "group_0": {
                "format": "nvfp4-pack-quantized",
                "targets": [r"re:.*mlp\.(gate|up)_proj$"],
                "weights": quant_args,
                "input_activations": activation_args,
            }
        },
    }

    scheme = CompressedTensorsConfig._quantization_scheme_map_from_config(config)[
        r"re:.*mlp\.(gate|up)_proj$"
    ]
    assert scheme["format"] == "nvfp4-pack-quantized"
    assert scheme["input_activations"] is not None
