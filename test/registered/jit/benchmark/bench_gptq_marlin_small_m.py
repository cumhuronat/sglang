"""Cold-L2 benchmark for NVFP4 Marlin decode GEMMs on SM120.

Sweeps the existing small-M tile families and configurable pipeline stages over
the three Qwen3.6-27B production shapes. Each CUDA-graph step rotates through
eight distinct packed-weight replicas; reported latency is per Marlin launch.

Run locally on the non-serving GPU:
    CUDA_VISIBLE_DEVICES=1 python \
        test/registered/jit/benchmark/bench_gptq_marlin_small_m.py
"""

from types import SimpleNamespace

import torch
from sgl_kernel.scalar_type import scalar_types
from sglang.jit_kernel.benchmark import marker
from sglang.jit_kernel.gptq_marlin import gptq_marlin_gemm
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    prepare_nvfp4_layer_for_marlin,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=180, stage="base-b-kernel-benchmark", runner_config="1-gpu-large")

_NUM_WEIGHT_REPLICAS = 8
_GROUP_SIZE = 16


def _make_marlin_weight(size_n: int, size_k: int, dtype: torch.dtype):
    """Create timing-only NVFP4 tensors and reformat them like a loaded layer."""
    layer = torch.nn.Module()
    layer.quant_config = SimpleNamespace(group_size=_GROUP_SIZE)
    layer.output_size_per_partition = size_n
    layer.input_size_per_partition = size_k
    layer.params_dtype = dtype
    layer.weight = torch.nn.Parameter(
        torch.randint(
            0,
            256,
            (size_n, size_k // 2),
            dtype=torch.uint8,
            device="cuda",
        ),
        requires_grad=False,
    )
    layer.weight_scale = torch.nn.Parameter(
        torch.ones(
            (size_n, size_k // _GROUP_SIZE),
            dtype=torch.float8_e4m3fn,
            device="cuda",
        ),
        requires_grad=False,
    )
    layer.weight_global_scale = torch.nn.Parameter(
        torch.ones(1, dtype=dtype, device="cuda"), requires_grad=False
    )
    prepare_nvfp4_layer_for_marlin(layer)
    return layer.weight.detach(), layer.weight_scale.detach(), layer.weight_global_scale


def _run_rotated(
    activation,
    weights,
    scales,
    global_scale,
    outputs,
    workspace,
    size_m,
    size_n,
    size_k,
    thread_k,
    thread_n,
):
    for weight, scale, output in zip(weights, scales, outputs, strict=True):
        gptq_marlin_gemm(
            activation,
            output,
            weight,
            scale,
            global_scale,
            None,
            None,
            None,
            workspace,
            scalar_types.float4_e2m1f,
            size_m,
            size_n,
            size_k,
            use_fp32_reduce=False,
            thread_k=thread_k,
            thread_n=thread_n,
        )
    return outputs[-1]


@marker.parametrize(
    "n,k",
    [(34816, 5120), (5120, 17408), (248320, 5120)],
    [(34816, 5120)],
)
@marker.parametrize("m", [8, 16], [16])
@marker.benchmark(
    "config",
    [
        "tk128_tn128_s4",
        "tk128_tn128_s5",
        "tk128_tn128_s6",
        "tk64_tn128_s4",
        "tk64_tn128_s5",
        "tk64_tn128_s6",
        "tk128_tn64_s4",
        "tk128_tn64_s5",
        "tk128_tn64_s6",
    ],
)
def benchmark(n: int, k: int, m: int, config: str):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (12, 0):
        marker.skip("SM120+ required")

    tile_k, tile_n, stage = (
        int(field.removeprefix(prefix))
        for field, prefix in zip(config.split("_"), ("tk", "tn", "s"), strict=True)
    )
    dtype = torch.bfloat16
    activation = torch.randn((m, k), dtype=dtype, device="cuda") / 10
    weight, scale, global_scale = _make_marlin_weight(n, k, dtype)
    weights = [weight, *(weight.clone() for _ in range(_NUM_WEIGHT_REPLICAS - 1))]
    scales = [scale, *(scale.clone() for _ in range(_NUM_WEIGHT_REPLICAS - 1))]
    outputs = [torch.empty((m, n), dtype=dtype, device="cuda") for _ in weights]

    # prepare_nvfp4_layer_for_marlin creates the same workspace for every shape.
    # It is safe to share across the non-atomic launches in one rotation.
    workspace = marlin_make_workspace(activation.device)
    input_args = (
        activation,
        weights,
        scales,
        global_scale,
        outputs,
        workspace,
        m,
        n,
        k,
        tile_k,
        tile_n,
    )
    bytes_per_launch = (
        activation.nbytes + weight.nbytes + scale.nbytes + global_scale.nbytes + outputs[0].nbytes
    )
    with envs.SGLANG_MARLIN_PIPE_STAGES.override(stage):
        result = marker.do_bench(
            _run_rotated,
            input_args=input_args,
            graph_clone_args=None,
            graph_clone_kwargs=None,
            disable_log_bandwidth=False,
            memory_args=None,
            memory_output=None,
            extra_memory_footprint=bytes_per_launch * _NUM_WEIGHT_REPLICAS,
        )

    return marker.BenchResult(
        result.metrics,
        [time / _NUM_WEIGHT_REPLICAS for time in result.times],
        result.memory_footprint // _NUM_WEIGHT_REPLICAS,
    )


if __name__ == "__main__":
    benchmark.run()
