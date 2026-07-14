"""Benchmark for the JIT fp8_scaled_mm_small_m kernel (small-M FP8 W8A8 GEMM).

Compares against triton_scaled_mm and the sgl-kernel CUTLASS fp8_scaled_mm on
the decode-path linear shapes. All providers share the calling convention:
qinput [M, K] fp8e4m3 row-major, weight [K, N] fp8e4m3 column-major,
x_scale [M] fp32, w_scale [N] fp32, bf16 output.

Run locally:
    python test/registered/jit/benchmark/bench_fp8_scaled_mm_small_m.py
"""

import torch

from sglang.jit_kernel.benchmark import marker
from sglang.jit_kernel.fp8_scaled_mm_small_m import fp8_scaled_mm_small_m
from sglang.kernels.ops.quantization.fp8_kernel import triton_scaled_mm
from sglang.test.ci.ci_register import register_cuda_ci

try:
    from sgl_kernel import fp8_scaled_mm as cutlass_fp8_scaled_mm
except ImportError:
    cutlass_fp8_scaled_mm = None

register_cuda_ci(
    est_time=8, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


def _jit(qinput, weight, x_scale, w_scale, out_dtype):
    return fp8_scaled_mm_small_m(qinput, weight, x_scale, w_scale, out_dtype)


def _triton(qinput, weight, x_scale, w_scale, out_dtype):
    return triton_scaled_mm(qinput, weight, x_scale, w_scale, out_dtype)


def _cutlass(qinput, weight, x_scale, w_scale, out_dtype):
    return cutlass_fp8_scaled_mm(qinput, weight, x_scale, w_scale, out_dtype)


FN_MAP = {
    "jit": _jit,
    "triton": _triton,
    "cutlass": _cutlass,
}


@marker.parametrize(
    "n,k",
    [(7168, 5120), (5120, 5120), (16384, 5120), (5120, 6144), (96, 5120)],
    [(7168, 5120), (5120, 5120)],
)
@marker.parametrize("num_tokens", [1, 8, 16], [1, 16])
@marker.benchmark("impl", ["jit", "triton", "cutlass"])
def benchmark(n: int, k: int, num_tokens: int, impl: str):
    if impl == "cutlass" and cutlass_fp8_scaled_mm is None:
        marker.skip("sgl_kernel fp8_scaled_mm not available in this build")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        marker.skip("SM89+ (FP8 mma) required")

    qinput = torch.randn(num_tokens, k, device="cuda").to(torch.float8_e4m3fn)
    weight = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn).t()
    x_scale = torch.rand(num_tokens, device="cuda", dtype=torch.float32) * 0.01
    w_scale = torch.rand(n, device="cuda", dtype=torch.float32) * 0.01

    return marker.do_bench(
        FN_MAP[impl],
        input_args=(qinput, weight, x_scale, w_scale, torch.bfloat16),
        # All four tensor inputs are read by the kernel; clone them per
        # graph iteration to defeat L2 reuse. The GB/s column then reports
        # bytes(qinput + weight + scales) + bytes(out).
        graph_clone_args=(0, 1, 2, 3),
    )


if __name__ == "__main__":
    benchmark.run()
