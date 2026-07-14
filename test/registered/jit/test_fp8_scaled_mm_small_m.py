"""Tests for the JIT fp8_scaled_mm_small_m kernel (small-M FP8 W8A8 GEMM)."""

import itertools
import sys

import pytest
import torch

from sglang.jit_kernel.fp8_scaled_mm_small_m import fp8_scaled_mm_small_m
from sglang.jit_kernel.utils import get_ci_test_range
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=120, suite="nightly-kernel-1-gpu", nightly=True)

# (N, K) pairs cover the decode-path linear shapes this kernel targets
# (qkv_proj / o_proj / gated ffn slices) plus a tiny-N edge case.
SHAPES = [(7168, 5120), (5120, 5120), (16384, 5120), (5120, 6144), (96, 5120)]
CASES = get_ci_test_range(
    list(itertools.product([1, 3, 8, 16], SHAPES)),
    [
        (1, (7168, 5120)),
        (3, (5120, 6144)),
        (8, (16384, 5120)),
        (16, (7168, 5120)),
        (16, (96, 5120)),
    ],
)
# Odd M values / non-standard shapes exercising predication edges.
ODD_CASES = [(5, (4096, 6144)), (11, (7168, 5120)), (13, (320, 4112))]

RTOL = 1e-2
ATOL = 2e-2


def _requires_fp8_mma() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9)


def _make_inputs(M, N, K, seed=0):
    torch.manual_seed(seed)
    qinput = (torch.randn(M, K, device="cuda") * 2).to(torch.float8_e4m3fn)
    weight = (torch.randn(N, K, device="cuda") * 2).to(torch.float8_e4m3fn).t()
    x_scale = torch.rand(M, device="cuda", dtype=torch.float32) * 0.01 + 0.001
    w_scale = torch.rand(N, device="cuda", dtype=torch.float32) * 0.01 + 0.001
    return qinput, weight, x_scale, w_scale


def _ref(qinput, weight, x_scale, w_scale):
    a = qinput.float() * x_scale[:, None]
    w = weight.float() * w_scale[None, :]
    return (a @ w).to(torch.bfloat16)


@pytest.mark.skipif(not _requires_fp8_mma(), reason="SM89+ (FP8 mma) required")
@pytest.mark.parametrize("num_tokens,shape", CASES + ODD_CASES)
def test_fp8_scaled_mm_small_m_correctness(num_tokens, shape):
    N, K = shape
    qinput, weight, x_scale, w_scale = _make_inputs(num_tokens, N, K)

    out = fp8_scaled_mm_small_m(qinput, weight, x_scale, w_scale)
    ref = _ref(qinput, weight, x_scale, w_scale)

    assert out.shape == (num_tokens, N)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), ref.float(), rtol=RTOL, atol=ATOL)


@pytest.mark.skipif(not _requires_fp8_mma(), reason="SM89+ (FP8 mma) required")
@pytest.mark.parametrize("num_tokens", [1, 8, 16])
def test_fp8_scaled_mm_small_m_matches_triton(num_tokens):
    from sglang.kernels.ops.quantization.fp8_kernel import triton_scaled_mm

    N, K = 5120, 5120
    qinput, weight, x_scale, w_scale = _make_inputs(num_tokens, N, K, seed=1)

    out = fp8_scaled_mm_small_m(qinput, weight, x_scale, w_scale)
    tri = triton_scaled_mm(qinput, weight, x_scale, w_scale, torch.bfloat16)

    # Same math (fp8 tensor cores, f32 accumulation); differences are at
    # bf16 rounding scale.
    torch.testing.assert_close(out.float(), tri.float(), rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not _requires_fp8_mma(), reason="SM89+ (FP8 mma) required")
def test_fp8_scaled_mm_small_m_errors():
    qinput, weight, x_scale, w_scale = _make_inputs(4, 96, 4096)

    bias = torch.randn(96, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="bias"):
        fp8_scaled_mm_small_m(qinput, weight, x_scale, w_scale, bias=bias)

    with pytest.raises(RuntimeError, match="bfloat16"):
        fp8_scaled_mm_small_m(qinput, weight, x_scale, w_scale, out_dtype=torch.float16)

    big_q = torch.zeros(17, 4096, device="cuda", dtype=torch.float8_e4m3fn)
    big_xs = torch.ones(17, device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="M must be"):
        fp8_scaled_mm_small_m(big_q, weight, big_xs, w_scale)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
