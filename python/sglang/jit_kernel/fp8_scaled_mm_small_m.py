"""
JIT kernel for small-M FP8 W8A8 scaled GEMM (per-token x per-channel scales).

Drop-in for the CUTLASS fp8_scaled_mm / triton_scaled_mm decode-path calling
convention (see apply_fp8_linear): qinput [M, K] fp8_e4m3 row-major, weight
[K, N] fp8_e4m3 column-major (weight.t() contiguous), x_scale [M] fp32,
w_scale [N] fp32, output [M, N] bf16. Optimized for M in [1, 16].
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.jit_kernel.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_M = 16

# Tuned for SM120 (RTX PRO 6000 Blackwell, 188 SMs) via interleaved config
# sweeps: each warp owns 8 output columns (one mma.m16n8k32 tile), 8 warps
# per block (64 columns) amortize the shared activation tile, and a 3-stage
# cp.async pipeline (2 K-chunks prefetched ahead) keeps the weight stream
# saturated across chunk barriers.
_WARPS_PER_BLOCK = 8
_TILES_PER_WARP = 1
_PIPELINE_STAGES = 3


@cache_once
def _jit_fp8_scaled_mm_small_m_module(
    warps_per_block: int, tiles_per_warp: int, pipeline_stages: int, use_pdl: bool
) -> Module:
    args = make_cpp_args(warps_per_block, tiles_per_warp, pipeline_stages, use_pdl)
    return load_jit(
        "fp8_scaled_mm_small_m",
        *args,
        cuda_files=["gemm/fp8_scaled_mm_small_m.cuh"],
        cuda_wrappers=[
            ("fp8_scaled_mm_small_m", f"Fp8ScaledMMSmallM<{args}>::run"),
        ],
    )


def fp8_scaled_mm_small_m(
    qinput: torch.Tensor,
    weight: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Small-M FP8 W8A8 scaled GEMM:
    out[m, n] = (sum_k qinput[m, k] * weight[k, n]) * x_scale[m] * w_scale[n].

    Args:
        qinput: [M, K] float8_e4m3fn, row-major contiguous, M in [1, 16],
            K a multiple of 16.
        weight: [K, N] float8_e4m3fn, column-major (strides (1, K)).
        x_scale: [M] (or [M, 1]) float32 per-token scale.
        w_scale: [N] (or [N, 1]) float32 per-channel scale.
        out_dtype: only torch.bfloat16 is supported.
        bias: not supported (must be None).

    Returns:
        [M, N] bfloat16 output tensor.
    """
    if bias is not None:
        raise RuntimeError("fp8_scaled_mm_small_m: bias is not supported")
    if out_dtype != torch.bfloat16:
        raise RuntimeError(
            f"fp8_scaled_mm_small_m: only bfloat16 output is supported, got {out_dtype}"
        )
    num_tokens = qinput.shape[0]
    if not 1 <= num_tokens <= MAX_M:
        raise RuntimeError(
            f"fp8_scaled_mm_small_m: M must be in [1, {MAX_M}], got {num_tokens}"
        )
    if torch.cuda.get_device_capability() < (8, 9):
        raise RuntimeError("fp8_scaled_mm_small_m: requires SM89+ for FP8 support")

    out = torch.empty(
        (num_tokens, weight.shape[1]), dtype=torch.bfloat16, device=qinput.device
    )
    module = _jit_fp8_scaled_mm_small_m_module(
        _WARPS_PER_BLOCK, _TILES_PER_WARP, _PIPELINE_STAGES, is_arch_support_pdl()
    )
    module.fp8_scaled_mm_small_m(
        out, qinput, weight, x_scale.reshape(-1), w_scale.reshape(-1)
    )
    return out
