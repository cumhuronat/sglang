from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Optional

import torch

from sglang.jit_kernel.utils import cache_once, load_jit, make_cpp_args
from sglang.kernel_api_logging import debug_kernel_api
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sgl_kernel.scalar_type import ScalarType
    from tvm_ffi.module import Module

# Constants matching device::marlin:: in marlin.cuh
_MAX_THREAD_N = 256


@functools.cache
def _parse_tile_overrides(raw: str) -> dict[tuple[int, int], tuple[int, int]]:
    """Parse ``N,K:thread_k,thread_n`` entries separated by semicolons."""
    overrides: dict[tuple[int, int], tuple[int, int]] = {}
    if not raw.strip():
        return overrides

    for entry in raw.split(";"):
        try:
            shape, tile = entry.strip().split(":", maxsplit=1)
            size_n, size_k = (int(value.strip()) for value in shape.split(","))
            thread_k, thread_n = (int(value.strip()) for value in tile.split(","))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "SGLANG_MARLIN_TILE_OVERRIDES must use 'N,K:thread_k,thread_n;...' syntax"
            ) from exc
        if min(size_n, size_k, thread_k, thread_n) <= 0:
            raise ValueError("Marlin tile override values must all be positive")
        if thread_k % 64 != 0 or thread_n % 64 != 0:
            raise ValueError("Marlin thread_k/thread_n overrides must be multiples of 64")
        key = (size_n, size_k)
        if key in overrides:
            raise ValueError(f"Duplicate Marlin tile override for N,K={key}")
        overrides[key] = (thread_k, thread_n)
    return overrides


def _resolve_tile_override(
    size_n: int,
    size_k: int,
    thread_k: Optional[int],
    thread_n: Optional[int],
) -> tuple[int, int]:
    if (thread_k is None) != (thread_n is None):
        raise ValueError("thread_k and thread_n must be provided together")
    if thread_k is not None:
        assert thread_n is not None
        return thread_k, thread_n
    return _parse_tile_overrides(envs.SGLANG_MARLIN_TILE_OVERRIDES.get()).get(
        (size_n, size_k), (-1, -1)
    )


@cache_once
def _jit_gptq_marlin_module(dtype: torch.dtype, pipe_stages: int) -> Module:
    if not 1 <= pipe_stages <= 8:
        raise ValueError(f"Marlin pipe stages must be in [1, 8], got {pipe_stages}")
    cpp_args = make_cpp_args(dtype)
    return load_jit(
        "gptq_marlin",
        *cpp_args,
        f"stages{pipe_stages}",
        cuda_files=["gemm/marlin/gptq_marlin.cuh"],
        cuda_wrappers=[("gptq_marlin_gemm", f"gptq_marlin_gemm<{cpp_args}>")],
        extra_cuda_cflags=[f"-DMARLIN_PIPE_STAGES={pipe_stages}"],
    )


def _or_empty(
    t: Optional[torch.Tensor], device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    return t if t is not None else torch.empty(0, device=device, dtype=dtype)


@debug_kernel_api
def gptq_marlin_gemm(
    a: torch.Tensor,
    c: Optional[torch.Tensor],
    b_q_weight: torch.Tensor,
    b_scales: torch.Tensor,
    global_scale: Optional[torch.Tensor],
    b_zeros: Optional[torch.Tensor],
    g_idx: Optional[torch.Tensor],
    perm: Optional[torch.Tensor],
    workspace: torch.Tensor,
    b_q_type: ScalarType,
    size_m: int,
    size_n: int,
    size_k: int,
    is_k_full: bool = True,
    use_atomic_add: bool = False,
    use_fp32_reduce: bool = False,
    is_zp_float: bool = False,
    thread_k: Optional[int] = None,
    thread_n: Optional[int] = None,
) -> torch.Tensor:
    device = a.device

    # Allocate output if not provided
    if c is None:
        c = torch.empty((size_m, size_n), dtype=a.dtype, device=device)

    # Early return for zero-size M
    if size_m == 0:
        return c

    # Determine activation ordering
    has_act_order = (
        g_idx is not None
        and perm is not None
        and g_idx.numel() > 0
        and perm.numel() > 0
    )

    # Allocate c_tmp for fp32 reduce
    if use_fp32_reduce:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        max_m_block = min(((size_m + 15) // 16) * 16, 64)
        c_tmp = torch.empty(
            sms * max_m_block * _MAX_THREAD_N,
            dtype=torch.float32,
            device=device,
        )
    else:
        c_tmp = torch.empty(0, dtype=torch.float32, device=device)

    # Allocate a_tmp for act_order column permutation
    if has_act_order:
        a_tmp = torch.empty((size_m, size_k), dtype=a.dtype, device=device)
    else:
        a_tmp = torch.empty(0, dtype=a.dtype, device=device)

    # Convert Optional tensors to empty tensors
    global_scale_t = _or_empty(global_scale, device, a.dtype)
    b_zeros_t = _or_empty(b_zeros, device, torch.int32)
    g_idx_t = _or_empty(g_idx, device, torch.int32)
    perm_t = _or_empty(perm, device, torch.int32)

    thread_k_value, thread_n_value = _resolve_tile_override(
        size_n, size_k, thread_k, thread_n
    )

    module = _jit_gptq_marlin_module(
        a.dtype, envs.SGLANG_MARLIN_PIPE_STAGES.get()
    )
    module.gptq_marlin_gemm(
        a,
        b_q_weight,
        b_scales,
        global_scale_t,
        b_zeros_t,
        g_idx_t,
        perm_t,
        c,
        c_tmp,
        a_tmp,
        workspace,
        b_q_type.id,
        is_k_full,
        use_atomic_add,
        use_fp32_reduce,
        is_zp_float,
        thread_k_value,
        thread_n_value,
    )

    return c
