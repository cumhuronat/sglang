// Small-M FP8 W8A8 scaled GEMM (GEMV-like regime, M in [1, 16]).
//
// Computes out[m, n] = (sum_k a[m, k] * w[k, n]) * x_scale[m] * w_scale[n]
//   a (qinput):  [M, K] fp8_e4m3, row-major contiguous
//   w (weight):  [K, N] fp8_e4m3, column-major (strides {1, K})
//   x_scale:     [M] fp32 (per-token)
//   w_scale:     [N] fp32 (per-channel)
//   out:         [M, N] bf16, contiguous
//
// Design (memory-bound; the K*N fp8 weight stream dominates):
// - The math runs on FP8 tensor cores (mma.sync.m16n8k32.e4m3 with f32
//   accumulation; the plain sm_89 encoding compiles for sm_120). M is
//   padded to the fixed 16-row A fragment with zero rows, which makes the
//   kernel's cost M-independent and leaves the SM almost entirely free for
//   streaming the weight matrix at DRAM rate. One warp owns 8 output
//   columns; a block of kWarps warps owns kWarps*8 columns.
// - Both operands are staged in shared memory as raw fp8 and consumed via
//   ldmatrix (the fp8-as-b16 m8n8 trick yields exactly the mma fragments):
//   the A tile (16 rows, zero-padded beyond M and K) is staged
//   block-cooperatively; each warp stages its own 8 weight columns with
//   fully coalesced cp.async (one 512B contiguous warp-transaction per
//   column step - direct per-lane 4B fragment loads would touch 8 scattered
//   16B segments per transaction and waste half the DRAM bus in 32B
//   sectors). Tiles run through a kStages-deep cp.async pipeline (kStages-1
//   K-chunks prefetched ahead), so the weight stream never drains at chunk
//   barriers.
// - Tile rows are padded by 16 bytes so ldmatrix is bank-conflict-free.

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck, div_ceil, panic

#include <sgl_kernel/utils.cuh>  // For LaunchKernel, SGL_DEVICE, PDL helpers, bf16_t

#include <cuda_bf16.h>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace {

using namespace device;

constexpr int kMaxM = 16;              // A fragment rows (fixed by mma.m16n8k32)
constexpr uint32_t kWarpSize = 32;
constexpr uint32_t kTileCols = 8;      // mma.m16n8k32 covers n=8
constexpr uint32_t kWindowK = 64;      // K elems per mma pair (two k32 mmas)
constexpr uint32_t kChunkK = 256;      // K elems staged per chunk
constexpr uint32_t kChunkWindows = kChunkK / kWindowK;
constexpr uint32_t kRowPad = 16;       // bytes; keeps ldmatrix bank-conflict-free
constexpr uint32_t kRowStride = kChunkK + kRowPad;
constexpr uint32_t kABufBytes = kMaxM * kRowStride;

SGL_DEVICE void cp_async16(void* smem_dst, const void* gmem_src) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(saddr), "l"(gmem_src));
}

SGL_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;");
}

template <int kN>
SGL_DEVICE void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kN));
}

SGL_DEVICE void ldmatrix_x4(uint32_t (&frag)[4], const void* smem_ptr) {
  const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(frag[0]), "=r"(frag[1]), "=r"(frag[2]), "=r"(frag[3])
               : "r"(saddr));
}

SGL_DEVICE void mma_m16n8k32_fp8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int kWarps, int kTiles, int kStages, bool kUsePDL>
__global__ __launch_bounds__(kWarps* kWarpSize) void fp8_scaled_mm_small_m_kernel(
    bf16_t* __restrict__ out,
    const uint8_t* __restrict__ a,
    const uint8_t* __restrict__ w,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const uint32_t M,
    const uint32_t K,
    const uint32_t N) {
  constexpr uint32_t kThreads = kWarps * kWarpSize;
  constexpr uint32_t kColsPerWarp = kTiles * kTileCols;
  constexpr uint32_t kBTileBytes = kColsPerWarp * kRowStride;
  constexpr uint32_t kCols = kWarps * kColsPerWarp;
  constexpr uint32_t kVecsPerRow = kChunkK / 16;

  // Dynamic shared memory layout: A tile stage buffers, then per-warp B
  // tile stage buffers.
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* a_buf[kStages];
#pragma unroll
  for (uint32_t s = 0; s < kStages; ++s) {
    a_buf[s] = smem + s * kABufBytes;
  }
  uint8_t* const b_base = smem + kStages * kABufBytes;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid / kWarpSize;
  const uint32_t lane = tid % kWarpSize;
  const uint32_t col0 = blockIdx.x * kCols + warp_id * kColsPerWarp;
  uint8_t* b_buf[kStages];
#pragma unroll
  for (uint32_t s = 0; s < kStages; ++s) {
    b_buf[s] = b_base + (s * kWarps + warp_id) * kBTileBytes;
  }

  // Zero all A buffers once (rows >= M stay zero for the whole kernel;
  // staging only rewrites rows < M and the K tail).
  {
    uint4* smem_vec = reinterpret_cast<uint4*>(smem);
    constexpr uint32_t kZeroVecs = kStages * kABufBytes / 16;
    for (uint32_t v = tid; v < kZeroVecs; v += kThreads) {
      smem_vec[v] = uint4{0, 0, 0, 0};
    }
  }

  const uint32_t n_chunks = div_ceil(K, kChunkK);
  const uint32_t a_stage_vecs = M * kVecsPerRow;

  // Stage the A rows of chunk `chunk` (block-cooperative). K tails are
  // zeroed: fp8 has NaN encodings, and NaN * 0 would poison the f32
  // accumulators.
  const auto stage_a_chunk = [&](uint32_t chunk) {
    const uint32_t chunk_start = chunk * kChunkK;
    uint8_t* abuf = a_buf[chunk % kStages];
    for (uint32_t v = tid; v < a_stage_vecs; v += kThreads) {
      const uint32_t row = v / kVecsPerRow;
      const uint32_t kk = (v % kVecsPerRow) * 16;
      void* dst = abuf + row * kRowStride + kk;
      if (chunk_start + kk < K) {
        cp_async16(dst, a + row * K + chunk_start + kk);
      } else {
        *static_cast<uint4*>(dst) = uint4{0, 0, 0, 0};
      }
    }
  };

  // Stage this warp's 8 weight columns of chunk `chunk`: one 512-byte
  // contiguous warp transaction per column step, fully coalesced along K.
  // Columns are clamped for a ragged last block; the epilogue masks the
  // stores.
  const auto stage_b_chunk = [&](uint32_t chunk) {
    const uint32_t chunk_start = chunk * kChunkK;
    uint8_t* bbuf = b_buf[chunk % kStages];
    // All 32 lanes participate: kLanesPerCol lanes walk one column each
    // step (a contiguous kChunkK/kColGroups-byte segment per column).
    constexpr uint32_t kLanesPerCol = kChunkK / 16 < kWarpSize ? kChunkK / 16 : kWarpSize;
    constexpr uint32_t kColGroups = kWarpSize / kLanesPerCol;
    const uint32_t c_sub = lane / kLanesPerCol;
    const uint32_t lane_off = (lane % kLanesPerCol) * 16;
#pragma unroll
    for (uint32_t cg = 0; cg < kColsPerWarp; cg += kColGroups) {
      const uint32_t c = cg + c_sub;
      const uint32_t col = min(col0 + c, N - 1);
      const uint8_t* src_col = w + static_cast<size_t>(col) * K + chunk_start;
#pragma unroll
      for (uint32_t off = lane_off; off < kChunkK; off += kLanesPerCol * 16) {
        void* dst = bbuf + c * kRowStride + off;
        if (chunk_start + off < K) {
          cp_async16(dst, src_col + off);
        } else {
          *static_cast<uint4*>(dst) = uint4{0, 0, 0, 0};
        }
      }
    }
  };

  const auto stage_chunk = [&](uint32_t chunk) {
    stage_a_chunk(chunk);
    stage_b_chunk(chunk);
  };

  PDLWaitPrimary<kUsePDL>();
  __syncthreads();  // zero-fill visible before A cp.async overwrites

#pragma unroll
  for (uint32_t s = 0; s < kStages; ++s) {
    if (s < n_chunks) {
      stage_chunk(s);
    }
    cp_async_commit();  // commit even when empty: fixed group accounting
  }

  float acc[kTiles][4] = {};
  // ldmatrix source offsets: A tile row lane%16, +16B column half for the
  // upper lane group; B tile row (= weight column) lane%8, +16B k-half per
  // 8-lane group (x4 matrices = the four 16B halves of one 64-elem window).
  const uint32_t a_off = (lane % 16) * kRowStride + (lane / 16) * 16;
  const uint32_t b_off = (lane % 8) * kRowStride + (lane / 8) * 16;

  for (uint32_t chunk = 0; chunk < n_chunks; ++chunk) {
    cp_async_wait<kStages - 1>();  // A(c)/B(c) staged (later ones in flight)
    __syncthreads();
    const uint8_t* a_lane = a_buf[chunk % kStages] + a_off;
    const uint8_t* b_lane = b_buf[chunk % kStages] + b_off;

    // Fixed trip count: tail windows read zeroed A/B and contribute 0.
#pragma unroll
    for (uint32_t wdx = 0; wdx < kChunkWindows; ++wdx) {
      const uint32_t kk = wdx * kWindowK;
      uint32_t a_frag0[4], a_frag1[4];
      ldmatrix_x4(a_frag0, a_lane + kk);
      ldmatrix_x4(a_frag1, a_lane + kk + 32);
      // One A fragment pair feeds kTiles n8 output tiles.
#pragma unroll
      for (uint32_t t = 0; t < kTiles; ++t) {
        uint32_t b_frag[4];
        ldmatrix_x4(b_frag, b_lane + t * (kTileCols * kRowStride) + kk);
        mma_m16n8k32_fp8(acc[t], a_frag0, b_frag[0], b_frag[1]);
        mma_m16n8k32_fp8(acc[t], a_frag1, b_frag[2], b_frag[3]);
      }
    }
    __syncthreads();  // done reading this buffer before it is restaged
    if (chunk + kStages < n_chunks) {
      stage_chunk(chunk + kStages);
    }
    cp_async_commit();  // one commit per iteration keeps group accounting fixed
  }

  // Epilogue: mma.m16n8 C fragment: lane t holds rows {t/4, t/4+8} and
  // columns col0 + 2*(t%4) + {0, 1}. N % 16 == 0 guarantees column pairs
  // are either fully in or fully out of bounds.
  const uint32_t r0 = lane / 4;
#pragma unroll
  for (uint32_t t = 0; t < kTiles; ++t) {
    const uint32_t c0 = col0 + t * kTileCols + (lane % 4) * 2;
    if (c0 < N) {
      const float ws0 = __ldg(w_scale + c0);
      const float ws1 = __ldg(w_scale + c0 + 1);
#pragma unroll
      for (uint32_t half = 0; half < 2; ++half) {
        const uint32_t r = r0 + half * 8;
        if (r < M) {
          const float xs = __ldg(x_scale + r);
          const __nv_bfloat162 packed = __floats2bfloat162_rn(
              acc[t][2 * half] * xs * ws0, acc[t][2 * half + 1] * xs * ws1);
          *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(r) * N + c0) = packed;
        }
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int kWarps, int kTiles, int kStages, bool kUsePDL>
void launch_fp8_scaled_mm_small_m(
    bf16_t* out,
    const uint8_t* a,
    const uint8_t* w,
    const float* x_scale,
    const float* w_scale,
    uint32_t M,
    uint32_t K,
    uint32_t N,
    DLDevice device) {
  constexpr uint32_t kThreads = kWarps * kWarpSize;
  constexpr uint32_t kBTileBytes = kTiles * kTileCols * kRowStride;
  constexpr uint32_t kCols = kWarps * kTiles * kTileCols;
  constexpr uint32_t kSmemBytes = kStages * (kABufBytes + kWarps * kBTileBytes);
  constexpr auto kernel = fp8_scaled_mm_small_m_kernel<kWarps, kTiles, kStages, kUsePDL>;

  [[maybe_unused]] static const bool attr_once = [] {
    host::RuntimeDeviceCheck(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    return true;
  }();

  const uint32_t grid = host::div_ceil(N, kCols);
  host::LaunchKernel(grid, kThreads, device, kSmemBytes)
      .enable_pdl(kUsePDL)(kernel, out, a, w, x_scale, w_scale, M, K, N);
}

// kWarps: warps per block; kTiles: n8 mma tiles per warp (block covers
// kWarps * kTiles * 8 columns)
// kStages: cp.async pipeline stages (K-chunks in flight)
// kUsePDL: compile-time bool (true on SM90+)
template <int kWarps, int kTiles, int kStages, bool kUsePDL>
struct Fp8ScaledMMSmallM {
  static void run(
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView qinput,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView x_scale,
      const tvm::ffi::TensorView w_scale) {
    using namespace host;

    auto M = SymbolicSize{"num_tokens"};
    auto K = SymbolicSize{"k_dim"};
    auto N = SymbolicSize{"n_dim"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M, K}).with_dtype<fp8_e4m3_t>().with_device(device).verify(qinput);
    TensorMatcher({K, N}).with_strides({1, K}).with_dtype<fp8_e4m3_t>().with_device(device).verify(weight);
    TensorMatcher({M}).with_dtype<fp32_t>().with_device(device).verify(x_scale);
    TensorMatcher({N}).with_dtype<fp32_t>().with_device(device).verify(w_scale);
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);

    const int64_t m = M.unwrap();
    const int64_t k = K.unwrap();
    const int64_t n = N.unwrap();
    RuntimeCheck(1 <= m && m <= kMaxM, "fp8_scaled_mm_small_m: M must be in [1, 16], got ", m);
    RuntimeCheck(k % 16 == 0, "fp8_scaled_mm_small_m: K must be a multiple of 16, got ", k);
    RuntimeCheck(n % 16 == 0, "fp8_scaled_mm_small_m: N must be a multiple of 16, got ", n);

    launch_fp8_scaled_mm_small_m<kWarps, kTiles, kStages, kUsePDL>(
        static_cast<bf16_t*>(out.data_ptr()),
        static_cast<const uint8_t*>(qinput.data_ptr()),
        static_cast<const uint8_t*>(weight.data_ptr()),
        static_cast<const float*>(x_scale.data_ptr()),
        static_cast<const float*>(w_scale.data_ptr()),
        static_cast<uint32_t>(m),
        static_cast<uint32_t>(k),
        static_cast<uint32_t>(n),
        device.unwrap());
  }
};

}  // namespace
