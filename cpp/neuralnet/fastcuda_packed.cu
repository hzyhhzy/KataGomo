// Packed B24/B36 transformer trunk. GEMM and rotary attention primitives
// adapted from KataGomo_fork (Go2026-fastcuda, 1b856e831) with changes to
// the layouts, MMA epilogues and attention reduction.
//
// Each layer reads and writes FP16 residuals. INT8 QKV projections store
// [3,heads,rows,32] to give each attention block a contiguous head.
// B36 uses QK normalization and clips both SwiGLU factors at four. That
// gives the 30 series an exact static bound of 16 for the product. On the
// 40 and 50 series B36 uses E4M3 OUT, Up/Gate and Down.
// B24 has no such bound. On SM86 use an INT8 scale per row and group of
// 128 FFN channels. On SM89/SM120 only Down uses E4M3. The residual and
// softmax stay in the same formats on all three architectures.
// No external calibration file or additional inference workspace is used.
#include "fastcuda_packed.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace fc {

namespace {

void checkCuda(cudaError_t err, const char* file, int line) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("FastCUDA CUDA error at ") + file + ":" + std::to_string(line) + ": " +
                             cudaGetErrorString(err));
  }
}

#define FC_CHECK_CUDA(x) checkCuda((x), __FILE__, __LINE__)

__device__ __forceinline__ uint8_t float_to_fp8_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ uint16_t float2_to_fp8x2(float a, float b) {
  return (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ uint32_t packE4M3x4(half2 a, half2 b) {
  uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
  return __byte_perm(lo, hi, 0x5410);
}

__device__ __forceinline__ int8_t float_to_int8_sym(float x) {
  int v = __float2int_rn(fminf(fmaxf(x, -127.0f), 127.0f));
  return static_cast<int8_t>(v);
}

__device__ __forceinline__ uint32_t packNormalizedS8x4(float a, float b, float c, float d) {
  // These activations have already been normalized to [-127,127].
  // At 1.5 * 2^23 the spacing is exactly one on both sides. The low
  // byte holds the rounded signed integer, allowing scale+bias to fuse.
  constexpr float bias = 12582912.0f;
  uint32_t r0 = __float_as_uint(a + bias);
  uint32_t r1 = __float_as_uint(b + bias);
  uint32_t r2 = __float_as_uint(c + bias);
  uint32_t r3 = __float_as_uint(d + bias);
  uint32_t lo, hi, res;
  asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(lo) : "r"(r0), "r"(r1));
  asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(hi) : "r"(r2), "r"(r3));
  asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(res) : "r"(lo), "r"(hi));
  return res;
}

__device__ __forceinline__ void mma_f16_16816(uint32_t d[2], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_s8_16832(int32_t d[4], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
  uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                  const void* ptr) {
  uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}

[[maybe_unused]] __device__ __forceinline__ float fast_exp2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
__device__ __forceinline__ uint32_t fast_exp2_f16x2(uint32_t x) {
  uint32_t y;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}
#endif

__device__ __forceinline__ uint32_t packS8HalfPairs(half2 a, half2 b, half2 inv) {
  half2 bias = __float2half2_rn(1536.0f);
  half2 x = __hfma2(a, inv, bias);
  half2 y = __hfma2(b, inv, bias);
  return __byte_perm(*reinterpret_cast<uint32_t*>(&x), *reinterpret_cast<uint32_t*>(&y), 0x6420);
}

__device__ __forceinline__ float fast_rcp(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  __half2 h = __float22half2_rn(make_float2(a, b));
  return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t apply_rope_fp16x2(uint32_t v_u, uint32_t cs_u) {
  uint32_t aa, bb_sw, sc;
  asm("prmt.b32 %0, %1, %1, 0x1010;" : "=r"(aa) : "r"(v_u));
  asm("prmt.b32 %0, %1, %1, 0x3232;" : "=r"(bb_sw) : "r"(v_u));
  asm("prmt.b32 %0, %1, %1, 0x1032;" : "=r"(sc) : "r"(cs_u));
  bb_sw ^= 0x00008000u;
  __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&aa), *reinterpret_cast<const __half2*>(&cs_u));
  r = __hfma2(*reinterpret_cast<const __half2*>(&bb_sw), *reinterpret_cast<const __half2*>(&sc), r);
  return *reinterpret_cast<uint32_t*>(&r);
}

// A row spans four 16-byte chunks. ldmatrix reads the same chunk
// from eight consecutive rows. Row parity selects the half of the
// shared-memory banks, and the next two bits permute chunks within
// that half. Use the same permutation on the staging and read sides.
__device__ __forceinline__ int bankXor64(int row) {
  return (row >> 1) & 3;
}

__device__ __forceinline__ int swz_off32(int row, int col_half) {
  int chunk = col_half >> 3;
  int swz_chunk = chunk ^ bankXor64(row);
  return (row << 5) | (swz_chunk << 3) | (col_half & 7);
}

// GPU-side packing for per-channel INT8 and scaled E4M3 weights
// ============================================================================

// One 32-channel head is a 4x4 matrix of half2 pairs. A lane owning
// (2*l, 2*l+8, 2*l+16, 2*l+24) can write it in one vector store. This
// permutation is its own inverse and never separates a rotary pair.
__host__ __device__ constexpr int laneOrder32(int c) {
  return (c & ~30) | ((c & 6) << 2) | ((c & 24) >> 2);
}

enum class WeightLayout { Projection, Qkv, DualFfn, Fp8Out, Fp8Down, Fp8Ug, Fp8BalancedDown };

__global__ void packWeight8BitKernel(const float* __restrict__ W, int8_t* __restrict__ W_q, float* __restrict__ W_s,
                                     int N, int K, WeightLayout layout) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= N) return;

  __shared__ float smem_max[8];
  // Reorder the FP32 source rows once, keeping each per-channel scale
  // next to its matching INT8 row. No extra device buffers are needed.
  int srcRow = laneOrder32(row);
  if (layout == WeightLayout::Qkv) {
    // Q is read as an MMA A fragment, and V cancels the PV output lane
    // permutation. Only K needs the regular projection packing.
    if (row < K || row >= 2 * K) srcRow = row;
  } else if (layout == WeightLayout::DualFfn || layout == WeightLayout::Fp8Ug) {
    // Interleave 64 up rows with their corresponding 64 gate rows.
    srcRow = (row / 128) * 64 + ((row / 64) % 2) * (N / 2) + laneOrder32(row % 64);
  }
  const float* rowPtr = W + (size_t)srcRow * K;
  float mx = 0.0f;
  for (int k = tid; k < K; k += blockDim.x) {
    mx = fmaxf(mx, fabsf(rowPtr[k]));
  }
  mx = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(mx)));
  if ((tid & 31) == 0) smem_max[tid >> 5] = mx;
  __syncthreads();

  float rowMax = smem_max[0];
  for (int w = 1; w < (blockDim.x >> 5); w++) rowMax = fmaxf(rowMax, smem_max[w]);
  if (layout >= WeightLayout::Fp8Out) {
    // Bound the sum of absolute products for half accumulation. With a
    // nominal L1 norm <= 128, even |A| = 448 leaves headroom for rounding.
    float sum = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) sum += fabsf(rowPtr[k]);
#pragma unroll
    for (int n = 16; n > 0; n >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, n);
    __syncthreads();
    if ((tid & 31) == 0) smem_max[tid >> 5] = sum;
    __syncthreads();
    sum = 0.0f;
    for (int w = 0; w < (blockDim.x >> 5); w++) sum += smem_max[w];
    float limit = 128.0f / fmaxf(sum, 1e-12f);
    float inv = fminf(1024.0f, __int_as_float(__float_as_int(limit) & 0x7f800000));
    // Undo the gain used during activation conversion. Unclipped B24
    // products are balanced by rescaling paired weight columns instead.
    const float undo = layout == WeightLayout::Fp8Out            ? 0.125f
                       : layout == WeightLayout::Fp8BalancedDown ? 1.f
                                                                 : 0.0625f;
    if (tid == 0) W_s[row] = undo / inv;
    auto* dst = reinterpret_cast<uint8_t*>(W_q) + (size_t)row * K;
    for (int k = tid; k < K; k += blockDim.x) dst[k] = float_to_fp8_e4m3(rowPtr[k] * inv);
    return;
  }

  float scale = fmaxf(rowMax, 1e-12f) * (1.0f / 127.0f);
  float inv_s = 1.0f / scale;
  if (tid == 0) W_s[row] = scale;

  int8_t* dstPtr = W_q + (size_t)row * K;
  for (int k = tid; k < K; k += blockDim.x) {
    dstPtr[k] = float_to_int8_sym(rowPtr[k] * inv_s);
  }
}
template <int C_DIM>
__device__ __forceinline__ void rmsnormInt8Row(const half* src, const half* gamma, int8_t* Y, float* rowScale, int row,
                                               int M, float eps) {
  constexpr int VECS = C_DIM / 128;
  const int lane = threadIdx.x & 31;
  int8_t* dst = Y + (size_t)row * C_DIM;
  if (row >= M) {
#pragma unroll
    for (int v = 0; v < VECS; v++) *reinterpret_cast<uint32_t*>(dst + (v * 32 + lane) * 4) = 0u;
    if (lane == 0) rowScale[row] = 0.0f;
    return;
  }

  float vals[VECS][4];
  float ss = 0.0f;
  float mx = 0.0f;
#pragma unroll
  for (int v = 0; v < VECS; v++) {
    uint2 raw = *reinterpret_cast<const uint2*>(src + (v * 32 + lane) * 4);
    uint2 graw = __ldg(reinterpret_cast<const uint2*>(gamma + (v * 32 + lane) * 4));
    float2 a = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    float2 b = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    float2 ga = __half22float2(*reinterpret_cast<const half2*>(&graw.x));
    float2 gb = __half22float2(*reinterpret_cast<const half2*>(&graw.y));
    ss = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, fmaf(b.y, b.y, ss))));
    float y0 = a.x * ga.x, y1 = a.y * ga.y, y2 = b.x * gb.x, y3 = b.y * gb.y;
    vals[v][0] = y0;
    vals[v][1] = y1;
    vals[v][2] = y2;
    vals[v][3] = y3;
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
  }
  ss += __shfl_xor_sync(0xffffffff, ss, 16);
  ss += __shfl_xor_sync(0xffffffff, ss, 8);
  ss += __shfl_xor_sync(0xffffffff, ss, 4);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  mx = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(mx)));

  float rstd = rsqrtf(ss * (1.0f / (float)C_DIM) + eps);
  float mxC = fmaxf(mx * rstd, 1e-12f);
  float sc = mxC * (1.0f / 127.0f);
  float inv_s = (127.0f * fast_rcp(mxC)) * rstd;
  if (lane == 0) rowScale[row] = sc;

#pragma unroll
  for (int v = 0; v < VECS; v++) {
    *reinterpret_cast<uint32_t*>(dst + (v * 32 + lane) * 4) =
        packNormalizedS8x4(vals[v][0] * inv_s, vals[v][1] * inv_s, vals[v][2] * inv_s, vals[v][3] * inv_s);
  }
}

template <int C_DIM>
__global__ void __launch_bounds__(256, 4)
    rmsnormInt8WarpKernel(const half* __restrict__ X, const half* __restrict__ gamma, int8_t* __restrict__ Y,
                          float* __restrict__ rowScale, int M, int Mp_alloc, float eps) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (row >= Mp_alloc) return;
  rmsnormInt8Row<C_DIM>(X + (size_t)row * C_DIM, gamma, Y, rowScale, row, M, eps);
}
// Each lane keeps its share of the softmax denominator across all K tiles.
// All four lanes use identical row maxima, so one reduction at the end suffices.
__device__ __forceinline__ float attentionRowSum(float x) {
  x += __shfl_xor_sync(0xffffffff, x, 1);
  x += __shfl_xor_sync(0xffffffff, x, 2);
  return x;
}

__device__ __forceinline__ half2 attentionRowMax(half2 row0, half2 row1) {
  half2 m = __hmax2(__lows2half2(row0, row1), __highs2half2(row0, row1));
  m = __hmax2(m, __shfl_xor_sync(0xffffffff, m, 1));
  m = __hmax2(m, __shfl_xor_sync(0xffffffff, m, 2));
  return m;
}

// A register holds the two row maxima owned by a lane. Rescale the two
// partial outputs and their denominators by exactly the same factor. For
// unpeeled loops the first iteration rescales zero, avoiding a first-tile
// branch. Keep the denominator accumulators in float across tiles.
template <bool FIRST>
__device__ __forceinline__ void updateAttentionMax(half2 tileMax, half2& rowMax, float& sum0, float& sum1,
                                                   uint32_t acc[4][2]) {
  const half2 next = __hmax2(rowMax, tileMax);
  if constexpr (!FIRST) {
    // Retain the precision of the running denominator across key tiles.
    const float alpha0 = fast_exp2(__low2float(rowMax) - __low2float(next));
    const float alpha1 = fast_exp2(__high2float(rowMax) - __high2float(next));
    const half2 a0 = __float2half2_rn(alpha0), a1 = __float2half2_rn(alpha1);
    sum0 *= alpha0;
    sum1 *= alpha1;
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      half2* v = reinterpret_cast<half2*>(acc[nt]);
      v[0] = __hmul2(v[0], a0);
      v[1] = __hmul2(v[1], a1);
    }
  }
  rowMax = next;
}

// Each group of four lanes holds one 32-channel attention head. Q and K
// have different register layouts, which are reflected by the packed gamma.
__device__ __forceinline__ uint4 normalizeHead(uint4 v, const half* gamma, float eps) {
  const int q = threadIdx.x & 3;
  uint4 g = __ldg(reinterpret_cast<const uint4*>(gamma) + q);
  const half2* x = reinterpret_cast<const half2*>(&v);
  const half2* w = reinterpret_cast<const half2*>(&g);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 a = __half22float2(x[i]);
    ss = fmaf(a.x, a.x, fmaf(a.y, a.y, ss));
  }
  const unsigned lanes = 15u << (threadIdx.x & 28);
  ss += __shfl_xor_sync(lanes, ss, 1, 4);
  ss += __shfl_xor_sync(lanes, ss, 2, 4);
  float inv = rsqrtf(fmaf(ss, 1.0f / 32, eps));
  uint4 result;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float2 a = __half22float2(x[i]);
    float2 b = __half22float2(w[i]);
    reinterpret_cast<half2*>(&result)[i] = __floats2half2_rn(a.x * b.x * inv, a.y * b.y * inv);
  }
  return result;
}

template <int C_DIM, int SIDE, bool HAS_MASK, int Q_SPLITS, int NWARPS, int MIN_BLKS, bool Q_OVL, bool FP8>
__global__ void __launch_bounds__(NWARPS * 32, MIN_BLKS)
    attentionKernel(const half* __restrict__ QKV, const half* __restrict__ qGamma, const half* __restrict__ kGamma,
                    float qEps, float kEps, const half2* __restrict__ ropeCosSin,
                    const uint32_t* __restrict__ maskBits,  // [B * MASK_WORDS] when HAS_MASK
                    int8_t* __restrict__ O_out) {
  constexpr int QKV_STRIDE = 32;
  constexpr int S = SIDE * SIDE;
  constexpr int S_PAD = ((S + 63) / 64) * 64;
  // Fix the width for a given network shape. Varying it during tuning
  // also changes the reduction order and can change inference results.
  constexpr int BKV = C_DIM == 384 ? 64 : SIDE == 15 ? 128 : 96;
  static_assert(S_PAD % BKV == 0);
  constexpr int NUM_TILES = S_PAD / BKV;
  [[maybe_unused]] constexpr int WORDS_PER_TILE = BKV / 32;
  [[maybe_unused]] constexpr int MASK_WORDS = S_PAD / 32;
  constexpr int D = 32;
  constexpr int NT = BKV / 8;
  constexpr int NTHREADS = NWARPS * 32;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int q4 = lane & 3;

  const int qSplit = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;

  half* kSmem;
  half* vSmem;
  [[maybe_unused]] uint32_t* s_mBits;
  if constexpr (!HAS_MASK) {
    __shared__ __align__(16) half st_kv[2 * S_PAD * D];
    kSmem = st_kv;
    vSmem = st_kv + S_PAD * D;
    s_mBits = nullptr;
  } else {
    extern __shared__ __align__(16) half dyn_smem[];
    kSmem = dyn_smem;
    vSmem = dyn_smem + S_PAD * D;
    s_mBits = reinterpret_cast<uint32_t*>(dyn_smem + 2 * S_PAD * D);
    if (tid < MASK_WORDS) s_mBits[tid] = maskBits[(size_t)b * MASK_WORDS + tid];
  }

  const size_t rows = (size_t)gridDim.z * S;
  const half* Qbase = QKV + (h * rows + b * S) * D;
  const half* Kbase = Qbase + C_DIM * rows;
  const half* Vbase = Qbase + C_DIM * rows * 2;
  const half2* ropeHead = ropeCosSin + (size_t)h * S * 16;

  // Load V asynchronously. K is rotated in registers before the
  // first barrier so that only the rotated keys touch shared memory.
#pragma unroll
  for (int i = tid; i < S * 4; i += NTHREADS) {
    int row = i >> 2;
    int chunk = i & 3;
    int swz = (row << 5) | ((chunk ^ bankXor64(row)) << 3);
    cp_async16(&vSmem[swz], Vbase + (size_t)row * QKV_STRIDE + (chunk << 3));
  }
  asm volatile("cp.async.commit_group;\n");
  for (int i = tid; i < (S_PAD - S) * 4; i += NTHREADS) {
    int row = S + (i >> 2);
    int chunk = i & 3;
    int swz = (row << 5) | ((chunk ^ bankXor64(row)) << 3);
    *reinterpret_cast<uint4*>(&kSmem[swz]) = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&vSmem[swz]) = make_uint4(0, 0, 0, 0);
  }

  auto is_valid_pos = [&](int pos) -> bool {
    if constexpr (HAS_MASK) {
      return (pos < S) && (((s_mBits[pos >> 5] >> (pos & 31)) & 1u) != 0u);
    } else {
      return pos < S;
    }
  };

  const float scaleLog2 = 0.17677669529663687f * 1.4426950408889634f;  // log2(e) / sqrt(32)
  constexpr int TOTAL_QTILES = (S + 15) / 16;
  constexpr int QTILES_PER_SPLIT = (TOTAL_QTILES + Q_SPLITS - 1) / Q_SPLITS;
  constexpr int QTILES_PER_WARP = (QTILES_PER_SPLIT + NWARPS - 1) / NWARPS;
  constexpr bool DO_Q_OVL = (Q_OVL == 1) && (QTILES_PER_WARP == 1) && (!HAS_MASK);

  // Apply rotary embedding to K before staging it.
  {
    constexpr int ROW_STEP = NTHREADS >> 2;
    const int row_grp = tid >> 2;
    for (int base = 0; base < S; base += ROW_STEP) {
      int row = base + row_grp;
      if (row < S) {
        int swz = (row << 5) | ((q4 ^ bankXor64(row)) << 3);
        uint4 kv = __ldg(reinterpret_cast<const uint4*>(Kbase + row * D + q4 * 8));
        if constexpr (C_DIM == 384) kv = normalizeHead(kv, kGamma, kEps);
        uint4 cs_u = __ldg(reinterpret_cast<const uint4*>(ropeHead + row * 16 + q4 * 4));
        *reinterpret_cast<uint4*>(&kSmem[swz]) =
            make_uint4(apply_rope_fp16x2(kv.x, cs_u.x), apply_rope_fp16x2(kv.y, cs_u.y),
                       apply_rope_fp16x2(kv.z, cs_u.z), apply_rope_fp16x2(kv.w, cs_u.w));
      }
    }
  }

  auto load_q_tile_fn = [&](int qRowStart, uint32_t qA[2][4]) {
    __half2 scH2 = __float2half2_rn(scaleLog2);
    auto load_q_row = [&](int r, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
      const bool live = (r < S);
      const int r_safe = live ? r : 0;
      uint4 qv = live ? __ldg(reinterpret_cast<const uint4*>(Qbase + (size_t)r_safe * QKV_STRIDE + q4 * 8))
                      : make_uint4(0, 0, 0, 0);
      uint4 csu = live ? __ldg(reinterpret_cast<const uint4*>(ropeHead + (C_DIM / 32) * S * 16 + r_safe * 16 + q4 * 4))
                       : make_uint4(0, 0, 0, 0);
      if (live) {
        if constexpr (C_DIM == 384) qv = normalizeHead(qv, qGamma, qEps);
        __half2 s0 = __hmul2(*reinterpret_cast<__half2*>(&qv.x), scH2);
        __half2 s1 = __hmul2(*reinterpret_cast<__half2*>(&qv.y), scH2);
        __half2 s2 = __hmul2(*reinterpret_cast<__half2*>(&qv.z), scH2);
        __half2 s3 = __hmul2(*reinterpret_cast<__half2*>(&qv.w), scH2);
        o0 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s0), csu.x);
        o1 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s1), csu.y);
        o2 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s2), csu.z);
        o3 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s3), csu.w);
      } else {
        o0 = o1 = o2 = o3 = 0u;
      }
    };
    load_q_row(qRowStart + gr, qA[0][0], qA[0][2], qA[1][0], qA[1][2]);
    load_q_row(qRowStart + gr + 8, qA[0][1], qA[0][3], qA[1][1], qA[1][3]);
  };

  [[maybe_unused]] uint32_t qA_ovl[2][4];
  if constexpr (DO_Q_OVL) {
    int qTileIdx = qSplit * QTILES_PER_SPLIT + warp;
    if (qTileIdx < TOTAL_QTILES) load_q_tile_fn(qTileIdx * 16, qA_ovl);
  }

  asm volatile("cp.async.wait_group 0;\n");
  __syncthreads();

#pragma unroll 1
  for (int qt = 0; qt < QTILES_PER_WARP; qt++) {
    int qTileIdx = qSplit * QTILES_PER_SPLIT + warp + qt * NWARPS;
    if (qTileIdx >= TOTAL_QTILES || qTileIdx >= (qSplit + 1) * QTILES_PER_SPLIT) continue;
    int qRowStart = qTileIdx * 16;

    if constexpr (HAS_MASK) {
      uint32_t qMask16 = (s_mBits[qTileIdx >> 1] >> ((qTileIdx & 1) << 4)) & 0xFFFFu;
      if (qMask16 == 0u) {
        auto zero_row = [&](int r) {
          if (r >= S) return;
          int global_row = b * S + r;
          *reinterpret_cast<uint2*>(O_out + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = make_uint2(0, 0);
        };
        zero_row(qRowStart + gr);
        zero_row(qRowStart + gr + 8);
        continue;
      }
    }

    uint32_t qA[2][4];
    if constexpr (DO_Q_OVL) {
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) qA[i][j] = qA_ovl[i][j];
    } else {
      load_q_tile_fn(qRowStart, qA);
    }

    uint32_t oAccH[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
    half2 rowMax = __float2half2_rn(-65504.0f);
    float rowSum0 = 0.0f, rowSum1 = 0.0f;

    constexpr bool USE_PV_BPREF = (!HAS_MASK) && QTILES_PER_WARP == 1;

    auto run_tile = [&](int tile, auto firstTag, auto lastTag) {
      constexpr int F_MODE = decltype(firstTag)::value;
      constexpr int L_MODE = decltype(lastTag)::value;
      // The final 32 key positions contain one real cell on 15x15
      // and nine on 19x19. Drop the all-padding 16-key MMA in the
      // unmasked tail. A partial mask still uses the full-width path.
      static_assert(S_PAD - S >= 16 && S_PAD - S < 32);
      constexpr int T = NT - (L_MODE == 1 ? 2 : 0);
      [[maybe_unused]] uint32_t anyMask = 0xFFFFFFFFu, allMask = 0xFFFFFFFFu;
      if constexpr (HAS_MASK) {
        anyMask = 0u;
        allMask = 0xFFFFFFFFu;
#pragma unroll
        for (int wi = 0; wi < WORDS_PER_TILE; wi++) {
          uint32_t w = s_mBits[tile * WORDS_PER_TILE + wi];
          anyMask |= w;
          allMask &= w;
        }
        if (anyMask == 0u) return;
      }
      const int kvOff = tile * BKV;
      uint32_t sH[T][2];
#pragma unroll
      for (int nt = 0; nt < T; nt++) {
        sH[nt][0] = 0u;
        sH[nt][1] = 0u;
      }

#pragma unroll
      for (int kt = 0; kt < 2; kt++) {
#pragma unroll
        for (int ntp = 0; ntp < T / 2; ntp++) {
          uint32_t bf[4];
          int kr = kvOff + ntp * 16 + ((lane >> 4) & 1) * 8 + (lane & 7);
          int kc = kt * 16 + ((lane >> 3) & 1) * 8;
          ldmatrix_x4(bf[0], bf[1], bf[2], bf[3], &kSmem[swz_off32(kr, kc)]);
          mma_f16_16816(sH[2 * ntp], qA[kt], bf);
          mma_f16_16816(sH[2 * ntp + 1], qA[kt], bf + 2);
        }
      }

      __half2 hmax0 = __float2half2_rn(-65504.0f);
      __half2 hmax1 = __float2half2_rn(-65504.0f);
      if constexpr (HAS_MASK) {
        if (allMask != 0xFFFFFFFFu) {
#pragma unroll
          for (int nt = 0; nt < T; nt++) {
            uint32_t w = s_mBits[tile * WORDS_PER_TILE + (nt >> 2)];
            uint32_t pair = (w >> (((nt & 3) << 3) + (q4 << 1))) & 3u;
            uint32_t keep = ((pair & 1u) ? 0x0000FFFFu : 0u) | ((pair & 2u) ? 0xFFFF0000u : 0u);
            uint32_t fill = 0xE400E400u & ~keep;  // -1024.0f in FP16: finite diff, exact exp2==0!
            sH[nt][0] = (sH[nt][0] & keep) | fill;
            sH[nt][1] = (sH[nt][1] & keep) | fill;
          }
        }
#pragma unroll
        for (int nt = 0; nt < T; nt++) {
          hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[nt][0]));
          hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[nt][1]));
        }
      } else {
        [[maybe_unused]] auto do_nomask = [&]() {
#pragma unroll
          for (int nt = 0; nt < T; nt++) {
            hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[nt][0]));
            hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[nt][1]));
          }
        };
        [[maybe_unused]] auto do_mask = [&]() {
#pragma unroll
          for (int nt = 0; nt < T; nt++) {
            int c0 = kvOff + nt * 8 + q4 * 2;
            uint32_t keep = ((c0 < S) ? 0x0000FFFFu : 0u) | ((c0 + 1 < S) ? 0xFFFF0000u : 0u);
            uint32_t fill = 0xE400E400u & ~keep;
            sH[nt][0] = (sH[nt][0] & keep) | fill;
            sH[nt][1] = (sH[nt][1] & keep) | fill;
            hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[nt][0]));
            hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[nt][1]));
          }
        };
        if constexpr (L_MODE == 0)
          do_nomask();
        else if constexpr (L_MODE == 1)
          do_mask();
        else {
          if (tile < NUM_TILES - 1)
            do_nomask();
          else
            do_mask();
        }
      }
      updateAttentionMax<F_MODE == 1>(attentionRowMax(hmax0, hmax1), rowMax, rowSum0, rowSum1, oAccH);

      float sum0 = 0.0f, sum1 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
      half2 hSum0 = __float2half2_rn(0.0f), hSum1 = __float2half2_rn(0.0f);
      const half2 nm0H = __low2half2(rowMax), nm1H = __high2half2(rowMax);
#else
      const float newMax0 = __low2float(rowMax), newMax1 = __high2float(rowMax);
#endif
#pragma unroll
      for (int c = 0; c < NT / 4; c++) {
        uint32_t pA[2][4];
#pragma unroll
        for (int sub = 0; sub < 2; sub++) {
          int kt2 = 2 * c + sub;
          if (kt2 >= T / 2) continue;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
          __half2 d0 = __hsub2(*reinterpret_cast<__half2*>(&sH[2 * kt2][0]), nm0H);
          __half2 d1 = __hsub2(*reinterpret_cast<__half2*>(&sH[2 * kt2][1]), nm1H);
          __half2 d2 = __hsub2(*reinterpret_cast<__half2*>(&sH[2 * kt2 + 1][0]), nm0H);
          __half2 d3 = __hsub2(*reinterpret_cast<__half2*>(&sH[2 * kt2 + 1][1]), nm1H);
          pA[sub][0] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d0));
          pA[sub][1] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d1));
          pA[sub][2] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d2));
          pA[sub][3] = fast_exp2_f16x2(*reinterpret_cast<uint32_t*>(&d3));
          hSum0 = __hadd2(hSum0,
                          __hadd2(*reinterpret_cast<__half2*>(&pA[sub][0]), *reinterpret_cast<__half2*>(&pA[sub][2])));
          hSum1 = __hadd2(hSum1,
                          __hadd2(*reinterpret_cast<__half2*>(&pA[sub][1]), *reinterpret_cast<__half2*>(&pA[sub][3])));
#else
          float2 f00 = __half22float2(*reinterpret_cast<__half2*>(&sH[2 * kt2][0]));
          float2 f01 = __half22float2(*reinterpret_cast<__half2*>(&sH[2 * kt2][1]));
          float2 f10 = __half22float2(*reinterpret_cast<__half2*>(&sH[2 * kt2 + 1][0]));
          float2 f11 = __half22float2(*reinterpret_cast<__half2*>(&sH[2 * kt2 + 1][1]));
          float p00 = fast_exp2(f00.x - newMax0), p01 = fast_exp2(f00.y - newMax0);
          float p02 = fast_exp2(f01.x - newMax1), p03 = fast_exp2(f01.y - newMax1);
          float p10 = fast_exp2(f10.x - newMax0), p11 = fast_exp2(f10.y - newMax0);
          float p12 = fast_exp2(f11.x - newMax1), p13 = fast_exp2(f11.y - newMax1);
          sum0 += (p00 + p01) + (p10 + p11);
          sum1 += (p02 + p03) + (p12 + p13);
          pA[sub][0] = pack_h2(p00, p01);
          pA[sub][1] = pack_h2(p02, p03);
          pA[sub][2] = pack_h2(p10, p11);
          pA[sub][3] = pack_h2(p12, p13);
#endif
        }
        if constexpr (USE_PV_BPREF) {
          uint32_t vb0[4], vb1[4];
          int vr0 = kvOff + (2 * c) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
          int vc0 = ((lane >> 4) & 1) * 8;
          ldmatrix_x4_trans(vb0[0], vb0[1], vb0[2], vb0[3], &vSmem[swz_off32(vr0, vc0)]);
          ldmatrix_x4_trans(vb1[0], vb1[1], vb1[2], vb1[3], &vSmem[swz_off32(vr0, 16 + vc0)]);
          mma_f16_16816(oAccH[0], pA[0], vb0);
          mma_f16_16816(oAccH[1], pA[0], vb0 + 2);
          if (2 * c + 1 >= T / 2) {
            mma_f16_16816(oAccH[2], pA[0], vb1);
            mma_f16_16816(oAccH[3], pA[0], vb1 + 2);
            continue;
          }
          int vr1 = vr0 + 16;
          ldmatrix_x4_trans(vb0[0], vb0[1], vb0[2], vb0[3], &vSmem[swz_off32(vr1, vc0)]);
          mma_f16_16816(oAccH[2], pA[0], vb1);
          mma_f16_16816(oAccH[3], pA[0], vb1 + 2);
          ldmatrix_x4_trans(vb1[0], vb1[1], vb1[2], vb1[3], &vSmem[swz_off32(vr1, 16 + vc0)]);
          mma_f16_16816(oAccH[0], pA[1], vb0);
          mma_f16_16816(oAccH[1], pA[1], vb0 + 2);
          mma_f16_16816(oAccH[2], pA[1], vb1);
          mma_f16_16816(oAccH[3], pA[1], vb1 + 2);
        } else {
#pragma unroll
          for (int sub = 0; sub < 2; sub++) {
            if (2 * c + sub >= T / 2) continue;
            int vr = kvOff + (2 * c + sub) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
            int vc = ((lane >> 4) & 1) * 8;
            uint32_t vb[4];
            ldmatrix_x4_trans(vb[0], vb[1], vb[2], vb[3], &vSmem[swz_off32(vr, vc)]);
            mma_f16_16816(oAccH[0], pA[sub], vb);
            mma_f16_16816(oAccH[1], pA[sub], vb + 2);
            ldmatrix_x4_trans(vb[0], vb[1], vb[2], vb[3], &vSmem[swz_off32(vr, 16 + vc)]);
            mma_f16_16816(oAccH[2], pA[sub], vb);
            mma_f16_16816(oAccH[3], pA[sub], vb + 2);
          }
        }
      }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 860
      {
        float2 hs0 = __half22float2(hSum0), hs1 = __half22float2(hSum1);
        sum0 = hs0.x + hs0.y;
        sum1 = hs1.x + hs1.y;
      }
#endif
      rowSum0 += sum0;
      rowSum1 += sum1;
    };

    if constexpr (!HAS_MASK) {
      run_tile(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
#pragma unroll 1
      for (int tile = 1; tile < NUM_TILES - 1; tile++)
        run_tile(tile, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
      run_tile(NUM_TILES - 1, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
    } else {
#pragma unroll 1
      for (int tile = 0; tile < NUM_TILES; tile++)
        run_tile(tile, std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
    }

    int r0 = qRowStart + gr;
    int r1 = r0 + 8;

    auto write_row = [&](int r, float partialSum, int halfIdx) {
      const float rSum = attentionRowSum(partialSum);
      bool live = (r < S) && is_valid_pos(r);
      constexpr float gain = FP8 ? 8.0f : 32.0f;
      float inv = (live && rSum > 0.0f) ? gain * fast_rcp(rSum) : 0.0f;
      __half2 invH = __float2half2_rn(inv);
      __half2 h0 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[0][halfIdx]), invH);
      __half2 h1 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[1][halfIdx]), invH);
      __half2 h2 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[2][halfIdx]), invH);
      __half2 h3 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[3][halfIdx]), invH);
      if (r < S) {
        const size_t off = (size_t)(b * S + r) * C_DIM + h * 32 + q4 * 8;
        if constexpr (!FP8) {
          auto sat = [&](half2 x) {
            const half2 maxV = __float2half2_rn(127.f);
            return __hmin2(maxV, __hmax2(__hneg2(maxV), x));
          };
          const half2 one = __float2half2_rn(1.f);
          *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(O_out) + off) =
              make_uint2(packS8HalfPairs(sat(h0), sat(h1), one), packS8HalfPairs(sat(h2), sat(h3), one));
        } else {
          *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(O_out) + off) =
              make_uint2(packE4M3x4(h0, h1), packE4M3x4(h2, h3));
        }
      }
    };
    write_row(r0, rowSum0, 0);
    write_row(r1, rowSum1, 1);
  }
}

// Check the compiled image as well as the hardware. A binary that only
// contains compute_86 PTX may be JIT-compiled on a more recent GPU.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && CUDART_VERSION >= 12080
__device__ __constant__ int compiledWithE4M3 = 1;
#else
__device__ __constant__ int compiledWithE4M3 = 0;
#endif

__device__ __forceinline__ void mma_gemm_16832(int32_t d[4], const uint32_t a[4], const uint32_t b[2]) {
  mma_s8_16832(d, a, b);
}

__device__ __forceinline__ void mma_gemm_16832(half d[4], const uint32_t a[4], const uint32_t b[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && CUDART_VERSION >= 12080
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
      "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(*reinterpret_cast<uint32_t*>(d)), "+r"(*reinterpret_cast<uint32_t*>(d + 2))
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
  asm volatile("trap;");
#endif
}

template <int K_DIM, int N_DIM, bool ADD_RES, int BM, int BN, int WM_W, int WN_W, int MB, int STAGES, bool PREF_AB,
          bool FP8, bool FUSE = false>
__global__ void __launch_bounds__(WM_W* WN_W * 32, MB)
    projectionKernel(const int8_t* A, const float* sA, const int8_t* __restrict__ W, const float* __restrict__ sW,
                     half* __restrict__ D, int M, const half* gamma = nullptr, float eps = 0, int8_t* newQ = nullptr,
                     float* newS = nullptr) {
  // The optional OUT epilogue stages the entire residual row before
  // normalizing it. Shift adjacent rows by one or four 16-byte chunks
  // to stagger the stores. Input and output may alias. Each CTA owns
  // whole rows and waits for its final async loads before reusing memory.
  constexpr int pitch = N_DIM + (WN_W == 8 ? 8 : 32);
  constexpr int NTH = WM_W * WN_W * 32;
  constexpr int WM = BM / WM_W;
  constexpr int WN = BN / WN_W;
  constexpr int MR = WM / 16;
  constexpr int NT = WN / 8;
  struct __align__(16) Storage {
    int8_t a[STAGES][BM * 64];
    int8_t w[STAGES][BN * 64];
  };
  // Only the full-width INT8 B36 tile exceeds the static 48 KiB limit.
  constexpr bool large = FUSE && N_DIM == 384;
  extern __shared__ __align__(16) unsigned char full384[];
  __shared__ __align__(16) unsigned char regular[large ? 16 : sizeof(Storage)];
  Storage& smem = *reinterpret_cast<Storage*>(large ? full384 : regular);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int q4 = lane & 3;
  const int wm = (WN_W == 2) ? (warp >> 1) : ((WN_W == 4) ? (warp >> 2) : (warp / WN_W));
  const int wn = (WN_W == 2) ? (warp & 1) : ((WN_W == 4) ? (warp & 3) : (warp % WN_W));

  int mTile, nTile;
  if constexpr (FP8) {
    // Consecutive CTAs share an activation tile across the output channels.
    constexpr int numN = N_DIM / BN;
    const int linear = blockIdx.y * gridDim.x + blockIdx.x;
    mTile = linear / numN;
    nTile = linear % numN;
  } else {
    constexpr int GROUP_M = 8;
    const int numM = gridDim.x;
    constexpr int numN = N_DIM / BN;
    const int lin = blockIdx.y * numM + blockIdx.x;
    const int grpSz = GROUP_M * numN;
    const int grpId = lin / grpSz;
    const int firstM = grpId * GROUP_M;
    const int gm = min(GROUP_M, numM - firstM);
    const int inGrp = lin - grpId * grpSz;
    mTile = firstM + (inGrp % gm);
    nTile = inGrp / gm;
  }
  const int mBase = mTile * BM;
  const int nBase = nTile * BN;

  constexpr int A_VEC = (BM * 64) / 16;
  constexpr int W_VEC = (BN * 64) / 16;
  static_assert(WM == 32 && (WN == 32 || WN == 64));
  static_assert(FUSE || ((BM == 96 || BM == 128) && BN == 128 && WN == 64));
  static_assert(!FUSE || (sizeof(smem) >= pitch * BM * sizeof(half) && ADD_RES && BN == N_DIM && !FP8));
  static_assert(N_DIM % BN == 0 && K_DIM % 64 == 0 && (STAGES == 2 || STAGES == 3));
  auto load_stage = [&](int stage, int kStage) {
    const int kOff = kStage * 64;
    if constexpr (FUSE) {
#pragma unroll
      for (int idx = tid; idx < A_VEC; idx += NTH) {
        int r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.a[stage][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
#pragma unroll
      for (int idx = tid; idx < W_VEC; idx += NTH) {
        int r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.w[stage][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (A_VEC == 512 && W_VEC == 512 && NTH == 256) {
#pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 256, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.a[stage][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
        cp_async16(&smem.w[stage][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (A_VEC == 384 && W_VEC == 512 && NTH == 192) {
#pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 192, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.a[stage][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
        cp_async16(&smem.w[stage][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
      if (tid < 128) {
        int idx = tid + 384, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.w[stage][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  alignas(4) typename std::conditional<FP8, half, int32_t>::type acc[MR][NT][4];
#pragma unroll
  for (int mr = 0; mr < MR; mr++)
#pragma unroll
    for (int nt = 0; nt < NT; nt++)
#pragma unroll
      for (int k = 0; k < 4; k++) acc[mr][nt][k] = 0;

  auto compute_stage = [&](int cur) {
    if constexpr (PREF_AB && MR == 2 && NT == 8) {
      uint32_t aF[2][2][4];
      uint32_t b[2][4];
#pragma unroll
      for (int mr = 0; mr < 2; mr++) {
        int ar = wm * WM + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
        int ac = (lane >> 4);
        ldmatrix_x4(aF[0][mr][0], aF[0][mr][1], aF[0][mr][2], aF[0][mr][3],
                    &smem.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
      }
      {
        int br = wn * WN + (lane >> 4) * 8 + (lane & 7);
        int bc = ((lane >> 3) & 1);
        ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], &smem.w[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
      }
#pragma unroll
      for (int kk = 0; kk < 2; kk++) {
#pragma unroll
        for (int ntp = 0; ntp < 4; ntp++) {
          int c = (kk * 4 + ntp) & 1, nxt = c ^ 1;
          if (ntp + 1 < 4) {
            int br = wn * WN + (2 * (ntp + 1) + (lane >> 4)) * 8 + (lane & 7);
            int bc = kk * 2 + ((lane >> 3) & 1);
            ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3],
                        &smem.w[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
          } else if (kk == 0) {
#pragma unroll
            for (int mr = 0; mr < 2; mr++) {
              int ar = wm * WM + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
              int ac = 2 + (lane >> 4);
              ldmatrix_x4(aF[1][mr][0], aF[1][mr][1], aF[1][mr][2], aF[1][mr][3],
                          &smem.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
            }
            int br = wn * WN + (lane >> 4) * 8 + (lane & 7);
            int bc = 2 + ((lane >> 3) & 1);
            ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3],
                        &smem.w[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
          }
          mma_gemm_16832(acc[0][2 * ntp], aF[kk][0], &b[c][0]);
          mma_gemm_16832(acc[1][2 * ntp], aF[kk][1], &b[c][0]);
          mma_gemm_16832(acc[0][2 * ntp + 1], aF[kk][0], &b[c][2]);
          mma_gemm_16832(acc[1][2 * ntp + 1], aF[kk][1], &b[c][2]);
        }
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        uint32_t aFrag[MR][4];
#pragma unroll
        for (int mr = 0; mr < MR; mr++) {
          int ar = wm * WM + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
          int ac = kk * 2 + (lane >> 4);
          ldmatrix_x4(aFrag[mr][0], aFrag[mr][1], aFrag[mr][2], aFrag[mr][3],
                      &smem.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
        }
#pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
          int br = wn * WN + (2 * ntp + (lane >> 4)) * 8 + (lane & 7);
          int bc = kk * 2 + ((lane >> 3) & 1);
          uint32_t b0[2], b1[2];
          ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], &smem.w[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
#pragma unroll
          for (int mr = 0; mr < MR; mr++) mma_gemm_16832(acc[mr][2 * ntp], aFrag[mr], b0);
#pragma unroll
          for (int mr = 0; mr < MR; mr++) mma_gemm_16832(acc[mr][2 * ntp + 1], aFrag[mr], b1);
        }
      }
    }
  };

  constexpr int K_STAGES = K_DIM / 64;
  if constexpr (STAGES == 3) {
    load_stage(0, 0);
    load_stage(1, 1);
#pragma unroll
    for (int ks = 0; ks < K_STAGES; ks++) {
      if (ks + 1 < K_STAGES) {
        asm volatile("cp.async.wait_group 1;\n");
      } else {
        asm volatile("cp.async.wait_group 0;\n");
      }
      __syncthreads();
      if (ks + 2 < K_STAGES) load_stage((ks + 2) % 3, ks + 2);
      compute_stage(ks % 3);
    }
  } else if constexpr (FUSE && PREF_AB) {
    load_stage(0, 0);
#pragma unroll
    for (int ks = 0; ks < K_STAGES; ks++) {
      asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 1 < K_STAGES) load_stage((ks & 1) ^ 1, ks + 1);
      compute_stage(ks & 1);
    }
  } else {
    load_stage(0, 0);
#pragma unroll
    for (int ks = 0; ks < K_STAGES; ks++) {
      int cur = ks & 1;
      if (ks + 1 < K_STAGES) {
        load_stage(cur ^ 1, ks + 1);
        asm volatile("cp.async.wait_group 1;\n");
      } else {
        asm volatile("cp.async.wait_group 0;\n");
      }
      __syncthreads();
      compute_stage(cur);
      if (ks + 1 < K_STAGES) __syncthreads();
    }
  }

  if constexpr (FUSE) __syncthreads();
  auto cache = [&](uint4 value, int row, int col) {
    if constexpr (FUSE) {
      half* tile = reinterpret_cast<half*>(&smem);
      *reinterpret_cast<uint4*>(tile + (row - mBase) * pitch + col) = value;
    }
  };
  auto address = [&](int row, int col) {
    if constexpr (!ADD_RES) {
      // Give each attention CTA a contiguous [M, 32] head.
      return D + (size_t)(col & ~31) * M + row * 32 + (col & 31);
    } else {
      return D + (size_t)row * N_DIM + col;
    }
  };

  if constexpr (FP8) {
    half2 sw[NT];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const float2 scale = __ldg(reinterpret_cast<const float2*>(sW + nBase + wn * WN + nt * 8 + q4 * 2));
      sw[nt] = __float22half2_rn(scale);
    }
#pragma unroll
    for (int mr = 0; mr < MR; mr++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int r = mBase + wm * WM + mr * 16 + gr + h * 8;
        if (r < M) {
#pragma unroll
          for (int g = 0; g < NT / 4; g++) {
            uint4* dst = reinterpret_cast<uint4*>(address(r, nBase + wn * WN + g * 32 + q4 * 8));
            uint4 val;
            if constexpr (ADD_RES) val = *dst;
            auto* v = reinterpret_cast<half2*>(&val);
#pragma unroll
            for (int k = 0; k < 4; k++) {
              const half2 a = *reinterpret_cast<const half2*>(&acc[mr][4 * g + k][2 * h]);
              if constexpr (ADD_RES)
                v[k] = __hadd2(__hmul2(a, sw[4 * g + k]), v[k]);
              else
                v[k] = __hmul2(a, sw[4 * g + k]);
            }
            *dst = val;
            cache(val, r, wn * WN + g * 32 + q4 * 8);
          }
        }
      }
    }
  } else {
    float2 sw2[NT];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      sw2[nt] = __ldg(reinterpret_cast<const float2*>(sW + nBase + wn * WN + nt * 8 + q4 * 2));
    }
#pragma unroll
    for (int mr = 0; mr < MR; mr++) {
      const int r0 = mBase + wm * WM + mr * 16 + gr;
      const int r1 = r0 + 8;
      const bool live0 = (r0 < M);
      const bool live1 = (r1 < M);
      [[maybe_unused]] uint4 cur0[NT / 4], cur1[NT / 4];
      if constexpr (ADD_RES) {
#pragma unroll
        for (int g = 0; g < NT / 4; g++) {
          cur0[g] = live0 ? *reinterpret_cast<const uint4*>(address(r0, nBase + wn * WN + g * 32 + q4 * 8))
                          : make_uint4(0, 0, 0, 0);
          cur1[g] = live1 ? *reinterpret_cast<const uint4*>(address(r1, nBase + wn * WN + g * 32 + q4 * 8))
                          : make_uint4(0, 0, 0, 0);
        }
      }
      if (live0) {
        const float sa0 = K_DIM == 1024 ? (16.f / 127.f) : ADD_RES ? 1.0f : sA[r0];
#pragma unroll
        for (int g = 0; g < NT / 4; g++) {
          uint32_t v0 = pack_h2((float)acc[mr][4 * g + 0][0] * sa0 * sw2[4 * g + 0].x,
                                (float)acc[mr][4 * g + 0][1] * sa0 * sw2[4 * g + 0].y);
          uint32_t v1 = pack_h2((float)acc[mr][4 * g + 1][0] * sa0 * sw2[4 * g + 1].x,
                                (float)acc[mr][4 * g + 1][1] * sa0 * sw2[4 * g + 1].y);
          uint32_t v2 = pack_h2((float)acc[mr][4 * g + 2][0] * sa0 * sw2[4 * g + 2].x,
                                (float)acc[mr][4 * g + 2][1] * sa0 * sw2[4 * g + 2].y);
          uint32_t v3 = pack_h2((float)acc[mr][4 * g + 3][0] * sa0 * sw2[4 * g + 3].x,
                                (float)acc[mr][4 * g + 3][1] * sa0 * sw2[4 * g + 3].y);
          uint4 val = make_uint4(v0, v1, v2, v3);
          if constexpr (ADD_RES) {
            half2* vh = reinterpret_cast<half2*>(&val);
            const half2* ch = reinterpret_cast<const half2*>(&cur0[g]);
#pragma unroll
            for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
          }
          *reinterpret_cast<uint4*>(address(r0, nBase + wn * WN + g * 32 + q4 * 8)) = val;
          cache(val, r0, wn * WN + g * 32 + q4 * 8);
        }
      }
      if (live1) {
        const float sa1 = K_DIM == 1024 ? (16.f / 127.f) : ADD_RES ? 1.0f : sA[r1];
#pragma unroll
        for (int g = 0; g < NT / 4; g++) {
          uint32_t v0 = pack_h2((float)acc[mr][4 * g + 0][2] * sa1 * sw2[4 * g + 0].x,
                                (float)acc[mr][4 * g + 0][3] * sa1 * sw2[4 * g + 0].y);
          uint32_t v1 = pack_h2((float)acc[mr][4 * g + 1][2] * sa1 * sw2[4 * g + 1].x,
                                (float)acc[mr][4 * g + 1][3] * sa1 * sw2[4 * g + 1].y);
          uint32_t v2 = pack_h2((float)acc[mr][4 * g + 2][2] * sa1 * sw2[4 * g + 2].x,
                                (float)acc[mr][4 * g + 2][3] * sa1 * sw2[4 * g + 2].y);
          uint32_t v3 = pack_h2((float)acc[mr][4 * g + 3][2] * sa1 * sw2[4 * g + 3].x,
                                (float)acc[mr][4 * g + 3][3] * sa1 * sw2[4 * g + 3].y);
          uint4 val = make_uint4(v0, v1, v2, v3);
          if constexpr (ADD_RES) {
            half2* vh = reinterpret_cast<half2*>(&val);
            const half2* ch = reinterpret_cast<const half2*>(&cur1[g]);
#pragma unroll
            for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
          }
          *reinterpret_cast<uint4*>(address(r1, nBase + wn * WN + g * 32 + q4 * 8)) = val;
          cache(val, r1, wn * WN + g * 32 + q4 * 8);
        }
      }
    }
  }
  if constexpr (FUSE) {
    __syncthreads();
    const half* tile = reinterpret_cast<half*>(&smem);
#pragma unroll 1
    for (int r = warp; r < BM; r += NTH / 32) {
      rmsnormInt8Row<N_DIM>(tile + r * pitch, gamma, newQ, newS, mBase + r, M, eps);
    }
  }
}

template <typename T>
T* allocAndUpload(const std::vector<T>& vec, std::vector<void*>& owned) {
  T* ptr = nullptr;
  size_t bytes = vec.size() * sizeof(T);
  if (bytes == 0) return nullptr;
  FC_CHECK_CUDA(cudaMalloc(&ptr, bytes));
  owned.push_back(ptr);
  FC_CHECK_CUDA(cudaMemcpy(ptr, vec.data(), bytes, cudaMemcpyHostToDevice));
  return ptr;
}

half* allocAndUploadHalf(const std::vector<float>& vec, std::vector<void*>& owned) {
  if (vec.empty()) return nullptr;
  std::vector<half> h(vec.size());
  for (size_t i = 0; i < vec.size(); i++) h[i] = __float2half_rn(vec[i]);
  return allocAndUpload(h, owned);
}

half2* allocAndUploadHalf2(const std::vector<float>& vec, std::vector<void*>& owned) {
  if (vec.empty()) return nullptr;
  std::vector<half2> h(vec.size() / 2);
  for (size_t i = 0; i < h.size(); i++) h[i] = __floats2half2_rn(vec[2 * i], vec[2 * i + 1]);
  return allocAndUpload(h, owned);
}

void packMatrix8BitOnGpu(const std::vector<float>& wHost, int N, int K, int8_t*& d_q, float*& d_s,
                         std::vector<void*>& owned, cudaStream_t stream, float* d_tmp,
                         WeightLayout layout = WeightLayout::Projection) {
  FC_CHECK_CUDA(cudaMemcpyAsync(d_tmp, wHost.data(), (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice, stream));

  FC_CHECK_CUDA(cudaMalloc(&d_q, (size_t)N * K));
  owned.push_back(d_q);
  FC_CHECK_CUDA(cudaMalloc(&d_s, (size_t)N * sizeof(float)));
  owned.push_back(d_s);

  packWeight8BitKernel<<<N, 256, 0, stream>>>(d_tmp, d_q, d_s, N, K, layout);
  FC_CHECK_CUDA(cudaPeekAtLastError());
  FC_CHECK_CUDA(cudaStreamSynchronize(stream));
}

template <int C>
__global__ void __launch_bounds__(256, 4) rmsFp8Kernel(const half* X, int8_t* Y, int M, int Mp, float eps) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= Mp) return;
  auto* out = reinterpret_cast<uint32_t*>(Y + row * C);
  if (row >= M) {
    for (int v = 0; v < C / 128; v++) out[v * 32 + lane] = 0u;
    return;
  }
  float2 x[C / 128][2];
  float ss = 0.f;
#pragma unroll
  for (int v = 0; v < C / 128; v++) {
    uint2 a = reinterpret_cast<const uint2*>(X + row * C)[v * 32 + lane];
    x[v][0] = __half22float2(*reinterpret_cast<half2*>(&a.x));
    x[v][1] = __half22float2(*reinterpret_cast<half2*>(&a.y));
    float2 u = x[v][0], w = x[v][1];
    ss += u.x * u.x + u.y * u.y + w.x * w.x + w.y * w.y;
  }
#pragma unroll
  for (int n = 16; n; n >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, n);
  float scale = 16.f * rsqrtf(ss * (1.f / (float)C) + eps);
#pragma unroll
  for (int v = 0; v < C / 128; v++) {
    float2 a = x[v][0], b = x[v][1];
    uint32_t u0 = float2_to_fp8x2(a.x * scale, a.y * scale);
    uint32_t u1 = float2_to_fp8x2(b.x * scale, b.y * scale);
    out[v * 32 + lane] = __byte_perm(u0, u1, 0x5410);
  }
}
template <int C_DIM, int FFN_DIM, int BM, int WM_W, int STAGES, int MB, bool FP8, bool E4_OUT, bool GROUP_ROWS = false>
__global__ void __launch_bounds__(WM_W * 2 * 32, MB)
    swiGluKernel(const int8_t* __restrict__ A, const float* __restrict__ sA, const int8_t* __restrict__ W_ug,
                 const float* __restrict__ sW_ug, int8_t* __restrict__ P_out, int M) {
  constexpr int NTH = WM_W * 2 * 32;
  constexpr int WM = BM / WM_W;
  constexpr int MR = WM / 16;
  static_assert(WM == 32 && FFN_DIM % 64 == 0 && C_DIM % 64 == 0);
  constexpr int A_VEC = (BM * 64) / 16;
  constexpr int W_VEC = (64 * 64) / 16;

  __shared__ __align__(16) struct {
    int8_t a[STAGES][BM * 64];
    int8_t wu[STAGES][64 * 64];
    int8_t wg[STAGES][64 * 64];
  } smem;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;

  int mTile, nTile;
  const int linear = blockIdx.y * gridDim.x + blockIdx.x;
  constexpr int numN = FFN_DIM / 64;
  // B24 normally sweeps the up/gate tiles for one activation tile.
  // The tuner can instead group eight consecutive row tiles so that
  // adjacent CTAs reuse weights. Either order gives the same product.
  if constexpr (FP8 || (C_DIM == 256 && !GROUP_ROWS)) {
    mTile = linear / numN;
    nTile = linear % numN;
  } else {
    constexpr int groupM = 8;
    const int firstM = (linear / (groupM * numN)) * groupM;
    const int rows = min(groupM, static_cast<int>(gridDim.x) - firstM);
    const int inGroup = linear % (groupM * numN);
    mTile = firstM + inGroup % rows;
    nTile = inGroup / rows;
  }
  const int mBase = mTile * BM, nBase = nTile * 64;
  const int8_t* W_up = W_ug + (size_t)nTile * 128 * C_DIM;
  const int8_t* W_gt = W_up + (size_t)64 * C_DIM;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (A_VEC == 512 && W_VEC == 256 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      int r1 = r0 + 64, sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wu[st][sw0], W_up + (size_t)r0 * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wg[st][sw0], W_gt + (size_t)r0 * C_DIM + kOff + (c0 << 4));
    } else if constexpr (A_VEC == 256 && W_VEC == 256 && NTH == 128) {
#pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 128, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
        cp_async16(&smem.a[st][sw], A + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wu[st][sw], W_up + (size_t)r * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wg[st][sw], W_gt + (size_t)r * C_DIM + kOff + (c << 4));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 192, r = idx >> 2, c = idx & 3;
        cp_async16(&smem.a[st][(r << 6) | ((c ^ bankXor64(r)) << 4)],
                   A + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
      }
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      cp_async16(&smem.wu[st][sw0], W_up + (size_t)r0 * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wg[st][sw0], W_gt + (size_t)r0 * C_DIM + kOff + (c0 << 4));
      if (tid < 64) {
        int idx1 = tid + 192, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ bankXor64(r1)) << 4);
        cp_async16(&smem.wu[st][sw1], W_up + (size_t)r1 * C_DIM + kOff + (c1 << 4));
        cp_async16(&smem.wg[st][sw1], W_gt + (size_t)r1 * C_DIM + kOff + (c1 << 4));
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  using Acc = std::conditional_t<FP8, half, int32_t>;
  alignas(4) Acc accU[MR][4][4], accG[MR][4][4];
#pragma unroll
  for (int mr = 0; mr < MR; mr++)
#pragma unroll
    for (int nt = 0; nt < 4; nt++)
#pragma unroll
      for (int k = 0; k < 4; k++) {
        accU[mr][nt][k] = 0;
        accG[mr][nt][k] = 0;
      }

  auto comp = [&](int cur) {
    uint32_t aF[2][4], bu0[2], bu1[2], bg0[2], bg1[2];
#pragma unroll
    for (int mr = 0; mr < 2; mr++) {
      int ar = wm * WM + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = (lane >> 4);
      ldmatrix_x4(aF[mr][0], aF[mr][1], aF[mr][2], aF[mr][3], &smem.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
    }
    {
      int br = wn * 32 + (lane >> 4) * 8 + (lane & 7), bc = ((lane >> 3) & 1),
          sw = (br << 6) | ((bc ^ bankXor64(br)) << 4);
      ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][sw]);
      ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][sw]);
    }
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      mma_gemm_16832(accU[0][0], aF[0], bu0);
      mma_gemm_16832(accU[0][1], aF[0], bu1);
      mma_gemm_16832(accU[1][0], aF[1], bu0);
      mma_gemm_16832(accU[1][1], aF[1], bu1);
      {
        int br = wn * 32 + (2 + (lane >> 4)) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
        ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
      }
      mma_gemm_16832(accG[0][0], aF[0], bg0);
      mma_gemm_16832(accG[0][1], aF[0], bg1);
      mma_gemm_16832(accG[1][0], aF[1], bg0);
      mma_gemm_16832(accG[1][1], aF[1], bg1);
      {
        int br = wn * 32 + (2 + (lane >> 4)) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
      }
      mma_gemm_16832(accU[0][2], aF[0], bu0);
      mma_gemm_16832(accU[0][3], aF[0], bu1);
      mma_gemm_16832(accU[1][2], aF[1], bu0);
      mma_gemm_16832(accU[1][3], aF[1], bu1);
      if (kk == 0) {
        int br = wn * 32 + (lane >> 4) * 8 + (lane & 7), bc = 2 + ((lane >> 3) & 1);
        ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
      }
      mma_gemm_16832(accG[0][2], aF[0], bg0);
      mma_gemm_16832(accG[0][3], aF[0], bg1);
      if (kk == 0) {
        int ar = wm * WM + ((lane >> 3) & 1) * 8 + (lane & 7), ac = 2 + (lane >> 4);
        ldmatrix_x4(aF[0][0], aF[0][1], aF[0][2], aF[0][3], &smem.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
      }
      mma_gemm_16832(accG[1][2], aF[1], bg0);
      mma_gemm_16832(accG[1][3], aF[1], bg1);
      if (kk == 0) {
        int ar = wm * WM + 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = 2 + (lane >> 4);
        ldmatrix_x4(aF[1][0], aF[1][1], aF[1][2], aF[1][3], &smem.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
        int br = wn * 32 + (lane >> 4) * 8 + (lane & 7), bc = 2 + ((lane >> 3) & 1);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
      }
    }
  };

  constexpr int KS = C_DIM / 64;
  if constexpr (STAGES == 3) {
    ld(0, 0);
    ld(1, 1);
#pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      if (ks + 1 < KS)
        asm volatile("cp.async.wait_group 1;\n");
      else
        asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
      comp(ks % 3);
    }
  } else if constexpr (C_DIM == 256 && !GROUP_ROWS && BM == 128) {
    // The next barrier also protects the just-consumed tile before
    // the next iteration can issue cp.async into that slot.
    ld(0, 0);
#pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 1 < KS) ld((ks & 1) ^ 1, ks + 1);
      comp(ks & 1);
    }
  } else {
    ld(0, 0);
#pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      int cur = ks & 1;
      if (ks + 1 < KS) {
        ld(cur ^ 1, ks + 1);
        asm volatile("cp.async.wait_group 1;\n");
      } else {
        asm volatile("cp.async.wait_group 0;\n");
      }
      __syncthreads();
      comp(cur);
      if (ks + 1 < KS) __syncthreads();
    }
  }

  // The lane permutation lets each warp store the product directly.
  float2 swu[4], swg[4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    int c0 = nTile * 128 + wn * 32 + nt * 8 + q4 * 2;
    swu[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0));
    swg[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0 + 64));
    swu[nt].x *= 0.5f;
    swu[nt].y *= 0.5f;
  }

#pragma unroll
  for (int mr = 0; mr < MR; mr++) {
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int gr_out = mBase + wm * WM + mr * 16 + hr * 8 + gr;
      if (gr_out >= M) continue;
      [[maybe_unused]] const float scale = FP8 ? 1.0f : sA[gr_out];
      half2 y[4];
#pragma unroll
      for (int k = 0; k < 4; k++) {
        half2 u, g;
        if constexpr (FP8) {
          u = __hmul2(*reinterpret_cast<const half2*>(&accU[mr][k][hr * 2]), __float22half2_rn(swu[k]));
          g = __hmul2(*reinterpret_cast<const half2*>(&accG[mr][k][hr * 2]), __float22half2_rn(swg[k]));
        } else {
          u = __floats2half2_rn(accU[mr][k][2 * hr] * scale * swu[k].x, accU[mr][k][2 * hr + 1] * scale * swu[k].y);
          g = __floats2half2_rn(accG[mr][k][2 * hr] * scale * swg[k].x, accG[mr][k][2 * hr + 1] * scale * swg[k].y);
        }
        // The up scale already includes 1/2. SiLU(x) = (x/2)(1+tanh(x/2)).
        half2 t;
        asm("tanh.approx.f16x2 %0, %1;"
            : "=r"(*reinterpret_cast<uint32_t*>(&t))
            : "r"(*reinterpret_cast<uint32_t*>(&u)));
        half2 act = __hfma2(u, t, u);
        if constexpr (C_DIM == 384) {
          // B36 clips the activation and gate separately. SiLU(x) > -4.
          const half2 hi = __float2half2_rn(4.f);
          act = __hmin2(hi, act);
          g = __hmin2(hi, __hmax2(__hneg2(hi), g));
        }
        y[k] = __hmul2(act, g);
      }
      uint2 val;
      if constexpr (E4_OUT) {
        if constexpr (C_DIM == 384) {
#pragma unroll
          for (int k = 0; k < 4; k++) y[k] = __hmul2(y[k], __float2half2_rn(16.f));
        }
        val = make_uint2(packE4M3x4(y[0], y[1]), packE4M3x4(y[2], y[3]));
      } else {
        static_assert(C_DIM == 384, "Static INT8 requires the clipped product bound");
        const half2 inv = __float2half2_rn(127.f / 16.f);
        val = make_uint2(packS8HalfPairs(y[0], y[1], inv), packS8HalfPairs(y[2], y[3], inv));
      }
      *reinterpret_cast<uint2*>(P_out + (size_t)gr_out * FFN_DIM + nBase + wn * 32 + q4 * 8) = val;
    }
  }
}

// Unclipped B24 products on Ampere need dynamic 128-channel scales.
__global__ void __launch_bounds__(256, 2)
    swiGluGroupedKernel(const int8_t* __restrict__ A, const float* __restrict__ sA, const int8_t* __restrict__ W_ug,
                        const float* __restrict__ sW_ug, int8_t* __restrict__ P_i8, float* __restrict__ sP_col,
                        int Mp_alloc) {
  constexpr int C_DIM = 256, FFN_DIM = 768, BM = 64, STAGES = 2;
  // A pair of 64-channel gate tiles shares one row scale.
  struct SmemU {
    int8_t a[STAGES][BM * 64];
    int8_t wu[STAGES][128 * 64];
    int8_t wg[STAGES][128 * 64];
  };
  extern __shared__ __align__(16) unsigned char groupStorage[];
  SmemU& smem = *reinterpret_cast<SmemU*>(groupStorage);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;

  const int lin = blockIdx.y * gridDim.x + blockIdx.x;
  const int mTile = lin / (FFN_DIM / 128), nTile = lin % (FFN_DIM / 128);
  const int mBase = mTile * BM, nBase = nTile * 128;
  const int8_t* W_base = W_ug + (size_t)(2 * nTile) * 128 * C_DIM;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    const int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
    const int r1 = r0 + 64, sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
    cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * C_DIM + kOff + (c0 << 4));
    cp_async16(&smem.wu[st][sw0], W_base + (size_t)(r0)*C_DIM + kOff + (c0 << 4));
    cp_async16(&smem.wg[st][sw0], W_base + (size_t)(r0 + 64) * C_DIM + kOff + (c0 << 4));
    cp_async16(&smem.wu[st][sw1], W_base + (size_t)(r0 + 128) * C_DIM + kOff + (c0 << 4));
    cp_async16(&smem.wg[st][sw1], W_base + (size_t)(r0 + 192) * C_DIM + kOff + (c0 << 4));
    asm volatile("cp.async.commit_group;\n");
  };

  int32_t accU[2][4][4], accG[2][4][4];
#pragma unroll
  for (int mr = 0; mr < 2; mr++)
#pragma unroll
    for (int nt = 0; nt < 4; nt++)
#pragma unroll
      for (int k = 0; k < 4; k++) {
        accU[mr][nt][k] = 0;
        accG[mr][nt][k] = 0;
      }

  auto comp = [&](int cur) {
    uint32_t aF[2][4], bu0[2], bu1[2], bg0[2], bg1[2];
#pragma unroll
    for (int mr = 0; mr < 2; mr++) {
      int ar = wm * 32 + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = (lane >> 4);
      ldmatrix_x4(aF[mr][0], aF[mr][1], aF[mr][2], aF[mr][3], &smem.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
    }
    {
      int br = wn * 32 + (lane >> 4) * 8 + (lane & 7), bc = ((lane >> 3) & 1),
          sw = (br << 6) | ((bc ^ bankXor64(br)) << 4);
      ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][sw]);
      ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][sw]);
    }
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      mma_s8_16832(accU[0][0], aF[0], bu0);
      mma_s8_16832(accU[0][1], aF[0], bu1);
      mma_s8_16832(accU[1][0], aF[1], bu0);
      mma_s8_16832(accU[1][1], aF[1], bu1);
      {
        int br = wn * 32 + (2 + (lane >> 4)) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
        ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
      }
      mma_s8_16832(accG[0][0], aF[0], bg0);
      mma_s8_16832(accG[0][1], aF[0], bg1);
      mma_s8_16832(accG[1][0], aF[1], bg0);
      mma_s8_16832(accG[1][1], aF[1], bg1);
      {
        int br = wn * 32 + (2 + (lane >> 4)) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
      }
      mma_s8_16832(accU[0][2], aF[0], bu0);
      mma_s8_16832(accU[0][3], aF[0], bu1);
      mma_s8_16832(accU[1][2], aF[1], bu0);
      mma_s8_16832(accU[1][3], aF[1], bu1);
      if (kk == 0) {
        int br = wn * 32 + (lane >> 4) * 8 + (lane & 7), bc = 2 + ((lane >> 3) & 1);
        ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
      }
      mma_s8_16832(accG[0][2], aF[0], bg0);
      mma_s8_16832(accG[0][3], aF[0], bg1);
      if (kk == 0) {
        int ar = wm * 32 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = 2 + (lane >> 4);
        ldmatrix_x4(aF[0][0], aF[0][1], aF[0][2], aF[0][3], &smem.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
      }
      mma_s8_16832(accG[1][2], aF[1], bg0);
      mma_s8_16832(accG[1][3], aF[1], bg1);
      if (kk == 0) {
        int ar = wm * 32 + 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = 2 + (lane >> 4);
        ldmatrix_x4(aF[1][0], aF[1][1], aF[1][2], aF[1][3], &smem.a[cur][(ar << 6) | ((ac ^ bankXor64(ar)) << 4)]);
        int br = wn * 32 + (lane >> 4) * 8 + (lane & 7), bc = 2 + ((lane >> 3) & 1);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br << 6) | ((bc ^ bankXor64(br)) << 4)]);
      }
    }
  };

  constexpr int KS = C_DIM / 64;
  ld(0, 0);
#pragma unroll
  for (int ks = 0; ks < KS; ks++) {
    int cur = ks & 1;
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
    if (ks + 1 < KS) ld(cur ^ 1, ks + 1);
    comp(cur);
  }
  // Four warps contribute to the peak of each row. The packed half2
  // carries the peaks for rows separated by eight positions.
  __shared__ half2 amaxBuf[BM * 2];

  const int subT = 2 * nTile + (wn >> 1);
  const int subW = wn & 1;
  float2 swu[4], swg[4];
#pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    int c0_ = subT * 128 + subW * 32 + nt * 8 + q4 * 2;
    swu[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0_));
    swg[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0_ + 64));
    swu[nt].x *= 0.5f;
    swu[nt].y *= 0.5f;
  }
  half2 hp[2][2][4];
  half2 prev = __float2half2_rn(0.f);
#pragma unroll
  for (int mr = 0; mr < 2; mr++) {
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      int gr_out = mBase + wm * 32 + mr * 16 + hr * 8 + gr;
      float sa = sA[gr_out];
      half2 peak = __float2half2_rn(0.0f);
#pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        float h0 = (float)accU[mr][nt][hr * 2] * sa * swu[nt].x;
        float h1 = (float)accU[mr][nt][hr * 2 + 1] * sa * swu[nt].y;
        float g0 = (float)accG[mr][nt][hr * 2] * swg[nt].x;
        float g1 = (float)accG[mr][nt][hr * 2 + 1] * swg[nt].y;
        half2 h = __floats2half2_rn(h0, h1);
        half2 g = __floats2half2_rn(g0 * sa, g1 * sa);
        half2 t;
        asm("tanh.approx.f16x2 %0, %1;"
            : "=r"(*reinterpret_cast<uint32_t*>(&t))
            : "r"(*reinterpret_cast<uint32_t*>(&h)));
        half2 val = __hmul2(__hfma2(h, t, h), g);
        hp[mr][hr][nt] = val;
        peak = __hmax2(peak, __habs2(val));
      }
      if (hr == 0)
        prev = peak;
      else {
        half2 m = __hmax2(__lows2half2(prev, peak), __highs2half2(prev, peak));
        m = __hmax2(m, __shfl_xor_sync(0xffffffff, m, 1));
        m = __hmax2(m, __shfl_xor_sync(0xffffffff, m, 2));
        if (q4 == 0) amaxBuf[(wm * 16 + mr * 8 + gr) * 4 + wn] = m;
      }
    }
  }
  __syncthreads();
  float* sColOut = sP_col + (size_t)nTile * Mp_alloc;
#pragma unroll
  for (int mr = 0; mr < 2; mr++) {
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      int lr = wm * 32 + mr * 16 + hr * 8 + gr;
      int gr_out = mBase + lr;

      const auto* a = amaxBuf + (wm * 16 + mr * 8 + gr) * 4;
      half2 max2 = __hmax2(__hmax2(a[0], a[1]), __hmax2(a[2], a[3]));
      float amax = hr ? __high2float(max2) : __low2float(max2);
      float mxC = fmaxf(amax, 0.001953125f);
      float sc = mxC * (1.0f / 127.0f);
      float inv_s = 127.f * fast_rcp(mxC);
      half2 inv = __float2half2_rn(inv_s);
      const half2* pairs = hp[mr][hr];
      uint32_t u0 = packS8HalfPairs(pairs[0], pairs[1], inv);
      uint32_t u1 = packS8HalfPairs(pairs[2], pairs[3], inv);
      const uint2 out8 = make_uint2(u0, u1);
      *reinterpret_cast<uint2*>(P_i8 + (size_t)gr_out * FFN_DIM + nBase + wn * 32 + q4 * 8) = out8;
      if (wn == 0 && q4 == 0) sColOut[gr_out] = sc;
    }
  }
}

template <int K_DIM, int N_DIM, int BM, int BN, int WM_W, int WN_W, int STAGES, int MB>
__global__ void __launch_bounds__(WM_W* WN_W * 32, MB)
    downGroupedKernel(const int8_t* __restrict__ A, const float* __restrict__ sA_col, const int8_t* __restrict__ W,
                      const float* __restrict__ sW, half* __restrict__ D, int M, int Mp_alloc) {
  constexpr int NTH = WM_W * WN_W * 32;
  constexpr int WM = BM / WM_W, WN = BN / WN_W;
  __shared__ __align__(16) struct {
    int8_t a[STAGES][BM * 64];
    int8_t w[STAGES][BN * 64];
  } smem;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = (WN_W == 2) ? (warp >> 1) : ((WN_W == 4) ? (warp >> 2) : (warp / WN_W));
  const int wn = (WN_W == 2) ? (warp & 1) : ((WN_W == 4) ? (warp & 3) : (warp - wm * WN_W));

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = N_DIM / BN;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mBase = (firstM + (inGrp % gm)) * BM, nBase = (inGrp / gm) * BN;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (BM == 128 && BN == 128 && NTH == 512) {
      int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ bankXor64(r)) << 4);
      cp_async16(&smem.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      cp_async16(&smem.w[st][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
    } else if constexpr (BM == 96 && BN == 128 && NTH == 384) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      if (tid < 128) {
        int r1 = 96 + (tid >> 2), sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
        cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c0 << 4));
      }
    } else if constexpr (BM == 64 && BN == 128 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      int r1 = r0 + 64, sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c0 << 4));
    } else if constexpr (BM == 128 && BN == 64 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      int r1 = r0 + 64, sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c0 << 4));
    } else if constexpr (BM == 96 && BN == 64 && NTH == 192) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ bankXor64(r0)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      int r1 = (tid + 192) >> 2, sw1 = (r1 << 6) | ((c0 ^ bankXor64(r1)) << 4);
      cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c0 << 4));
      if (tid < 64) cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c0 << 4));
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float accF[2][4][4];
#pragma unroll
  for (int mr = 0; mr < 2; mr++)
#pragma unroll
    for (int nt = 0; nt < 4; nt++)
#pragma unroll
      for (int k = 0; k < 4; k++) accF[mr][nt][k] = 0.0f;
  int32_t accI[2][4][4];
  const int r00 = mBase + wm * WM + gr, r01 = r00 + 8, r10 = r00 + 16, r11 = r00 + 24;
  constexpr int KS = K_DIM / 64;

  auto comp_k64 = [&](int cur) {
    uint32_t aF[2][4], b0[4], b1[4];
    {
      int ar0 = wm * WM + ((lane >> 3) & 1) * 8 + (lane & 7), ar1 = ar0 + 16, ac = (lane >> 4);
      ldmatrix_x4(aF[0][0], aF[0][1], aF[0][2], aF[0][3], &smem.a[cur][(ar0 << 6) | ((ac ^ bankXor64(ar0)) << 4)]);
      ldmatrix_x4(aF[1][0], aF[1][1], aF[1][2], aF[1][3], &smem.a[cur][(ar1 << 6) | ((ac ^ bankXor64(ar1)) << 4)]);
      int br0 = wn * WN + (lane >> 4) * 8 + (lane & 7), bc = ((lane >> 3) & 1);
      ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.w[cur][(br0 << 6) | ((bc ^ bankXor64(br0)) << 4)]);
    }
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      {
        int br1 = wn * WN + (2 + (lane >> 4)) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
        ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &smem.w[cur][(br1 << 6) | ((bc ^ bankXor64(br1)) << 4)]);
      }
      mma_s8_16832(accI[0][0], aF[0], &b0[0]);
      mma_s8_16832(accI[0][1], aF[0], &b0[2]);
      mma_s8_16832(accI[1][0], aF[1], &b0[0]);
      mma_s8_16832(accI[1][1], aF[1], &b0[2]);
      if (kk == 0) {
        int br0 = wn * WN + (lane >> 4) * 8 + (lane & 7), bc = 2 + ((lane >> 3) & 1);
        ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.w[cur][(br0 << 6) | ((bc ^ bankXor64(br0)) << 4)]);
      }
      mma_s8_16832(accI[0][2], aF[0], &b1[0]);
      mma_s8_16832(accI[0][3], aF[0], &b1[2]);
      if (kk == 0) {
        int ar0 = wm * WM + ((lane >> 3) & 1) * 8 + (lane & 7), ac = 2 + (lane >> 4);
        ldmatrix_x4(aF[0][0], aF[0][1], aF[0][2], aF[0][3], &smem.a[cur][(ar0 << 6) | ((ac ^ bankXor64(ar0)) << 4)]);
      }
      mma_s8_16832(accI[1][2], aF[1], &b1[0]);
      mma_s8_16832(accI[1][3], aF[1], &b1[2]);
      if (kk == 0) {
        int ar1 = wm * WM + 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = 2 + (lane >> 4);
        ldmatrix_x4(aF[1][0], aF[1][1], aF[1][2], aF[1][3], &smem.a[cur][(ar1 << 6) | ((ac ^ bankXor64(ar1)) << 4)]);
      }
    }
  };

  auto flush128 = [&](int g128) {
    const float* sCol = sA_col + (size_t)g128 * Mp_alloc;
    float sa00 = (r00 < M) ? __ldg(sCol + r00) : 0.0f;
    float sa01 = (r01 < M) ? __ldg(sCol + r01) : 0.0f;
    float sa10 = (r10 < M) ? __ldg(sCol + r10) : 0.0f;
    float sa11 = (r11 < M) ? __ldg(sCol + r11) : 0.0f;
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      accF[0][nt][0] = fmaf((float)accI[0][nt][0], sa00, accF[0][nt][0]);
      accF[0][nt][1] = fmaf((float)accI[0][nt][1], sa00, accF[0][nt][1]);
      accF[0][nt][2] = fmaf((float)accI[0][nt][2], sa01, accF[0][nt][2]);
      accF[0][nt][3] = fmaf((float)accI[0][nt][3], sa01, accF[0][nt][3]);
      accF[1][nt][0] = fmaf((float)accI[1][nt][0], sa10, accF[1][nt][0]);
      accF[1][nt][1] = fmaf((float)accI[1][nt][1], sa10, accF[1][nt][1]);
      accF[1][nt][2] = fmaf((float)accI[1][nt][2], sa11, accF[1][nt][2]);
      accF[1][nt][3] = fmaf((float)accI[1][nt][3], sa11, accF[1][nt][3]);
    }
  };

  static_assert(STAGES == 3 && K_DIM % 128 == 0 && WM == 32 && WN == 32);
  {
    ld(0, 0);
    ld(1, 1);
    // A literal group count avoids extra local spills with CUDA 12.8
    // on SM86. The unclipped 768-wide FFN has six 128-channel groups.
    static_assert(K_DIM == 6 * 128);
#pragma unroll 6
    for (int g = 0; g < KS / 2; g++) {
#pragma unroll
      for (int mr = 0; mr < 2; mr++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
          for (int k = 0; k < 4; k++) accI[mr][nt][k] = 0;
      int ks0 = 2 * g, ks1 = ks0 + 1;
      asm volatile("cp.async.wait_group 1;\n");
      __syncthreads();
      if (ks0 + 2 < KS) ld((ks0 + 2) % 3, ks0 + 2);
      comp_k64(ks0 % 3);

      if (ks1 + 1 < KS)
        asm volatile("cp.async.wait_group 1;\n");
      else
        asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks1 + 2 < KS) ld((ks1 + 2) % 3, ks1 + 2);
      comp_k64(ks1 % 3);
      flush128(g);
    }
  }

  const int colBase = nBase + wn * 32;
  float2 w0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0 + q4 * 2));
  float2 w1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8 + q4 * 2));
  float2 w2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4 * 2));
  float2 w3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4 * 2));
#pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    const int r0 = mBase + wm * WM + mr * 16 + gr, r1 = r0 + 8;
    if (r0 < M) {
      uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r0 * N_DIM + colBase + q4 * 8);
      uint32_t v0 = pack_h2(accF[mr][0][0] * w0.x, accF[mr][0][1] * w0.y);
      uint32_t v1 = pack_h2(accF[mr][1][0] * w1.x, accF[mr][1][1] * w1.y);
      uint32_t v2 = pack_h2(accF[mr][2][0] * w2.x, accF[mr][2][1] * w2.y);
      uint32_t v3 = pack_h2(accF[mr][3][0] * w3.x, accF[mr][3][1] * w3.y);
      uint4 val = make_uint4(v0, v1, v2, v3);
      half2* vh = reinterpret_cast<half2*>(&val);
      const half2* ch = reinterpret_cast<const half2*>(&cur);
#pragma unroll
      for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
      *reinterpret_cast<uint4*>(D + (size_t)r0 * N_DIM + colBase + q4 * 8) = val;
    }
    if (r1 < M) {
      uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r1 * N_DIM + colBase + q4 * 8);
      uint32_t v0 = pack_h2(accF[mr][0][2] * w0.x, accF[mr][0][3] * w0.y);
      uint32_t v1 = pack_h2(accF[mr][1][2] * w1.x, accF[mr][1][3] * w1.y);
      uint32_t v2 = pack_h2(accF[mr][2][2] * w2.x, accF[mr][2][3] * w2.y);
      uint32_t v3 = pack_h2(accF[mr][3][2] * w3.x, accF[mr][3][3] * w3.y);
      uint4 val = make_uint4(v0, v1, v2, v3);
      half2* vh = reinterpret_cast<half2*>(&val);
      const half2* ch = reinterpret_cast<const half2*>(&cur);
#pragma unroll
      for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
      *reinterpret_cast<uint4*>(D + (size_t)r1 * N_DIM + colBase + q4 * 8) = val;
    }
  }
}

struct Weight {
  int8_t* data = nullptr;
  float* scales = nullptr;
};

struct Layer {
  Weight qkv, out, ug, down;
  bool fp8Inner = false;
  half *n1, *n2, *qGamma, *kGamma;
  half2* rope;
  float eps1, eps2, qEps, kEps;
};

// Handles share immutable packed parameters for the same model and GPU.
// Activations, events and graphs remain private to each inference stream.
template <int C, int SIDE>
struct PackedWeights {
  static constexpr int F = C == 384 ? 1024 : 768;
  static constexpr int L = C == 384 ? 36 : 24;
  std::vector<void*> owned;
  Layer layers[L]{};
  int gpu;
  explicit PackedWeights(int device) : gpu(device) {}
  ~PackedWeights() {
    int previous = -1;
    (void)cudaGetDevice(&previous);
    if (previous != gpu) (void)cudaSetDevice(gpu);
    for (void* p : owned) (void)cudaFree(p);
    if (previous >= 0 && previous != gpu) (void)cudaSetDevice(previous);
  }

  void upload(const HostModelData& model, const std::vector<std::vector<float>>& rope, bool fp8, cudaStream_t s) {
    owned.reserve(L * 13);
    struct Staging {
      float* data = nullptr;
      ~Staging() { cudaFree(data); }
    } tmp;
    FC_CHECK_CUDA(cudaMalloc(&tmp.data, 2 * F * C * sizeof(float)));
    auto pack = [&](Weight& dst, const std::vector<float>& w, int n, int k, WeightLayout kind) {
      packMatrix8BitOnGpu(w, n, k, dst.data, dst.scales, owned, s, tmp.data, kind);
    };
    for (int i = 0; i < L; i++) {
      const auto& a = model.layers[i];
      auto& d = layers[i];
      d.fp8Inner = C == 384 && fp8;
      d.n1 = allocAndUploadHalf(a.norm1Gamma, owned);
      d.n2 = d.fp8Inner ? nullptr : allocAndUploadHalf(a.norm2Gamma, owned);
      d.eps1 = a.norm1Eps;
      d.eps2 = a.norm2Eps;
      d.qEps = a.qEps;
      d.kEps = a.kEps;
      if constexpr (C == 384) {
        std::vector<float> qg(32);
        for (int c = 0; c < 32; c++) qg[c] = a.qGamma[laneOrder32(c)];
        d.qGamma = allocAndUploadHalf(qg, owned);
        d.kGamma = allocAndUploadHalf(a.kGamma, owned);
      }
      std::vector<float> cs = rope[i];
      size_t size = cs.size();
      cs.resize(2 * size);
      for (size_t j = 0; j < size; j++) cs[size + j] = cs[laneOrder32(static_cast<int>(j))];
      d.rope = allocAndUploadHalf2(cs, owned);
      // FP8 inputs use a fixed gain after RMSNorm. Fold norm2 gamma into
      // the up and gate matrix columns once so the normalized tensor is
      // bounded by sqrt(C) before the conversion.
      auto folded = [](const std::vector<float>& w, const std::vector<float>& g) {
        auto v = w;
        for (size_t k = 0; k < w.size(); k++) v[k] *= g[k % C];
        return v;
      };
      auto qkv = a.wQkv;
      auto out = a.wOut;
      if (!d.fp8Inner) {
        // RMSNorm outputs have unit RMS before gamma. Estimate each V
        // channel's scale from its weight norm and allow four times that
        // scale for INT8. Moving the inverse scale to the corresponding
        // output column preserves the linear map before quantization.
        constexpr float bound = 4.0f;
        for (int chan = 0; chan < C; chan++) {
          float* v = qkv.data() + (2 * C + chan) * C;
          double sum2 = 0.;
          for (int z = 0; z < C; z++) {
            float scale = v[z] * a.norm1Gamma[z];
            sum2 += scale * scale;
          }
          const float step = std::max(1e-8f, static_cast<float>(std::sqrt(sum2)) * bound / 127.f);
          for (int z = 0; z < C; z++) {
            v[z] /= 32.0f * step;
            out[z * C + chan] *= step;
          }
        }
      }
      pack(d.qkv, qkv, 3 * C, C, WeightLayout::Qkv);
      pack(d.out, out, C, C, d.fp8Inner ? WeightLayout::Fp8Out : WeightLayout::Projection);
      auto ug = a.wUg;
      auto down = a.wDown;
      if (fp8 && C == 256) {
        // A power-of-two change of scale can move freely between the
        // linear gate and Down. Use only gamma and weight norms, without
        // inspecting validation examples. No change to the SiLU input.
        auto norm = [&](const float* row) {
          double sum = 0.;
          for (int j = 0; j < C; j++) {
            double v = static_cast<double>(row[j]) * a.norm2Gamma[j];
            sum += v * v;
          }
          return static_cast<float>(std::sqrt(sum + 1e-20));
        };
        for (int k = 0; k < F; k++) {
          float* gate = ug.data() + (F + k) * C;
          float f = std::exp2(std::floor(std::log2(0.5f / (norm(ug.data() + k * C) * norm(gate)))));
          f = std::min(4096.f, std::max(1.f / 4096, f));
          for (int j = 0; j < C; j++) {
            gate[j] *= f;
            down[j * F + k] /= f;
          }
        }
      }
      if (d.fp8Inner) ug = folded(ug, a.norm2Gamma);
      pack(d.ug, ug, 2 * F, C, d.fp8Inner ? WeightLayout::Fp8Ug : WeightLayout::DualFfn);
      const auto layout = C == 384 ? WeightLayout::Fp8Down : WeightLayout::Fp8BalancedDown;
      pack(d.down, down, C, F, fp8 ? layout : WeightLayout::Projection);
    }
  }
};

template <int C, int SIDE>
std::shared_ptr<const PackedWeights<C, SIDE>> acquireWeights(int gpu, const HostModelData& model,
                                                             const std::vector<std::vector<float>>& rope, bool fp8,
                                                             cudaStream_t stream) {
  // A separate cache per shape. The digest covers both learned RoPE
  // parameters and all weights. Never key a cache on a transient address.
  using Key = std::tuple<int, std::string, bool>;
  static std::mutex mutex;
  static std::map<Key, std::weak_ptr<const PackedWeights<C, SIDE>>> cache;
  const auto& id = model.modelSha256;
  const Key key{gpu, id, fp8};
  std::lock_guard<std::mutex> lock(mutex);
  for (auto it = cache.begin(); it != cache.end();) {
    if (it->second.expired())
      it = cache.erase(it);
    else
      ++it;
  }
  if (!id.empty()) {
    auto it = cache.find(key);
    if (it != cache.end()) {
      if (auto w = it->second.lock()) {
        const char* verbose = std::getenv("KATAGO_FASTCUDA_VERBOSE");
        if (verbose && std::atoi(verbose) != 0)
          std::fprintf(stderr, "[PACKED] Reusing packed weights on GPU %d\n", gpu);
        return w;
      }
    }
  }
  auto w = std::make_shared<PackedWeights<C, SIDE>>(gpu);
  w->upload(model, rope, fp8, stream);
  if (!id.empty()) cache[key] = w;
  return w;
}

template <int C, int SIDE>
struct Trunk final : PackedTrunk {
  static constexpr int F = C == 384 ? 1024 : 768, L = C == 384 ? 36 : 24, H = C / 32;
  static constexpr int NA = SIDE == 19 ? 6 : 5;
  std::shared_ptr<const PackedWeights<C, SIDE>> parameters;
  // Mp is the active padded stride, bounded by the parent allocation.
  // All projection tiles divide this stride, so cp.async can read a full
  // tile even on the last partial batch. Stores are bounded by M.
  int M, Mp, B;
  bool masked, fp8;
  half *x, *scratch;
  int8_t *q, *ff;
  float *sa, *sg;
  uint32_t* mask;
  int attentionVariant() const override { return best.attention; }
  const char* attentionName() const override {
    if constexpr (C == 384) return fp8 ? "15-QK-E4M3" : "15-QK-INT8";
    if constexpr (SIDE == 19) return fp8 ? "19-INT8-E4M3Down" : "19-INT8";
    return fp8 ? "15-INT8-E4M3Down" : "15-INT8";
  }

  void init(int gpu, const HostModelData& model, const std::vector<std::vector<float>>& rope, PackedBuffers buf,
            int batch, int paddedRows, bool hasMask, bool e4m3, cudaStream_t s) {
    M = batch * SIDE * SIDE;
    B = batch;
    Mp = paddedRows;
    masked = hasMask;
    fp8 = e4m3;
    x = static_cast<half*>(buf.hidden);
    scratch = static_cast<half*>(buf.scratch);
    ff = reinterpret_cast<int8_t*>(scratch);
    q = reinterpret_cast<int8_t*>(buf.quant);
    sa = buf.rowScales;
    sg = buf.groupScales;
    mask = buf.maskBits;
    parameters = acquireWeights<C, SIDE>(gpu, model, rope, fp8, s);
  }

  struct Choices {
    int qkv = 0, attention = 0, out = 0, ug = 0, down = 0;
  };
  Choices best;

  template <int K, int N, bool ADD, bool FP8>
  void projection(int variant, const int8_t* a, const Weight& w, half* dst, cudaStream_t s) const {
    auto grid = [&](int m, int n) { return dim3((M + m - 1) / m, N / n); };
#define PACK_PROJ(id, BM, BN, WM, WN, MINB, ST, PREF) \
  case id: \
    projectionKernel<K, N, ADD, BM, BN, WM, WN, MINB, ST, PREF, FP8> \
        <<<grid(BM, BN), 32 * WM * WN, 0, s>>>(a, sa, w.data, w.scales, dst, M); \
    break
    switch (variant) {
      PACK_PROJ(0, 128, 128, 4, 2, 2, 3, true);
      PACK_PROJ(1, 128, 128, 4, 2, 2, 2, true);
      PACK_PROJ(2, 128, 128, 4, 2, 2, 3, false);
      PACK_PROJ(3, 96, 128, 3, 2, 2, 3, true);
      PACK_PROJ(4, 128, 128, 4, 2, 2, 2, false);
    }
#undef PACK_PROJ
  }

  template <bool MASKED, bool FP8>
  void attention(int variant, const Layer& d, cudaStream_t s, bool prepare = false) const {
    constexpr int pad = ((SIDE * SIDE + 63) / 64) * 64;
    constexpr int sh = MASKED ? 2 * pad * 32 * sizeof(half) + (pad / 32) * sizeof(uint32_t) : 0;
#define PACK_ATTN(id, SPLITS, WARPS, MINB, PRE) \
  case id: \
    if (prepare) { \
      if constexpr (sh > 48 * 1024) \
        FC_CHECK_CUDA(cudaFuncSetAttribute(attentionKernel<C, SIDE, MASKED, SPLITS, WARPS, MINB, PRE, FP8>, \
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, sh)); \
    } else { \
      attentionKernel<C, SIDE, MASKED, SPLITS, WARPS, MINB, PRE, FP8> \
          <<<dim3(SPLITS, H, B), WARPS * 32, sh, s>>>(scratch, d.qGamma, d.kGamma, d.qEps, d.kEps, d.rope, mask, q); \
    } \
    break
    if constexpr (SIDE == 15) {
      switch (variant) {
        PACK_ATTN(0, 1, 16, 2, 0);
        PACK_ATTN(1, 1, 15, 2, 0);
        PACK_ATTN(2, 1, 8, 2, 0);
        PACK_ATTN(3, 2, 8, 3, 1);
        PACK_ATTN(4, 2, 8, 3, 0);
      }
    } else {
      switch (variant) {
        PACK_ATTN(0, 1, 12, 2, 0);
        PACK_ATTN(1, 1, 8, 2, 0);
        PACK_ATTN(2, 2, 12, 2, 1);
        PACK_ATTN(3, 2, 12, 2, 0);
        PACK_ATTN(4, 1, 12, 1, 0);
        PACK_ATTN(5, 3, 8, 2, 0);
      }
    }
#undef PACK_ATTN
  }
  void launchAttention(int v, const Layer& d, cudaStream_t s) const {
    if constexpr (C == 384) {
      if (d.fp8Inner) {
        if (masked)
          attention<true, true>(v, d, s);
        else
          attention<false, true>(v, d, s);
        return;
      }
    }
    if (masked)
      attention<true, false>(v, d, s);
    else
      attention<false, false>(v, d, s);
  }

  void launchUg(int v, const Layer& d, cudaStream_t s) const {
    if constexpr (C == 256) {
      if (!fp8) {
        constexpr int sharedBytes = 2 * (64 + 2 * 128) * 64;
        swiGluGroupedKernel<<<dim3((M + 63) / 64, F / 128), 256, sharedBytes, s>>>(q, sa, d.ug.data, d.ug.scales, ff,
                                                                                   sg, Mp);
        return;
      }
    }
    auto grid = [&](int m) { return dim3((M + m - 1) / m, F / 64); };
    // Variant 2 keeps the grouped CTA order for B24.
#define PACK_UG(id, BM, ST, MINB) \
  case id: \
    if constexpr (C == 256) \
      swiGluKernel<C, F, BM, (BM) / 32, ST, MINB, false, true, (id == 2)> \
          <<<grid(BM), 2 * BM, 0, s>>>(q, sa, d.ug.data, d.ug.scales, ff, M); \
    else if (d.fp8Inner) \
      swiGluKernel<C, F, BM, (BM) / 32, ST, MINB, true, true> \
          <<<grid(BM), 2 * BM, 0, s>>>(q, nullptr, d.ug.data, d.ug.scales, ff, M); \
    else \
      swiGluKernel<C, F, BM, (BM) / 32, ST, MINB, false, false> \
          <<<grid(BM), 2 * BM, 0, s>>>(q, sa, d.ug.data, d.ug.scales, ff, M); \
    break
    switch (v) {
      PACK_UG(0, 128, 3, 2);
      PACK_UG(1, 128, 2, (C == 256 ? 2 : 3));
      PACK_UG(2, 128, 2, 2);
      PACK_UG(3, 64, 2, 4);
    }
#undef PACK_UG
  }

  void fusedOut(int v, const Layer& d, cudaStream_t s) const {
#define PACK_FULL(id, BM, WH, MB, PREF) \
  case id: \
    projectionKernel<256, 256, true, BM, 256, BM / 32, WH, MB, 2, PREF, false, true> \
        <<<(M + BM - 1) / BM, WH * BM, 0, s>>>(q, nullptr, d.out.data, d.out.scales, x, M, d.n2, d.eps2, q, sa); \
    break
    switch (v) {
      PACK_FULL(5, 64, 4, 2, true);
      PACK_FULL(6, 64, 4, 2, false);
      PACK_FULL(7, 64, 8, 1, false);
    }
#undef PACK_FULL
  }

  static constexpr int full384Bytes = 3 * (64 + 384) * 64;

  void launchOut(int v, const Layer& d, cudaStream_t s) const {
    if constexpr (C == 256) {
      if (v >= 5) {
        fusedOut(v, d, s);
        return;
      }
    }
    if constexpr (C == 384) {
      if (d.fp8Inner) {
        projection<C, C, true, true>(v, q, d.out, x, s);
        rmsFp8Kernel<C><<<Mp / 8, 256, 0, s>>>(x, q, M, Mp, d.eps2);
        return;
      }
      if (v == 5) {
        projectionKernel<384, 384, true, 64, 384, 2, 6, 1, 3, true, false, true>
            <<<(M + 63) / 64, 384, full384Bytes, s>>>(q, nullptr, d.out.data, d.out.scales, x, M, d.n2, d.eps2, q, sa);
        return;
      }
    }
    projection<C, C, true, false>(v, q, d.out, x, s);
    rmsnormInt8WarpKernel<C><<<Mp / 8, 256, 0, s>>>(x, d.n2, q, sa, M, Mp, d.eps2);
  }

  void launchDown(int v, const Layer& d, cudaStream_t s) const {
    if (fp8)
      projection<F, C, true, true>(v, ff, d.down, x, s);
    else if constexpr (C == 384)
      projection<F, C, true, false>(v, ff, d.down, x, s);
    else {
#define PACK_DN(id, BM, BN, WM, WN, MB) \
  case id: \
    downGroupedKernel<F, C, BM, BN, WM, WN, 3, MB> \
        <<<dim3((M + BM - 1) / BM, C / BN), WM * WN * 32, 0, s>>>(ff, sg, d.down.data, d.down.scales, x, M, Mp); \
    break
      switch (v) {
        PACK_DN(0, 64, 128, 2, 4, 2);
        PACK_DN(1, 128, 64, 4, 2, 2);
        PACK_DN(2, 96, 64, 3, 2, 2);
        PACK_DN(3, 128, 128, 4, 4, 1);
        PACK_DN(4, 96, 128, 3, 4, 1);
      }
#undef PACK_DN
    }
  }

  void enqueue(int batch, cudaStream_t s) const override {
    // Only the launch geometry changes. The weights, buffer addresses and
    // selected variants are shared by all graph sizes on this handle.
    Trunk shape = *this;
    shape.B = batch;
    shape.M = batch * SIDE * SIDE;
    shape.Mp = ((shape.M + 383) / 384) * 384;
    shape.enqueueLayers(s);
  }

  void enqueueLayers(cudaStream_t s) const {
    for (const auto& d : parameters->layers) {
      rmsnormInt8WarpKernel<C><<<Mp / 8, 256, 0, s>>>(x, d.n1, q, sa, M, Mp, d.eps1);
      projection<C, 3 * C, false, false>(best.qkv, q, d.qkv, scratch, s);
      launchAttention(best.attention, d, s);
      launchOut(best.out, d, s);
      launchUg(best.ug, d, s);
      launchDown(best.down, d, s);
    }
    FC_CHECK_CUDA(cudaPeekAtLastError());
  }

  void selectKernels(int gpu, int sm, bool multiStream, const TuneSettings& tuning, cudaStream_t stream) {
    // All choices here use the same layout, quantization recipe and
    // accumulator precision. Share the first completed sweep across handles.
    struct PackedPlans {
      std::mutex mutex;
      std::map<std::tuple<int, int, bool, bool, bool, TuneMode>, Choices> cache;
    };
    TimingCache disk(tuning, gpu, "packed", {SIDE, C, B, masked, fp8, multiStream});
    auto& plans = disk.group<PackedPlans>();
    std::lock_guard<std::mutex> guard(plans.mutex);
    auto& cache = plans.cache;
    if constexpr (SIDE == 19) {
      if (masked) {
        for (int v = 0; v < NA; v++) {
          attention<true, false>(v, parameters->layers[0], stream, true);
        }
      }
    }
    int outChoices = C == 256 ? 8 : 5;
    if constexpr (C == 384) {
      if (!fp8) {
        int available = 0;
        FC_CHECK_CUDA(cudaDeviceGetAttribute(&available, cudaDevAttrMaxSharedMemoryPerBlockOptin, gpu));
        if (available >= full384Bytes + 16) {
          FC_CHECK_CUDA(cudaFuncSetAttribute(
              projectionKernel<384, 384, true, 64, 384, 2, 6, 1, 3, true, false, true>,
              cudaFuncAttributeMaxDynamicSharedMemorySize, full384Bytes));
          outChoices++;
        }
      }
    }
    // Attribute setup above is required even for fixed choices. Do not
    // populate the timed cache with presets or change the quantization.
    if (!tuning.enabled()) {
      // qkv, attention, output, up/gate, down. The recipe and weight
      // layout still come from init(). Only the launch variants vary here.
      // SM86 B36 follows the ten-card 3080 run at B=32, two streams.
      // SM120 uses provisional FP8 tiles until verified on Blackwell.
      static constexpr Choices b36[] = {
        {2, 0, 3, 0, 4}, // SM86
        {2, 0, 2, 1, 4}, // SM89
        {0, 0, 4, 1, 0}, // SM120
      };
      static constexpr Choices b24[] = {
        {0, 0, 6, 0, 0}, // SM86
        {0, 0, 6, 2, 0}, // SM89
        {2, 0, 6, 2, 0}, // SM120
      };
      const int family = sm == 86 ? 0 : sm == 89 ? 1 : 2;
      static constexpr Choices connectSix[] = {
        {0, 2, 6, 0, 0}, // SM86
        {0, 2, 6, 2, 1}, // SM89
        {2, 2, 6, 2, 0}, // SM120
      };
      best = C == 384 ? b36[family] : SIDE == 19 ? connectSix[family] : b24[family];
      return;
    }
    const auto key = std::make_tuple(gpu, B, masked, fp8, multiStream, tuning.mode);
    if (auto it = cache.find(key); it != cache.end()) {
      best = it->second;
      return;
    }

    const int ugChoices = !fp8 && C == 256 ? 1 : 4;
    const auto saved = disk.read("trunk", {5, NA, outChoices, ugChoices, 5});
    if (!saved.empty()) {
      best = {saved[0], saved[1], saved[2], saved[3], saved[4]};
      cache.emplace(key, best);
      return;
    }

    struct Event {
      cudaEvent_t h;
      Event() { FC_CHECK_CUDA(cudaEventCreate(&h)); }
      ~Event() { cudaEventDestroy(h); }
    };
    Event start, stop;
    // The parent supplied nonzero synthetic inputs and will clear the
    // workspace before graph capture. Rotate layers to avoid timing one
    // hot weight tile in isolation. Alternate sweep order for clock drift.
    auto choose = [&](const char* name, int n, auto fn) {
      if (n == 1) {
        fn(0, parameters->layers[0]);  // Prepare the next tuner's input.
        FC_CHECK_CUDA(cudaPeekAtLastError());
        return 0;
      }
      std::vector<float> times(n, 1.e10f);
      for (int v = 0; v < n; v++) fn(v, parameters->layers[0]);
      FC_CHECK_CUDA(cudaPeekAtLastError());
      for (int rep = 0; rep < 4; rep++) {
        for (int step = 0; step < n; step++) {
          int v = rep % 2 ? n - step - 1 : step;
          FC_CHECK_CUDA(cudaEventRecord(start.h, stream));
          for (int i = 0; i < 10; i++) fn(v, parameters->layers[(i + rep * 10) % L]);
          FC_CHECK_CUDA(cudaEventRecord(stop.h, stream));
          FC_CHECK_CUDA(cudaEventSynchronize(stop.h));
          float elapsed = 0.f;
          FC_CHECK_CUDA(cudaEventElapsedTime(&elapsed, start.h, stop.h));
          times[v] = std::min(times[v], elapsed * 100.f);
        }
      }
      const int pick = static_cast<int>(std::min_element(times.begin(), times.end()) - times.begin());
      const char* verbose = std::getenv("KATAGO_FASTCUDA_VERBOSE");
      if (verbose && std::atoi(verbose) != 0) {
        std::fprintf(stderr, "[PACK_TUNE] %s=%d", name, pick);
        for (float t : times) std::fprintf(stderr, " %.2f", t);
        std::fprintf(stderr, "\n");
      }
      return pick;
    };
    best.qkv = choose("qkv", 5,
                      [&](int v, const Layer& d) { projection<C, 3 * C, false, false>(v, q, d.qkv, scratch, stream); });
    best.attention = choose("attn", NA, [&](int v, const Layer& d) { launchAttention(v, d, stream); });
    best.out = choose("out", outChoices, [&](int v, const Layer& d) { launchOut(v, d, stream); });
    best.ug = choose("ug", ugChoices, [&](int v, const Layer& d) { launchUg(v, d, stream); });
    best.down = choose("dn", 5, [&](int v, const Layer& d) { launchDown(v, d, stream); });
    const std::initializer_list<int> choices = {best.qkv, best.attention, best.out, best.ug, best.down};
    disk.save("trunk", choices);
    cache.emplace(key, best);
  }
};

template <int C, int SIDE>
std::shared_ptr<PackedTrunk> create(int gpu, int sm, int batch, int paddedRows, bool masked, bool multiStream,
                                    const HostModelData& model, const std::vector<std::vector<float>>& rope,
                                    PackedBuffers buffers, cudaStream_t s) {
  constexpr int H = C / 32, F = C == 384 ? 1024 : 768, L = C == 384 ? 36 : 24;
  if (model.trunkChannels != C || model.numHeads != H || model.headDim != 32 || model.ffnChannels != F ||
      model.layers.size() != L || rope.size() != L || paddedRows < batch * SIDE * SIDE || paddedRows % 384 != 0)
    return nullptr;
  for (int i = 0; i < L; i++) {
    const auto& a = model.layers[i];
    if constexpr (C == 384) {
      if (!a.useQKNorm || a.qGamma.size() != 32 || a.kGamma.size() != 32 || a.swigluClip != 4.f) return nullptr;
    } else {
      if (a.useQKNorm || a.swigluClip != 0.f) return nullptr;
    }
    if (rope[i].size() != H * SIDE * SIDE * 32 || a.norm1Gamma.size() != C || a.norm2Gamma.size() != C ||
        a.wQkv.size() != 3 * C * C || a.wOut.size() != C * C || a.wUg.size() != 2 * F * C || a.wDown.size() != C * F)
      return nullptr;
  }
  auto trunk = std::make_shared<Trunk<C, SIDE>>();
  const bool fp8 = sm != 86;
  trunk->init(gpu, model, rope, buffers, batch, paddedRows, masked, fp8, s);
  trunk->selectKernels(gpu, sm, multiStream, model.tuning, s);
  return trunk;
}

}  // namespace

std::shared_ptr<PackedTrunk> makePackedTrunk(int gpu, int sm, int boardLen, int batch, int paddedRows, bool masked,
                                             bool multiStream, const HostModelData& model,
                                             const std::vector<std::vector<float>>& rope, PackedBuffers buffers,
                                             cudaStream_t s) {
  if (sm != 86 && sm != 89 && sm != 120) return nullptr;
  int native = 0;
  FC_CHECK_CUDA(cudaMemcpyFromSymbol(&native, compiledWithE4M3, sizeof(native)));
  if (sm != 86 && !native) return nullptr;
  if (boardLen == 15 && model.trunkChannels == 384)
    return create<384, 15>(gpu, sm, batch, paddedRows, masked, multiStream, model, rope, buffers, s);
  if (boardLen == 15 && model.trunkChannels == 256)
    return create<256, 15>(gpu, sm, batch, paddedRows, masked, multiStream, model, rope, buffers, s);
  if (boardLen == 19 && model.trunkChannels == 256)
    return create<256, 19>(gpu, sm, batch, paddedRows, masked, multiStream, model, rope, buffers, s);
  return nullptr;
}

}  // namespace fc
