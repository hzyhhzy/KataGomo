#include "fastcuda_engine.h"
#include "fastcuda_packed.h"
#include "activations.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

namespace fc {

namespace {

void checkCuda(cudaError_t err, const char* file, int line) {
  if (err != cudaSuccess) {
    throw std::runtime_error(
      std::string("FastCUDA CUDA error at ") + file + ":" + std::to_string(line) +
      ": " + cudaGetErrorString(err));
  }
}

void checkLt(cublasStatus_t st, const char* file, int line) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
      std::string("FastCUDA cuBLASLt error at ") + file + ":" + std::to_string(line) +
      ": status=" + std::to_string((int)st));
  }
}

#define FC_CHECK_CUDA(x) checkCuda((x), __FILE__, __LINE__)
#define FC_CHECK_LT(x) checkLt((x), __FILE__, __LINE__)

// Measure the same workload without graph capture when replay is disabled.
template<typename Fn>
float timeDirect(cudaStream_t stream, cudaEvent_t e0, cudaEvent_t e1, int reps, Fn&& run) {
  run();
  FC_CHECK_CUDA(cudaStreamSynchronize(stream));
  FC_CHECK_CUDA(cudaEventRecord(e0, stream));
  for (int r = 0; r < reps; r++) run();
  FC_CHECK_CUDA(cudaEventRecord(e1, stream));
  FC_CHECK_CUDA(cudaEventSynchronize(e1));
  float ms = 0.0f;
  FC_CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
  return ms;
}


// ============================================================================
// Common Device Helpers (SM 8.9 / SM 12.0 FastCUDA)
// ============================================================================

__device__ __forceinline__ size_t swz_scale_off(int row, int kb, int K_sb) {
  int r_tile = row >> 7;
  int r_in   = row & 127;
  int r_grp  = r_in >> 5;
  int r_loc  = r_in & 31;
  int k_tile = kb >> 2;
  int k_in   = kb & 3;
  return ((size_t)r_tile * K_sb + k_tile) * 512 + (r_loc * 4 + r_grp) * 4 + k_in;
}

__device__ __forceinline__ uint8_t amax_to_e8m0(float amax, float& inv_scale) {
  float v = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
  int bits = __float_as_int(v);
  int e8 = min(max((bits + 0x007FFFFF) >> 23, 1), 254);
  inv_scale = __int_as_float((254 - e8) << 23);
  return (uint8_t)e8;
}

__device__ __forceinline__ uint8_t float_to_fp8_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ uint16_t float2_to_fp8x2(float a, float b) {
  return (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float fp8_e4m3_to_float(uint8_t u) {
  __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)u, __NV_E4M3);
  return __half2float(__half(hr));
}

__device__ __forceinline__ uint8_t float2_to_fp4x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  return (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest);
#else
  (void)a; (void)b;
  return 0u;
#endif
}

__device__ __forceinline__ int8_t float_to_int8_sym(float x) {
  int v = __float2int_rn(fminf(fmaxf(x, -127.0f), 127.0f));
  return static_cast<int8_t>(v);
}

__device__ __forceinline__ uint32_t pack_s8x4_ptx(float a, float b, float c, float d) {
  uint32_t r0, r1, r2, r3, lo, hi, res;
  asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(r0) : "f"(a));
  asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(r1) : "f"(b));
  asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(r2) : "f"(c));
  asm("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(r3) : "f"(d));
  asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(lo) : "r"(r0), "r"(r1));
  asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(hi) : "r"(r2), "r"(r3));
  asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(res) : "r"(lo), "r"(hi));
  return res;
}

// Warp-safe 4-SHFL 4x4 register transpose across 4 consecutive lanes (q4 = lane & 3).
// IMPORTANT: Must be called with all 32 warp lanes active (never behind a lane-divergent return).
__device__ __forceinline__ void transpose4x4_q4(uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3, int q4) {
  uint32_t s0 = __shfl_xor_sync(0xffffffff, (q4 & 1) ? v0 : v1, 1);
  if (q4 & 1) v0 = s0; else v1 = s0;
  uint32_t s2 = __shfl_xor_sync(0xffffffff, (q4 & 1) ? v2 : v3, 1);
  if (q4 & 1) v2 = s2; else v3 = s2;
  uint32_t t0 = __shfl_xor_sync(0xffffffff, (q4 & 2) ? v0 : v2, 2);
  if (q4 & 2) v0 = t0; else v2 = t0;
  uint32_t t1 = __shfl_xor_sync(0xffffffff, (q4 & 2) ? v1 : v3, 2);
  if (q4 & 2) v1 = t1; else v3 = t1;
}

// Ballot-masked 4-SHFL 4x4 register transpose: 100% warp-safe inside a 4-lane-uniform predicate
// (such as r0 < M, since all 4 q4 lanes share identical gr & r0!). Keeps `if (r0 < M)` outside
// inner loops so nvcc avoids register spilling!
__device__ __forceinline__ void transpose4x4_q4_active(
  uint32_t& v0, uint32_t& v1, uint32_t& v2, uint32_t& v3, int q4, uint32_t mask
) {
  uint32_t s0 = __shfl_xor_sync(mask, (q4 & 1) ? v0 : v1, 1);
  if (q4 & 1) v0 = s0; else v1 = s0;
  uint32_t s2 = __shfl_xor_sync(mask, (q4 & 1) ? v2 : v3, 1);
  if (q4 & 1) v2 = s2; else v3 = s2;
  uint32_t t0 = __shfl_xor_sync(mask, (q4 & 2) ? v0 : v2, 2);
  if (q4 & 2) v0 = t0; else v2 = t0;
  uint32_t t1 = __shfl_xor_sync(mask, (q4 & 2) ? v1 : v3, 2);
  if (q4 & 2) v1 = t1; else v3 = t1;
}

__device__ __forceinline__ void mma_f16_16816(uint32_t d[2], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
    "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
    : "+r"(d[0]), "+r"(d[1])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_fp8_f16_16832(uint32_t d[2], const uint32_t a[4], const uint32_t b[2]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
    "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
    : "+r"(d[0]), "+r"(d[1])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
  (void)d; (void)a; (void)b;
#endif
}

__device__ __forceinline__ void mma_s8_16832(int32_t d[4], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_nvfp4_16864(
  float d[4], const uint32_t a[4], const uint32_t b[2], uint32_t sa, uint32_t sb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  asm volatile(
    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
      "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
#else
  (void)d; (void)a; (void)b; (void)sa; (void)sb;
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
  uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
    : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
  uint32_t addr = (uint32_t)__cvta_generic_to_shared(ptr);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
    : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
}

__device__ __forceinline__ float fast_exp2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float fast_tanh(float x) {
  float r;
  asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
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

__device__ __forceinline__ int swz_off32(int row, int col_half) {
  int chunk = col_half >> 3;
  int swz_chunk = chunk ^ (row & 3);
  return (row << 5) | (swz_chunk << 3) | (col_half & 7);
}

__device__ __forceinline__ float apply_activation(float x, int act) {
  if (act == ACTIVATION_SILU) {
    return x / (1.0f + __expf(-x));
  } else if (act == ACTIVATION_RELU) {
    return fmaxf(x, 0.0f);
  } else if (act == ACTIVATION_MISH) {
    if (x >= 16.0f) return x;
    if (x <= -16.0f) return 0.0f;
    float u = __expf(x);
    float t = fmaf(u, u, 2.0f * u);
    return x * (t / (t + 2.0f));
  } else if (act == ACTIVATION_MISH_SCALE8) {
    if (x >= 2.5f) return x;
    if (x <= -2.5f) return 0.0f;
    float u = __expf(x * 8.0f);
    float t = fmaf(u, u, 2.0f * u);
    return x * (t / (t + 2.0f));
  }
  return x;
}

// ============================================================================
// Setup Kernels: GPU-side MXFP8 / INT8 / RTN-NVFP4 Weight Packing (Zero Calibration!)
// ============================================================================

__global__ void packWeightMxfp8Kernel(
  const float* __restrict__ W,
  uint8_t* __restrict__ W_q,
  uint8_t* __restrict__ W_s,
  int N, int K
) {
  const int warpIdx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int K_blk = K >> 5;
  const int K_sb = K >> 7;
  const int totalWarps = N * K_blk;
  if (warpIdx >= totalWarps) return;

  const int row = warpIdx / K_blk;
  const int kb = warpIdx - row * K_blk;
  const float v = W[(size_t)row * K + kb * 32 + lane];

  float amax = fabsf(v);
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 16));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));

  float inv_s = 0.0f;
  uint8_t e8 = amax_to_e8m0(amax, inv_s);
  W_q[(size_t)row * K + kb * 32 + lane] = float_to_fp8_e4m3(v * inv_s);
  if (lane == 0) {
    W_s[swz_scale_off(row, kb, K_sb)] = e8;
  }
}

__global__ void packWeightInt8Kernel(
  const float* __restrict__ W,
  int8_t* __restrict__ W_q,
  float* __restrict__ W_s,
  int N, int K
) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= N) return;

  __shared__ float smem_max[8];
  const float* rowPtr = W + (size_t)row * K;
  float mx = 0.0f;
  for (int k = tid; k < K; k += blockDim.x) {
    mx = fmaxf(mx, fabsf(rowPtr[k]));
  }
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
  if ((tid & 31) == 0) smem_max[tid >> 5] = mx;
  __syncthreads();

  float rowMax = smem_max[0];
  for (int w = 1; w < (blockDim.x >> 5); w++) rowMax = fmaxf(rowMax, smem_max[w]);
  float scale = fmaxf(rowMax, 1e-12f) * (1.0f / 127.0f);
  float inv_s = 1.0f / scale;
  if (tid == 0) W_s[row] = scale;

  int8_t* dstPtr = W_q + (size_t)row * K;
  for (int k = tid; k < K; k += blockDim.x) {
    dstPtr[k] = float_to_int8_sym(rowPtr[k] * inv_s);
  }
}

__global__ void packWeightNvfp4RtnKernel(
  const float* __restrict__ W,
  uint8_t* __restrict__ W_q,
  uint8_t* __restrict__ W_s,
  int N, int K, float inv_gW_div6, float inv_gW
) {
  const int grpIdx = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
  const int sub = threadIdx.x & 7;
  const int K_blk = K >> 4;
  const int K_sb = K >> 6;
  if (grpIdx >= N * K_blk) return;

  const int row = grpIdx / K_blk;
  const int kb = grpIdx - row * K_blk;
  const float v0 = W[(size_t)row * K + kb * 16 + sub * 2];
  const float v1 = W[(size_t)row * K + kb * 16 + sub * 2 + 1];

  float amax = fmaxf(fabsf(v0), fabsf(v1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));

  float bs_f = fminf(fmaxf(amax * inv_gW_div6, 1.0f / 512.0f), 448.0f);
  uint8_t bs_u8 = float_to_fp8_e4m3(bs_f);
  float bs_q = fp8_e4m3_to_float(bs_u8);
  float inv_eff = inv_gW / fmaxf(bs_q, 1e-7f);

  W_q[(size_t)row * (K >> 1) + kb * 8 + sub] = float2_to_fp4x2(v0 * inv_eff, v1 * inv_eff);
  if (sub == 0) {
    W_s[swz_scale_off(row, kb, K_sb)] = bs_u8;
  }
}

// ============================================================================
// Mask Extraction Kernel (only launched when HAS_MASK == true, < 2 us!)
// Extracts channel 0 of spatialIn into per-token u8 mask, MASK_WORDS bitmask, and maskSum!
// ============================================================================
template<bool INPUT_NHWC, int BOARD_LEN>
__global__ void __launch_bounds__(256, 4)
extractMaskKernel(
  const float* __restrict__ spatialIn,
  uint8_t* __restrict__ maskU8,      // [Mp]
  uint32_t* __restrict__ maskBits,   // [microB * MASK_WORDS]
  float* __restrict__ maskSum,       // [microB]
  int bOff, int microB
) {
  constexpr int S = BOARD_LEN * BOARD_LEN;
  constexpr int MASK_WORDS = ((S + 63) / 64) * 2; // 8 for 15x15, 12 for 19x19
  const int bLoc = blockIdx.x;
  const int bGlobal = bOff + bLoc;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  int warpCnt = 0;
  #pragma unroll
  for (int base = 0, wBase = 0; base < S; base += 256, wBase += 8) {
    const int xy = base + tid;
    bool valid = false;
    if (xy < S) {
      float mv;
      if constexpr (INPUT_NHWC) {
        mv = spatialIn[((size_t)bGlobal * S + xy) * 22];
      } else {
        mv = spatialIn[((size_t)bGlobal * 22) * S + xy];
      }
      valid = (mv > 0.5f);
      maskU8[(size_t)bLoc * S + xy] = valid ? 1u : 0u;
    }
    uint32_t wbits = __ballot_sync(0xffffffff, valid);
    if (lane == 0 && (wBase + warp) < MASK_WORDS) {
      maskBits[(size_t)bLoc * MASK_WORDS + wBase + warp] = wbits;
      warpCnt += __popc(wbits);
    }
  }

  __shared__ int s_cnt[8];
  if (lane == 0) s_cnt[warp] = warpCnt;
  __syncthreads();
  if (tid == 0) {
    int total = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3] +
                s_cnt[4] + s_cnt[5] + s_cnt[6] + s_cnt[7];
    maskSum[bLoc] = fmaxf((float)total, 1.0f);
  }
}

// ============================================================================
// Stem Kernel (v4.0): Vectorized 128 thr/row (float2 LDG -> half2 STG)
// Packs 3x3 Spatial Patch (198) + Global (39) + Zero (19) -> [Mp, 256] FP16.
// Zeroes padding rows [M, Mp) and masked rows when HAS_MASK == true!
// ============================================================================
template<bool INPUT_NHWC, bool HAS_MASK, int BOARD_LEN>
__global__ void __launch_bounds__(128, 4)
stemPackKernel(
  const float* __restrict__ spatialIn,
  const float* __restrict__ globalIn,
  const uint8_t* __restrict__ maskU8,
  half* __restrict__ stemX,
  int bOff, int microB, int Mp
) {
  constexpr int S = BOARD_LEN * BOARD_LEN;
  const int row = blockIdx.x;
  const int t = threadIdx.x; // 0..127 -> k = 2*t, 2*t+1
  const int k = t * 2;
  const int M = microB * S;
  if (row >= Mp) return;

  float v0 = 0.0f, v1 = 0.0f;
  bool live = (row < M);
  if constexpr (HAS_MASK) {
    if (live && maskU8[row] == 0) live = false;
  }
  if (live) {
    const int bLoc = row / S;
    const int xy = row - bLoc * S;
    const int bGlobal = bOff + bLoc;
    if (t < 99) {
      // 22 is even -> 11 float2 pairs per 3x3 neighbor pixel!
      const int pIdx = t / 11;
      const int ic = (t - pIdx * 11) * 2;
      const int ky = pIdx / 3;
      const int kx = pIdx - ky * 3;
      const int y = xy / BOARD_LEN;
      const int x = xy - y * BOARD_LEN;
      const int ny = y + ky - 1;
      const int nx = x + kx - 1;
      if ((unsigned)ny < (unsigned)BOARD_LEN && (unsigned)nx < (unsigned)BOARD_LEN) {
        const int nxy = ny * BOARD_LEN + nx;
        if constexpr (INPUT_NHWC) {
          const float2 f = *reinterpret_cast<const float2*>(
            spatialIn + ((size_t)bGlobal * S + nxy) * 22 + ic);
          v0 = f.x; v1 = f.y;
        } else {
          v0 = spatialIn[((size_t)bGlobal * 22 + ic) * S + nxy];
          v1 = spatialIn[((size_t)bGlobal * 22 + ic + 1) * S + nxy];
        }
      }
    } else if (k < 237) {
      const int g0 = k - 198;
      v0 = globalIn[(size_t)bGlobal * 39 + g0];
      if (g0 + 1 < 39) v1 = globalIn[(size_t)bGlobal * 39 + g0 + 1];
    }
  }
  *reinterpret_cast<__half2*>(stemX + (size_t)row * 256 + k) = __floats2half2_rn(v0, v1);
}

// ============================================================================
// Stem Kernel (v6.0): SMEM-Board 128-bit Coalesced StemPack (NHWC, !HAS_MASK)
// Loads entire board [BP*BP*22] half + [39] global into SMEM ONCE (9x less LDG,
// 128-bit uint4 coalesced STG, 100% bit-exact with stemPackKernel, up to 1.65x faster!)
// Grid: dim3(microB + 1, SPLITS), blockDim = 256
// ============================================================================
template<int BOARD_LEN, int SPLITS>
__global__ void __launch_bounds__(256, 4)
stemPackSmemKernel(
  const float* __restrict__ spatialIn,
  const float* __restrict__ globalIn,
  half* __restrict__ stemX,
  int bOff, int microB, int Mp
) {
  constexpr int S = BOARD_LEN * BOARD_LEN;
  constexpr int BP = BOARD_LEN + 2;
  const int bLoc = blockIdx.x;
  const int split = blockIdx.y;
  const int tid = threadIdx.x;

  if (bLoc >= microB) {
    if (split == 0) {
      const int M = microB * S;
      const int totalVec = (Mp - M) * 32;
      for (int i = tid; i < totalVec; i += 256) {
        *reinterpret_cast<uint4*>(stemX + (size_t)M * 256 + (size_t)i * 8) = make_uint4(0, 0, 0, 0);
      }
    }
    return;
  }

  const int bGlobal = bOff + bLoc;
  __shared__ __align__(16) half sBoard[BP * BP * 22];
  __shared__ __align__(16) half sGlob[64]; // padded +6 halfs so sGlob[6+(k0-198)] is 16B-aligned

  for (int i = tid; i < BP * 11; i += 256) {
    int c = i / 11, p = i - c * 11;
    *reinterpret_cast<__half2*>(sBoard + (0 * BP + c) * 22 + p * 2) = __float2half2_rn(0.0f);
    *reinterpret_cast<__half2*>(sBoard + ((BP - 1) * BP + c) * 22 + p * 2) = __float2half2_rn(0.0f);
    *reinterpret_cast<__half2*>(sBoard + (c * BP + 0) * 22 + p * 2) = __float2half2_rn(0.0f);
    *reinterpret_cast<__half2*>(sBoard + (c * BP + (BP - 1)) * 22 + p * 2) = __float2half2_rn(0.0f);
  }
  if (tid < 64) {
    int g = tid - 6;
    sGlob[tid] = (g >= 0 && g < 39) ? __float2half_rn(globalIn[(size_t)bGlobal * 39 + g]) : __float2half(0.0f);
  }

  const float* spBase = spatialIn + (size_t)bGlobal * S * 22;
  constexpr int TOTAL_PAIRS = S * 11;
  for (int i = tid; i < TOTAL_PAIRS; i += 256) {
    int xy = i / 11;
    int pair = i - xy * 11;
    int y = xy / BOARD_LEN;
    int x = xy - y * BOARD_LEN;
    float2 f = *reinterpret_cast<const float2*>(spBase + (size_t)i * 2);
    *reinterpret_cast<__half2*>(sBoard + ((y + 1) * BP + (x + 1)) * 22 + pair * 2) = __floats2half2_rn(f.x, f.y);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int k0 = lane * 8;
  int off[8];
  if (lane < 24) {
    #pragma unroll
    for (int j = 0; j < 8; j++) {
      int k = k0 + j;
      int pIdx = k / 22;
      int ic = k - pIdx * 22;
      int ky = pIdx / 3;
      int kx = pIdx - ky * 3;
      off[j] = (ky * BP + kx) * 22 + ic;
    }
  }
  uint4 gVec = make_uint4(0, 0, 0, 0);
  if (lane >= 25) {
    gVec = *reinterpret_cast<const uint4*>(sGlob + (k0 - 192));
  }
  half g0 = sGlob[6], g1 = sGlob[7];

  constexpr int ROWS_PER_SPLIT = (S + SPLITS - 1) / SPLITS;
  const int xyStart = split * ROWS_PER_SPLIT;
  const int xyEnd = min(S, xyStart + ROWS_PER_SPLIT);
  for (int xy = xyStart + warp; xy < xyEnd; xy += 8) {
    const int y = xy / BOARD_LEN;
    const int x = xy - y * BOARD_LEN;
    const half* base = sBoard + (y * BP + x) * 22;
    uint4 outVec;
    if (lane < 24) {
      half out8[8];
      #pragma unroll
      for (int j = 0; j < 8; j++) out8[j] = base[off[j]];
      outVec = *reinterpret_cast<const uint4*>(out8);
    } else if (lane == 24) {
      const half* p8 = base + (2 * BP + 2) * 22;
      half out8[8] = {p8[16], p8[17], p8[18], p8[19], p8[20], p8[21], g0, g1};
      outVec = *reinterpret_cast<const uint4*>(out8);
    } else {
      outVec = gVec;
    }
    *reinterpret_cast<uint4*>(stemX + ((size_t)bLoc * S + xy) * 256 + k0) = outVec;
  }
}

// ============================================================================
// Trunk Kernel 1: Templated Fused RMSNorm (C=256 or C=384) -> MXFP8 / NVFP4 / INT8
// QUANT_MODE: 0 = MXFP8, 1 = NVFP4, 2 = INT8 (dynamic per-token row scale)
// ============================================================================
template<int C_DIM, int QUANT_MODE>
__global__ void __launch_bounds__(C_DIM, 2)
rmsnormQuantKernel(
  const half* __restrict__ X,
  const half* __restrict__ gamma,
  uint8_t* __restrict__ Y_q,
  uint8_t* __restrict__ S_swz,    // used for MXFP8/NVFP4
  float* __restrict__ rowScale,   // used for INT8
  int M, int Mp, float eps, float inv_gA_div6, float inv_gA
) {
  constexpr int THREADS_PER_ROW = C_DIM / 4; // 64 for C=256, 96 for C=384
  constexpr int WARPS_PER_ROW = THREADS_PER_ROW / 32; // 2 or 3
  constexpr int K_SB_MX8 = C_DIM / 128; // 2 or 3
  constexpr int K_SB_NV4 = C_DIM / 64;  // 4 or 6

  const int tid = threadIdx.x;
  const int local_row = tid / THREADS_PER_ROW;
  const int rtid = tid - local_row * THREADS_PER_ROW;
  const int warp_in_row = rtid >> 5;
  const int lane = rtid & 31;
  const int row = blockIdx.x * 4 + local_row;
  if (row >= Mp) return;

  __shared__ float smem_ss[4][WARPS_PER_ROW];
  __shared__ float smem_mx[4][WARPS_PER_ROW];

  if (row >= M) {
    if constexpr (QUANT_MODE == 1) {
      *reinterpret_cast<uint16_t*>(Y_q + (size_t)row * (C_DIM / 2) + rtid * 2) = 0;
      if ((rtid & 3) == 0) S_swz[swz_scale_off(row, rtid >> 2, K_SB_NV4)] = 0;
    } else if constexpr (QUANT_MODE == 0) {
      *reinterpret_cast<uint32_t*>(Y_q + (size_t)row * C_DIM + rtid * 4) = 0;
      if ((rtid & 7) == 0) S_swz[swz_scale_off(row, rtid >> 3, K_SB_MX8)] = 0;
    } else {
      *reinterpret_cast<uint32_t*>(Y_q + (size_t)row * C_DIM + rtid * 4) = 0;
      if (rtid == 0) rowScale[row] = 0.0f;
    }
    return;
  }

  const int c0 = rtid * 4;
  uint2 x_raw = *reinterpret_cast<const uint2*>(X + (size_t)row * C_DIM + c0);
  uint2 g_raw = *reinterpret_cast<const uint2*>(gamma + c0);
  float2 fx01 = __half22float2(*reinterpret_cast<half2*>(&x_raw.x));
  float2 fx23 = __half22float2(*reinterpret_cast<half2*>(&x_raw.y));
  float2 fg01 = __half22float2(*reinterpret_cast<half2*>(&g_raw.x));
  float2 fg23 = __half22float2(*reinterpret_cast<half2*>(&g_raw.y));

  float ss = fx01.x * fx01.x + fx01.y * fx01.y + fx23.x * fx23.x + fx23.y * fx23.y;
  ss += __shfl_xor_sync(0xffffffff, ss, 16);
  ss += __shfl_xor_sync(0xffffffff, ss, 8);
  ss += __shfl_xor_sync(0xffffffff, ss, 4);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  if (lane == 0) smem_ss[local_row][warp_in_row] = ss;
  __syncthreads();

  float total_ss = smem_ss[local_row][0] + smem_ss[local_row][1];
  if constexpr (WARPS_PER_ROW == 3) total_ss += smem_ss[local_row][2];
  float rstd = rsqrtf(total_ss * (1.0f / (float)C_DIM) + eps);

  float y0 = fx01.x * rstd * fg01.x;
  float y1 = fx01.y * rstd * fg01.y;
  float y2 = fx23.x * rstd * fg23.x;
  float y3 = fx23.y * rstd * fg23.y;

  float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));

  if constexpr (QUANT_MODE == 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    float bs_f = fminf(fmaxf(amax * inv_gA_div6, 1.0f / 512.0f), 448.0f);
    uint8_t bs_u8 = float_to_fp8_e4m3(bs_f);
    float bs_q = fp8_e4m3_to_float(bs_u8);
    float inv_eff = inv_gA / fmaxf(bs_q, 1e-7f);
    uint8_t p0 = float2_to_fp4x2(y0 * inv_eff, y1 * inv_eff);
    uint8_t p1 = float2_to_fp4x2(y2 * inv_eff, y3 * inv_eff);
    *reinterpret_cast<uint16_t*>(Y_q + (size_t)row * (C_DIM / 2) + rtid * 2) = uint16_t(p0) | (uint16_t(p1) << 8);
    if ((rtid & 3) == 0) S_swz[swz_scale_off(row, rtid >> 2, K_SB_NV4)] = bs_u8;
  } else if constexpr (QUANT_MODE == 0) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
    float inv_s;
    uint8_t e8 = amax_to_e8m0(amax, inv_s);
    uint16_t q01 = float2_to_fp8x2(y0 * inv_s, y1 * inv_s);
    uint16_t q23 = float2_to_fp8x2(y2 * inv_s, y3 * inv_s);
    *reinterpret_cast<uint32_t*>(Y_q + (size_t)row * C_DIM + c0) = uint32_t(q01) | (uint32_t(q23) << 16);
    if ((rtid & 7) == 0) S_swz[swz_scale_off(row, rtid >> 3, K_SB_MX8)] = e8;
  } else {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 16));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    if (lane == 0) smem_mx[local_row][warp_in_row] = amax;
    __syncthreads();
    float rowMax = fmaxf(smem_mx[local_row][0], smem_mx[local_row][1]);
    if constexpr (WARPS_PER_ROW == 3) rowMax = fmaxf(rowMax, smem_mx[local_row][2]);
    float sc = fmaxf(rowMax, 1e-12f) * (1.0f / 127.0f);
    float inv_s = 1.0f / sc;
    *reinterpret_cast<uint32_t*>(Y_q + (size_t)row * C_DIM + c0) =
      pack_s8x4_ptx(y0 * inv_s, y1 * inv_s, y2 * inv_s, y3 * inv_s);
    if (rtid == 0) rowScale[row] = sc;
  }
}

// Ultra-fast single-pass warp-per-row RMSNorm -> INT8 (8 rows/CTA, 0 SMEM, 0 __syncthreads()!)
template<int C_DIM>
__global__ void __launch_bounds__(256, 4)
rmsnormInt8WarpKernel(
  const half* __restrict__ X,
  const half* __restrict__ gamma,
  int8_t* __restrict__ Y,
  float* __restrict__ rowScale,
  int M, int Mp, float eps
) {
  constexpr int VECS = C_DIM / 128; // 2 (256), 3 (384)
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp;
  if (row >= Mp) return;

  int8_t* dst = Y + (size_t)row * C_DIM;
  if (row >= M) {
    #pragma unroll
    for (int v = 0; v < VECS; v++) *reinterpret_cast<uint32_t*>(dst + (v * 32 + lane) * 4) = 0u;
    if (lane == 0) rowScale[row] = 0.0f;
    return;
  }

  const half* src = X + (size_t)row * C_DIM;
  float vals[VECS][4];
  float ss = 0.0f;
  if constexpr (C_DIM == 256) {
    uint4 raw = *reinterpret_cast<const uint4*>(src + lane * 8);
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&raw.z));
    float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&raw.w));
    vals[0][0] = f0.x; vals[0][1] = f0.y; vals[0][2] = f1.x; vals[0][3] = f1.y;
    vals[1][0] = f2.x; vals[1][1] = f2.y; vals[1][2] = f3.x; vals[1][3] = f3.y;
    ss = f0.x*f0.x + f0.y*f0.y + f1.x*f1.x + f1.y*f1.y + f2.x*f2.x + f2.y*f2.y + f3.x*f3.x + f3.y*f3.y;
  } else {
    #pragma unroll
    for (int v = 0; v < VECS; v++) {
      uint2 raw = *reinterpret_cast<const uint2*>(src + (v * 32 + lane) * 4);
      float2 a = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
      float2 b = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
      vals[v][0] = a.x; vals[v][1] = a.y; vals[v][2] = b.x; vals[v][3] = b.y;
      ss += a.x*a.x + a.y*a.y + b.x*b.x + b.y*b.y;
    }
  }
  ss += __shfl_xor_sync(0xffffffff, ss, 16);
  ss += __shfl_xor_sync(0xffffffff, ss, 8);
  ss += __shfl_xor_sync(0xffffffff, ss, 4);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  float rstd = rsqrtf(ss * (1.0f / (float)C_DIM) + eps);

  float mx = 0.0f;
  if constexpr (C_DIM == 256) {
    uint4 graw = __ldg(reinterpret_cast<const uint4*>(gamma + lane * 8));
    float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&graw.x));
    float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&graw.y));
    float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&graw.z));
    float2 g3 = __half22float2(*reinterpret_cast<const half2*>(&graw.w));
    vals[0][0] *= rstd * g0.x; vals[0][1] *= rstd * g0.y; vals[0][2] *= rstd * g1.x; vals[0][3] *= rstd * g1.y;
    vals[1][0] *= rstd * g2.x; vals[1][1] *= rstd * g2.y; vals[1][2] *= rstd * g3.x; vals[1][3] *= rstd * g3.y;
    mx = fmaxf(fmaxf(fmaxf(fabsf(vals[0][0]), fabsf(vals[0][1])), fmaxf(fabsf(vals[0][2]), fabsf(vals[0][3]))),
               fmaxf(fmaxf(fabsf(vals[1][0]), fabsf(vals[1][1])), fmaxf(fabsf(vals[1][2]), fabsf(vals[1][3]))));
  } else {
    #pragma unroll
    for (int v = 0; v < VECS; v++) {
      uint2 graw = __ldg(reinterpret_cast<const uint2*>(gamma + (v * 32 + lane) * 4));
      float2 ga = __half22float2(*reinterpret_cast<const half2*>(&graw.x));
      float2 gb = __half22float2(*reinterpret_cast<const half2*>(&graw.y));
      vals[v][0] *= rstd * ga.x; vals[v][1] *= rstd * ga.y;
      vals[v][2] *= rstd * gb.x; vals[v][3] *= rstd * gb.y;
      mx = fmaxf(mx, fmaxf(fmaxf(fabsf(vals[v][0]), fabsf(vals[v][1])), fmaxf(fabsf(vals[v][2]), fabsf(vals[v][3]))));
    }
  }
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));

  float mxClamped = fmaxf(mx, 1e-12f);
  float sc = mxClamped * (1.0f / 127.0f);
  float inv_s = 127.0f * fast_rcp(mxClamped);
  if (lane == 0) rowScale[row] = sc;

  if constexpr (C_DIM == 256) {
    uint2 out;
    out.x = pack_s8x4_ptx(vals[0][0]*inv_s, vals[0][1]*inv_s, vals[0][2]*inv_s, vals[0][3]*inv_s);
    out.y = pack_s8x4_ptx(vals[1][0]*inv_s, vals[1][1]*inv_s, vals[1][2]*inv_s, vals[1][3]*inv_s);
    *reinterpret_cast<uint2*>(dst + lane * 8) = out;
  } else {
    #pragma unroll
    for (int v = 0; v < VECS; v++) {
      *reinterpret_cast<uint32_t*>(dst + (v * 32 + lane) * 4) =
        pack_s8x4_ptx(vals[v][0]*inv_s, vals[v][1]*inv_s, vals[v][2]*inv_s, vals[v][3]*inv_s);
    }
  }
}

// v6.5: Ultra-fast single-pass warp-per-row RMSNorm -> Direct MXFP8 (QUANT_MODE=0) / NVFP4 (QUANT_MODE=1)
// with optional zero-overhead exact 16-pt Walsh-Hadamard transform (USE_RHT16=true: +0.3-0.7 us, 40 regs, 0 spills)!
template<int C_DIM, int QUANT_MODE, bool USE_RHT16 = false>
__global__ void __launch_bounds__(256, 4)
rmsnormBlkWarpKernel(
  const half* __restrict__ X,
  const half* __restrict__ gamma,
  uint8_t* __restrict__ Y_q,
  uint8_t* __restrict__ S_swz,
  int M, int Mp, float eps, float inv_gA_div6, float inv_gA
) {
  constexpr int K_SB = (QUANT_MODE == 1) ? (C_DIM / 64) : (C_DIM / 128);
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int q4 = lane & 3;
  const int row = blockIdx.x * 8 + warp;
  if (row >= Mp) return;
  if (row >= M) {
    if constexpr (QUANT_MODE == 1) {
      for (int c = lane * 4; c < C_DIM / 2; c += 128)
        *reinterpret_cast<uint32_t*>(Y_q + (size_t)row * (C_DIM / 2) + c) = 0u;
      if (lane < C_DIM / 16) S_swz[swz_scale_off(row, lane, K_SB)] = 0;
    } else {
      for (int c = lane * 8; c < C_DIM; c += 256)
        *reinterpret_cast<uint2*>(Y_q + (size_t)row * C_DIM + c) = make_uint2(0u, 0u);
      if (lane < C_DIM / 32) S_swz[swz_scale_off(row, lane, K_SB)] = 0;
    }
    return;
  }
  const half* src = X + (size_t)row * C_DIM;
  constexpr int NB = C_DIM / 128; // 2 (256) or 3 (384)
  float v[NB][4];
  float ss = 0.0f;
  #pragma unroll
  for (int b = 0; b < NB; b++) {
    uint2 raw = *reinterpret_cast<const uint2*>(src + b * 128 + lane * 4);
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    v[b][0] = f0.x; v[b][1] = f0.y; v[b][2] = f1.x; v[b][3] = f1.y;
    ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss))));
  }
  ss += __shfl_xor_sync(0xffffffff, ss, 16);
  ss += __shfl_xor_sync(0xffffffff, ss, 8);
  ss += __shfl_xor_sync(0xffffffff, ss, 4);
  ss += __shfl_xor_sync(0xffffffff, ss, 2);
  ss += __shfl_xor_sync(0xffffffff, ss, 1);
  float rstd = rsqrtf(ss * (1.0f / (float)C_DIM) + eps);
  #pragma unroll
  for (int b = 0; b < NB; b++) {
    uint2 graw = __ldg(reinterpret_cast<const uint2*>(gamma + b * 128 + lane * 4));
    float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&graw.x));
    float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&graw.y));
    float y0 = v[b][0] * rstd * g0.x, y1 = v[b][1] * rstd * g0.y;
    float y2 = v[b][2] * rstd * g1.x, y3 = v[b][3] * rstd * g1.y;
    if constexpr (USE_RHT16) {
      float a0 = y0 + y1, a1 = y0 - y1, a2 = y2 + y3, a3 = y2 - y3;
      float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
      float s0 = __shfl_xor_sync(0xffffffff, b0, 1);
      float s1 = __shfl_xor_sync(0xffffffff, b1, 1);
      float s2 = __shfl_xor_sync(0xffffffff, b2, 1);
      float s3 = __shfl_xor_sync(0xffffffff, b3, 1);
      float sg1 = (q4 & 1) ? -1.0f : 1.0f;
      float c0 = s0 + sg1 * b0, c1 = s1 + sg1 * b1, c2 = s2 + sg1 * b2, c3 = s3 + sg1 * b3;
      float t0 = __shfl_xor_sync(0xffffffff, c0, 2);
      float t1 = __shfl_xor_sync(0xffffffff, c1, 2);
      float t2 = __shfl_xor_sync(0xffffffff, c2, 2);
      float t3 = __shfl_xor_sync(0xffffffff, c3, 2);
      float sg2 = (q4 & 2) ? -0.25f : 0.25f;
      y0 = fmaf(sg2, c0, 0.25f * t0);
      y1 = fmaf(sg2, c1, 0.25f * t1);
      y2 = fmaf(sg2, c2, 0.25f * t2);
      y3 = fmaf(sg2, c3, 0.25f * t3);
    }
    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    if constexpr (QUANT_MODE == 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
      float bs_f = fminf(fmaxf(amax * inv_gA_div6, 1.0f / 512.0f), 448.0f);
      uint8_t bs_u8 = float_to_fp8_e4m3(bs_f);
      float bs_q = fp8_e4m3_to_float(bs_u8);
      float inv_eff = inv_gA * fast_rcp(bs_q);
      uint8_t p0 = float2_to_fp4x2(y0 * inv_eff, y1 * inv_eff);
      uint8_t p1 = float2_to_fp4x2(y2 * inv_eff, y3 * inv_eff);
      *reinterpret_cast<uint16_t*>(Y_q + (size_t)row * (C_DIM / 2) + b * 64 + lane * 2) = uint16_t(p0) | (uint16_t(p1) << 8);
      if ((lane & 3) == 0) S_swz[swz_scale_off(row, b * 8 + (lane >> 2), K_SB)] = bs_u8;
    } else {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
      float inv_s;
      uint8_t e8 = amax_to_e8m0(amax, inv_s);
      uint16_t q01 = float2_to_fp8x2(y0 * inv_s, y1 * inv_s);
      uint16_t q23 = float2_to_fp8x2(y2 * inv_s, y3 * inv_s);
      *reinterpret_cast<uint32_t*>(Y_q + (size_t)row * C_DIM + b * 128 + lane * 4) = uint32_t(q01) | (uint32_t(q23) << 16);
      if ((lane & 7) == 0) S_swz[swz_scale_off(row, b * 4 + (lane >> 3), K_SB)] = e8;
    }
  }
}

// Ultra-fast single-pass warp-per-row FP16 [Mp, K] -> INT8 [Mp, K] + rowScale [Mp]
// Zero SMEM, zero __syncthreads(), 128-bit uint4 LDG + FP16 __habs2/__hmax2! (8 rows/CTA)
template<int K_DIM>
__global__ void __launch_bounds__(256, 4)
fp16ToInt8RowQuantKernel(
  const half* __restrict__ X,
  int8_t* __restrict__ Y,
  float* __restrict__ rowScale,
  int M, int Mp
) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp;
  if (row >= Mp) return;

  int8_t* dstRow = Y + (size_t)row * K_DIM;
  if constexpr ((K_DIM % 256) == 0) {
    constexpr int VECS8 = K_DIM / 256; // 1 (256), 3 (768), 4 (1024)
    if (row >= M) {
      #pragma unroll
      for (int v = 0; v < VECS8; v++) *reinterpret_cast<uint2*>(dstRow + (v * 32 + lane) * 8) = make_uint2(0, 0);
      if (lane == 0) rowScale[row] = 0.0f;
      return;
    }
    const half* srcRow = X + (size_t)row * K_DIM;
    uint4 raw[VECS8];
    __half2 hmx = __float2half2_rn(0.0f);
    #pragma unroll
    for (int v = 0; v < VECS8; v++) {
      raw[v] = *reinterpret_cast<const uint4*>(srcRow + (v * 32 + lane) * 8);
      __half2 a = __habs2(*reinterpret_cast<const __half2*>(&raw[v].x));
      __half2 b = __habs2(*reinterpret_cast<const __half2*>(&raw[v].y));
      __half2 c = __habs2(*reinterpret_cast<const __half2*>(&raw[v].z));
      __half2 d = __habs2(*reinterpret_cast<const __half2*>(&raw[v].w));
      hmx = __hmax2(hmx, __hmax2(__hmax2(a, b), __hmax2(c, d)));
    }
    float2 mf = __half22float2(hmx);
    float mx = fmaxf(mf.x, mf.y);
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));

    float mxClamped = fmaxf(mx, 1e-12f);
    float sc = mxClamped * (1.0f / 127.0f);
    float inv_s = 127.0f * fast_rcp(mxClamped);
    if (lane == 0) rowScale[row] = sc;

    #pragma unroll
    for (int v = 0; v < VECS8; v++) {
      float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw[v].x));
      float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw[v].y));
      float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw[v].z));
      float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw[v].w));
      uint2 out;
      out.x = pack_s8x4_ptx(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
      out.y = pack_s8x4_ptx(f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s);
      *reinterpret_cast<uint2*>(dstRow + (v * 32 + lane) * 8) = out;
    }
  } else {
    constexpr int VECS = K_DIM / 128; // 3 (384)
    if (row >= M) {
      #pragma unroll
      for (int v = 0; v < VECS; v++) *reinterpret_cast<uint32_t*>(dstRow + (v * 32 + lane) * 4) = 0u;
      if (lane == 0) rowScale[row] = 0.0f;
      return;
    }
    const half* srcRow = X + (size_t)row * K_DIM;
    uint2 raw[VECS];
    __half2 hmx = __float2half2_rn(0.0f);
    #pragma unroll
    for (int v = 0; v < VECS; v++) {
      raw[v] = *reinterpret_cast<const uint2*>(srcRow + (v * 32 + lane) * 4);
      __half2 a = __habs2(*reinterpret_cast<const __half2*>(&raw[v].x));
      __half2 b = __habs2(*reinterpret_cast<const __half2*>(&raw[v].y));
      hmx = __hmax2(hmx, __hmax2(a, b));
    }
    float2 mf = __half22float2(hmx);
    float mx = fmaxf(mf.x, mf.y);
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));

    float mxClamped = fmaxf(mx, 1e-12f);
    float sc = mxClamped * (1.0f / 127.0f);
    float inv_s = 127.0f * fast_rcp(mxClamped);
    if (lane == 0) rowScale[row] = sc;

    #pragma unroll
    for (int v = 0; v < VECS; v++) {
      float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw[v].x));
      float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw[v].y));
      *reinterpret_cast<uint32_t*>(dstRow + (v * 32 + lane) * 4) =
        pack_s8x4_ptx(a.x * inv_s, a.y * inv_s, b.x * inv_s, b.y * inv_s);
    }
  }
}

// ============================================================================
// Trunk Kernel 2A: MEGA-FUSED V3 FP16 Attention (15x15 S=225 and 19x19 S=361!)
// Templated over: BOARD_LEN (15 or 19), H (8 or 12), USE_QKNORM, HAS_MASK,
// OUT_MODE (0 = MXFP8 [SM120], 1 = FP16, 2 = Direct Grp32-INT8 [v4.0 SM89!])
// ============================================================================
template<int BOARD_LEN, int H_DIM, bool USE_QKNORM, bool HAS_MASK, int OUT_MODE, int Q_SPLITS, int NWARPS, int MIN_BLKS, int BKV = 64, int Q_OVL = 0>
__global__ void __launch_bounds__(NWARPS * 32, MIN_BLKS)
megaFusedAttnV3Fp16Kernel(
  const half* __restrict__ QKV,
  const half* __restrict__ qGamma,
  const half* __restrict__ kGamma,
  const half2* __restrict__ ropeCosSin,
  const uint32_t* __restrict__ maskBits, // [microB * MASK_WORDS] when HAS_MASK
  uint8_t* __restrict__ O_mx,            // MXFP8 [Mp, C] (OUT_MODE==0) or Grp32-INT8 [Mp, C] (OUT_MODE==2)
  uint8_t* __restrict__ O_swz,           // SWIZZLE_32_4_4 (OUT_MODE==0)
  half* __restrict__ O_fp16,             // FP16 [Mp, C] (OUT_MODE==1)
  float* __restrict__ O_grp_scale,       // [H, Mp_alloc] column-major Grp32 scale (OUT_MODE==2)
  int Mp_alloc,
  float qEps, float kEps
) {
  constexpr int C_DIM = H_DIM * 32;
  constexpr int QKV_STRIDE = C_DIM * 3;
  constexpr int K_SB = C_DIM / 128;
  constexpr int S = BOARD_LEN * BOARD_LEN;
  constexpr int S_PAD = ((S + 63) / 64) * 64;      // 256 for 15x15, 384 for 19x19
  constexpr int NUM_TILES = S_PAD / BKV;           // 4/2 for 15x15, 6/3 for 19x19
  constexpr int WORDS_PER_TILE = BKV / 32;         // 2 for BKV=64, 4 for BKV=128
  constexpr int MASK_WORDS = S_PAD / 32;           // 8 for 15x15, 12 for 19x19
  constexpr int D = 32;
  constexpr int NT = BKV / 8;                      // 8 for BKV=64, 16 for BKV=128
  constexpr int NTHREADS = NWARPS * 32;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int q4 = lane & 3;

  const int qSplit = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;

  constexpr bool USE_STATIC_SMEM = (BOARD_LEN == 15) || (!HAS_MASK);
  half* kSmem;
  half* vSmem;
  uint32_t* s_mBits;
  if constexpr (USE_STATIC_SMEM) {
    __shared__ __align__(16) half st_kv[2 * S_PAD * D];
    __shared__ uint32_t st_mb[HAS_MASK ? MASK_WORDS : 1];
    kSmem = st_kv;
    vSmem = st_kv + S_PAD * D;
    s_mBits = st_mb;
  } else {
    extern __shared__ __align__(16) half dyn_smem[];
    kSmem = dyn_smem;
    vSmem = dyn_smem + S_PAD * D;
    s_mBits = reinterpret_cast<uint32_t*>(dyn_smem + 2 * S_PAD * D);
  }

  if constexpr (HAS_MASK) {
    if (tid < MASK_WORDS) s_mBits[tid] = maskBits[(size_t)b * MASK_WORDS + tid];
  }

  const half* Qbase = QKV + (size_t)b * S * QKV_STRIDE + h * D;
  const half* Kbase = Qbase + C_DIM;
  const half* Vbase = Qbase + C_DIM * 2;
  const half2* ropeHead = ropeCosSin + (size_t)h * S * 16;

  // Overlap V cp.async behind K-Norm + RoPE: commit K first, commit V second, wait_group 1 -> run K-Norm+RoPE -> wait_group 0!
  #pragma unroll
  for (int i = tid; i < S * 4; i += NTHREADS) {
    int row = i >> 2;
    int chunk = i & 3;
    int swz = (row << 5) | ((chunk ^ (row & 3)) << 3);
    cp_async16(&kSmem[swz], Kbase + (size_t)row * QKV_STRIDE + (chunk << 3));
  }
  asm volatile("cp.async.commit_group;\n");
  #pragma unroll
  for (int i = tid; i < S * 4; i += NTHREADS) {
    int row = i >> 2;
    int chunk = i & 3;
    int swz = (row << 5) | ((chunk ^ (row & 3)) << 3);
    cp_async16(&vSmem[swz], Vbase + (size_t)row * QKV_STRIDE + (chunk << 3));
  }
  asm volatile("cp.async.commit_group;\n");
  for (int i = tid; i < (S_PAD - S) * 4; i += NTHREADS) {
    int row = S + (i >> 2);
    int chunk = i & 3;
    int swz = (row << 5) | ((chunk ^ (row & 3)) << 3);
    *reinterpret_cast<uint4*>(&kSmem[swz]) = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&vSmem[swz]) = make_uint4(0, 0, 0, 0);
  }
  asm volatile("cp.async.wait_group 1;\n");
  __syncthreads();

  auto is_valid_pos = [&](int pos) -> bool {
    if constexpr (HAS_MASK) {
      return (pos < S) && (((s_mBits[pos >> 5] >> (pos & 31)) & 1u) != 0u);
    } else {
      return pos < S;
    }
  };

  constexpr bool USE_FP16_ROPE = (!USE_QKNORM);
  const float scaleLog2 = 0.17677669529663687f * 1.4426950408889634f;
  constexpr int TOTAL_QTILES = (S + 15) / 16; // 15 for 15x15, 23 for 19x19
  constexpr int QTILES_PER_SPLIT = (TOTAL_QTILES + Q_SPLITS - 1) / Q_SPLITS;
  constexpr int QTILES_PER_WARP = (QTILES_PER_SPLIT + NWARPS - 1) / NWARPS;
  constexpr bool DO_Q_OVL = (Q_OVL == 1) && (QTILES_PER_WARP == 1) && (!HAS_MASK);

  // In-place 128-bit uint4 (Optional KNorm) + Learned 2D RoPE on kSmem (1 LDS.128 + 1 LDG.128 + 1 STS.128!)
  {
    float2 kg0 = make_float2(1.0f, 1.0f), kg1 = kg0, kg2_ = kg0, kg3 = kg0;
    if constexpr (USE_QKNORM) {
      uint4 kg_u = __ldg(reinterpret_cast<const uint4*>(kGamma + q4 * 8));
      kg0  = __half22float2(*reinterpret_cast<const half2*>(&kg_u.x));
      kg1  = __half22float2(*reinterpret_cast<const half2*>(&kg_u.y));
      kg2_ = __half22float2(*reinterpret_cast<const half2*>(&kg_u.z));
      kg3  = __half22float2(*reinterpret_cast<const half2*>(&kg_u.w));
    }
    constexpr int ROW_STEP = NTHREADS >> 2;
    const int row_grp = tid >> 2;
    for (int base = 0; base < S; base += ROW_STEP) {
      int row = base + row_grp;
      bool live = (row < S);
      int r_safe = live ? row : 0;
      int swz = (r_safe << 5) | ((q4 ^ (r_safe & 3)) << 3);
      uint4 kv = *reinterpret_cast<const uint4*>(&kSmem[swz]);
      if constexpr (USE_FP16_ROPE) {
        if (live) {
          uint4 cs_u = __ldg(reinterpret_cast<const uint4*>(ropeHead + row * 16 + q4 * 4));
          *reinterpret_cast<uint4*>(&kSmem[swz]) = make_uint4(
            apply_rope_fp16x2(kv.x, cs_u.x), apply_rope_fp16x2(kv.y, cs_u.y),
            apply_rope_fp16x2(kv.z, cs_u.z), apply_rope_fp16x2(kv.w, cs_u.w));
        }
      } else {
        float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kv.x));
        float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kv.y));
        float2 k2 = __half22float2(*reinterpret_cast<const half2*>(&kv.z));
        float2 k3 = __half22float2(*reinterpret_cast<const half2*>(&kv.w));
        float rstd = 1.0f;
        if constexpr (USE_QKNORM) {
          float ss = k0.x*k0.x + k0.y*k0.y + k1.x*k1.x + k1.y*k1.y +
                     k2.x*k2.x + k2.y*k2.y + k3.x*k3.x + k3.y*k3.y;
          ss += __shfl_xor_sync(0xffffffff, ss, 1);
          ss += __shfl_xor_sync(0xffffffff, ss, 2);
          rstd = rsqrtf(ss * (1.0f / 32.0f) + kEps);
        }
        if (live) {
          uint4 cs_u = __ldg(reinterpret_cast<const uint4*>(ropeHead + row * 16 + q4 * 4));
          auto apply_kr = [&](float2 v, float2 g, uint32_t csu) -> uint32_t {
            float a = USE_QKNORM ? (v.x * rstd * g.x) : v.x;
            float b_ = USE_QKNORM ? (v.y * rstd * g.y) : v.y;
            float2 cs = __half22float2(*reinterpret_cast<const half2*>(&csu));
            return pack_h2(a * cs.x - b_ * cs.y, a * cs.y + b_ * cs.x);
          };
          *reinterpret_cast<uint4*>(&kSmem[swz]) = make_uint4(
            apply_kr(k0, kg0, cs_u.x), apply_kr(k1, kg1, cs_u.y),
            apply_kr(k2, kg2_, cs_u.z), apply_kr(k3, kg3, cs_u.w));
        }
      }
    }
  }

  auto load_q_tile_fn = [&](int qRowStart, float2 qg0, float2 qg1, float2 qg2_, float2 qg3, uint32_t qA[2][4]) {
    __half2 scH2 = __float2half2_rn(scaleLog2);
    auto load_q_row = [&](int r, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
      const bool live = (r < S);
      const int r_safe = live ? r : 0;
      uint4 qv  = live ? __ldg(reinterpret_cast<const uint4*>(Qbase + (size_t)r_safe * QKV_STRIDE + q4 * 8)) : make_uint4(0, 0, 0, 0);
      uint4 csu = live ? __ldg(reinterpret_cast<const uint4*>(ropeHead + r_safe * 16 + q4 * 4)) : make_uint4(0, 0, 0, 0);
      if constexpr (USE_FP16_ROPE) {
        if (live) {
          __half2 s0 = __hmul2(*reinterpret_cast<__half2*>(&qv.x), scH2);
          __half2 s1 = __hmul2(*reinterpret_cast<__half2*>(&qv.y), scH2);
          __half2 s2 = __hmul2(*reinterpret_cast<__half2*>(&qv.z), scH2);
          __half2 s3 = __hmul2(*reinterpret_cast<__half2*>(&qv.w), scH2);
          o0 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s0), csu.x);
          o1 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s1), csu.y);
          o2 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s2), csu.z);
          o3 = apply_rope_fp16x2(*reinterpret_cast<uint32_t*>(&s3), csu.w);
        } else { o0 = o1 = o2 = o3 = 0u; }
      } else {
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&qv.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&qv.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&qv.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&qv.w));
        float rstd = scaleLog2;
        if constexpr (USE_QKNORM) {
          float ss = f0.x*f0.x + f0.y*f0.y + f1.x*f1.x + f1.y*f1.y +
                     f2.x*f2.x + f2.y*f2.y + f3.x*f3.x + f3.y*f3.y;
          ss += __shfl_xor_sync(0xffffffff, ss, 1);
          ss += __shfl_xor_sync(0xffffffff, ss, 2);
          rstd = rsqrtf(ss * (1.0f / 32.0f) + qEps) * scaleLog2;
        }
        auto apply_qr = [&](float2 v, float2 g, uint32_t c) -> uint32_t {
          float a = USE_QKNORM ? (v.x * rstd * g.x) : (v.x * rstd);
          float b_ = USE_QKNORM ? (v.y * rstd * g.y) : (v.y * rstd);
          float2 cs = __half22float2(*reinterpret_cast<const half2*>(&c));
          return pack_h2(a * cs.x - b_ * cs.y, a * cs.y + b_ * cs.x);
        };
        o0 = live ? apply_qr(f0, qg0,  csu.x) : 0u;
        o1 = live ? apply_qr(f1, qg1,  csu.y) : 0u;
        o2 = live ? apply_qr(f2, qg2_, csu.z) : 0u;
        o3 = live ? apply_qr(f3, qg3,  csu.w) : 0u;
      }
      transpose4x4_q4(o0, o1, o2, o3, q4);
    };
    load_q_row(qRowStart + gr,     qA[0][0], qA[0][2], qA[1][0], qA[1][2]);
    load_q_row(qRowStart + gr + 8, qA[0][1], qA[0][3], qA[1][1], qA[1][3]);
  };

  uint32_t qA_ovl[2][4];
  if constexpr (DO_Q_OVL) {
    int qTileIdx = qSplit * QTILES_PER_SPLIT + warp;
    if (qTileIdx < TOTAL_QTILES) {
      float2 qg0 = make_float2(1.0f, 1.0f), qg1 = qg0, qg2_ = qg0, qg3 = qg0;
      if constexpr (USE_QKNORM) {
        uint4 qg_u = __ldg(reinterpret_cast<const uint4*>(qGamma + q4 * 8));
        qg0  = __half22float2(*reinterpret_cast<const half2*>(&qg_u.x));
        qg1  = __half22float2(*reinterpret_cast<const half2*>(&qg_u.y));
        qg2_ = __half22float2(*reinterpret_cast<const half2*>(&qg_u.z));
        qg3  = __half22float2(*reinterpret_cast<const half2*>(&qg_u.w));
      }
      load_q_tile_fn(qTileIdx * 16, qg0, qg1, qg2_, qg3, qA_ovl);
    }
  }

  asm volatile("cp.async.wait_group 0;\n");
  __syncthreads();

  float2 qg0_h = make_float2(1.0f, 1.0f), qg1_h = qg0_h, qg2_h = qg0_h, qg3_h = qg0_h;
  if constexpr (USE_QKNORM && QTILES_PER_WARP > 1) {
    uint4 qg_u = __ldg(reinterpret_cast<const uint4*>(qGamma + q4 * 8));
    qg0_h = __half22float2(*reinterpret_cast<const half2*>(&qg_u.x));
    qg1_h = __half22float2(*reinterpret_cast<const half2*>(&qg_u.y));
    qg2_h = __half22float2(*reinterpret_cast<const half2*>(&qg_u.z));
    qg3_h = __half22float2(*reinterpret_cast<const half2*>(&qg_u.w));
  }

  #pragma unroll 1
  for (int qt = 0; qt < QTILES_PER_WARP; qt++) {
    int qTileIdx = qSplit * QTILES_PER_SPLIT + warp + qt * NWARPS;
    if (qTileIdx >= TOTAL_QTILES) continue;
    int qRowStart = qTileIdx * 16;

    if constexpr (HAS_MASK) {
      uint32_t qMask16 = (s_mBits[qTileIdx >> 1] >> ((qTileIdx & 1) << 4)) & 0xFFFFu;
      if (qMask16 == 0u) {
        auto zero_row = [&](int r) {
          if (r >= S) return;
          int global_row = b * S + r;
          if constexpr (OUT_MODE == 1) {
            *reinterpret_cast<uint4*>(O_fp16 + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = make_uint4(0, 0, 0, 0);
          } else if constexpr (OUT_MODE == 2) {
            *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(O_mx) + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = make_uint2(0, 0);
            if (q4 == 0) O_grp_scale[(size_t)h * Mp_alloc + global_row] = 0.0f;
          } else {
            uint8_t* dst = O_mx + (size_t)global_row * C_DIM + h * 32;
            #pragma unroll
            for (int nt = 0; nt < 4; nt++)
              *reinterpret_cast<uint16_t*>(dst + nt * 8 + q4 * 2) = 0;
            if (q4 == 0) O_swz[swz_scale_off(global_row, h, K_SB)] = 0;
          }
        };
        zero_row(qRowStart + gr);
        zero_row(qRowStart + gr + 8);
        continue;
      }
    }

    // 128-bit uint4 Q-Norm + RoPE + warp-safe 4-SHFL 4x4 register transpose!
    uint32_t qA[2][4];
    if constexpr (DO_Q_OVL) {
      #pragma unroll
      for (int i = 0; i < 2; i++)
        #pragma unroll
        for (int j = 0; j < 4; j++) qA[i][j] = qA_ovl[i][j];
    } else if constexpr (QTILES_PER_WARP > 1) {
      load_q_tile_fn(qRowStart, qg0_h, qg1_h, qg2_h, qg3_h, qA);
    } else {
      float2 qg0 = make_float2(1.0f, 1.0f), qg1 = qg0, qg2_ = qg0, qg3 = qg0;
      if constexpr (USE_QKNORM) {
        uint4 qg_u = __ldg(reinterpret_cast<const uint4*>(qGamma + q4 * 8));
        qg0  = __half22float2(*reinterpret_cast<const half2*>(&qg_u.x));
        qg1  = __half22float2(*reinterpret_cast<const half2*>(&qg_u.y));
        qg2_ = __half22float2(*reinterpret_cast<const half2*>(&qg_u.z));
        qg3  = __half22float2(*reinterpret_cast<const half2*>(&qg_u.w));
      }
      load_q_tile_fn(qRowStart, qg0, qg1, qg2_, qg3, qA);
    }

    uint32_t oAccH[4][2] = {{0,0},{0,0},{0,0},{0,0}};
    float rowMax0 = -1e30f, rowMax1 = -1e30f;
    float rowSum0 = 0.0f, rowSum1 = 0.0f;
    bool isFirst = true;

    constexpr bool USE_PEEL_BOTH = (!HAS_MASK) && (QTILES_PER_WARP == 1 || (BOARD_LEN == 19 && BKV <= 96));
    constexpr bool USE_PV_BPREF  = (!HAS_MASK) && ((OUT_MODE != 0 && (BKV <= 96 || QTILES_PER_WARP > 1)) || (OUT_MODE == 0 && (BOARD_LEN == 15 || BKV <= 96 || QTILES_PER_WARP == 1)));
    constexpr bool USE_RAW_EP    = (!HAS_MASK) && (OUT_MODE == 2);

    auto run_tile = [&](int tile, auto firstTag, auto lastTag) {
      constexpr int F_MODE = decltype(firstTag)::value; // 0=never-first, 1=always-first, 2=runtime
      constexpr int L_MODE = decltype(lastTag)::value;  // 0=never-last,  1=always-last,  2=runtime
      (void)L_MODE;
      uint32_t anyMask = 0xFFFFFFFFu, allMask = 0xFFFFFFFFu;
      (void)anyMask; (void)allMask;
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
      uint32_t sH[NT][2];
      #pragma unroll
      for (int nt = 0; nt < NT; nt++) { sH[nt][0] = 0u; sH[nt][1] = 0u; }

      #pragma unroll
      for (int kt = 0; kt < 2; kt++) {
        #pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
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
          for (int nt = 0; nt < NT; nt++) {
            uint32_t w = s_mBits[tile * WORDS_PER_TILE + (nt >> 2)];
            uint32_t pair = (w >> (((nt & 3) << 3) + (q4 << 1))) & 3u;
            uint32_t keep = ((pair & 1u) ? 0x0000FFFFu : 0u) | ((pair & 2u) ? 0xFFFF0000u : 0u);
            uint32_t fill = 0xFBFFFBFFu & ~keep;
            sH[nt][0] = (sH[nt][0] & keep) | fill;
            sH[nt][1] = (sH[nt][1] & keep) | fill;
          }
        }
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[nt][0]));
          hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[nt][1]));
        }
      } else {
        auto do_nomask = [&]() {
          #pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[nt][0]));
            hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[nt][1]));
          }
        };
        auto do_mask = [&]() {
          #pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            int c0 = kvOff + nt * 8 + q4 * 2;
            uint32_t keep = ((c0 < S) ? 0x0000FFFFu : 0u) | ((c0 + 1 < S) ? 0xFFFF0000u : 0u);
            uint32_t fill = 0xFBFFFBFFu & ~keep;
            sH[nt][0] = (sH[nt][0] & keep) | fill;
            sH[nt][1] = (sH[nt][1] & keep) | fill;
            hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[nt][0]));
            hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[nt][1]));
          }
        };
        if constexpr (L_MODE == 0) do_nomask();
        else if constexpr (L_MODE == 1) do_mask();
        else { if (tile < NUM_TILES - 1) do_nomask(); else do_mask(); }
      }
      float2 hm0f = __half22float2(hmax0);
      float2 hm1f = __half22float2(hmax1);
      float m0 = fmaxf(hm0f.x, hm0f.y);
      float m1 = fmaxf(hm1f.x, hm1f.y);
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));

      float newMax0, newMax1;
      if constexpr (F_MODE == 1) {
        newMax0 = m0; newMax1 = m1;
      } else if constexpr (F_MODE == 0) {
        newMax0 = fmaxf(rowMax0, m0); newMax1 = fmaxf(rowMax1, m1);
        float alpha0 = fast_exp2(rowMax0 - newMax0);
        float alpha1 = fast_exp2(rowMax1 - newMax1);
        rowSum0 *= alpha0; rowSum1 *= alpha1;
        __half2 a0h = __float2half2_rn(alpha0);
        __half2 a1h = __float2half2_rn(alpha1);
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          __half2 v0 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[nt][0]), a0h);
          __half2 v1 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[nt][1]), a1h);
          oAccH[nt][0] = *reinterpret_cast<uint32_t*>(&v0);
          oAccH[nt][1] = *reinterpret_cast<uint32_t*>(&v1);
        }
      } else {
        newMax0 = isFirst ? m0 : fmaxf(rowMax0, m0);
        newMax1 = isFirst ? m1 : fmaxf(rowMax1, m1);
        if (!isFirst) {
          float alpha0 = fast_exp2(rowMax0 - newMax0);
          float alpha1 = fast_exp2(rowMax1 - newMax1);
          rowSum0 *= alpha0; rowSum1 *= alpha1;
          __half2 a0h = __float2half2_rn(alpha0);
          __half2 a1h = __float2half2_rn(alpha1);
          #pragma unroll
          for (int nt = 0; nt < 4; nt++) {
            __half2 v0 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[nt][0]), a0h);
            __half2 v1 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[nt][1]), a1h);
            oAccH[nt][0] = *reinterpret_cast<uint32_t*>(&v0);
            oAccH[nt][1] = *reinterpret_cast<uint32_t*>(&v1);
          }
        }
        isFirst = false;
      }
      rowMax0 = newMax0; rowMax1 = newMax1;

      float sum0 = 0.0f, sum1 = 0.0f;
      #pragma unroll
      for (int c = 0; c < NT / 4; c++) {
        uint32_t pA[2][4];
        #pragma unroll
        for (int sub = 0; sub < 2; sub++) {
          int kt2 = 2 * c + sub;
          float2 f00 = __half22float2(*reinterpret_cast<__half2*>(&sH[2*kt2][0]));
          float2 f01 = __half22float2(*reinterpret_cast<__half2*>(&sH[2*kt2][1]));
          float2 f10 = __half22float2(*reinterpret_cast<__half2*>(&sH[2*kt2+1][0]));
          float2 f11 = __half22float2(*reinterpret_cast<__half2*>(&sH[2*kt2+1][1]));
          float p00 = fast_exp2(f00.x - newMax0);
          float p01 = fast_exp2(f00.y - newMax0);
          float p02 = fast_exp2(f01.x - newMax1);
          float p03 = fast_exp2(f01.y - newMax1);
          float p10 = fast_exp2(f10.x - newMax0);
          float p11 = fast_exp2(f10.y - newMax0);
          float p12 = fast_exp2(f11.x - newMax1);
          float p13 = fast_exp2(f11.y - newMax1);
          sum0 += (p00 + p01) + (p10 + p11);
          sum1 += (p02 + p03) + (p12 + p13);
          pA[sub][0] = pack_h2(p00, p01);
          pA[sub][1] = pack_h2(p02, p03);
          pA[sub][2] = pack_h2(p10, p11);
          pA[sub][3] = pack_h2(p12, p13);
        }
        int vr = kvOff + c * 32 + lane;
        if constexpr (USE_PV_BPREF) {
          uint32_t bf[2][4];
          ldmatrix_x4_trans(bf[0][0], bf[0][1], bf[0][2], bf[0][3], &vSmem[swz_off32(vr, 0)]);
          #pragma unroll
          for (int nt = 0; nt < 4; nt++) {
            int bcur = nt & 1, bnxt = bcur ^ 1;
            if (nt + 1 < 4) ldmatrix_x4_trans(bf[bnxt][0], bf[bnxt][1], bf[bnxt][2], bf[bnxt][3], &vSmem[swz_off32(vr, (nt + 1) * 8)]);
            mma_f16_16816(oAccH[nt], pA[0], &bf[bcur][0]);
            mma_f16_16816(oAccH[nt], pA[1], &bf[bcur][2]);
          }
        } else {
          #pragma unroll
          for (int nt = 0; nt < 4; nt++) {
            uint32_t bf[4];
            ldmatrix_x4_trans(bf[0], bf[1], bf[2], bf[3], &vSmem[swz_off32(vr, nt * 8)]);
            mma_f16_16816(oAccH[nt], pA[0], bf);
            mma_f16_16816(oAccH[nt], pA[1], bf + 2);
          }
        }
      }
      sum0 += __shfl_xor_sync(0xffffffff, sum0, 1);
      sum0 += __shfl_xor_sync(0xffffffff, sum0, 2);
      sum1 += __shfl_xor_sync(0xffffffff, sum1, 1);
      sum1 += __shfl_xor_sync(0xffffffff, sum1, 2);
      rowSum0 += sum0; rowSum1 += sum1;
    };

    if constexpr (USE_PEEL_BOTH) {
      run_tile(0, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
      if constexpr (NUM_TILES > 2) {
        #pragma unroll 1
        for (int tile = 1; tile < NUM_TILES - 1; tile++)
          run_tile(tile, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
      }
      run_tile(NUM_TILES - 1, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
    } else {
      #pragma unroll 1
      for (int tile = 0; tile < NUM_TILES; tile++)
        run_tile(tile, std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
    }

    int r0 = qRowStart + gr;
    int r1 = r0 + 8;

    auto write_row = [&](int r, float rSum, int halfIdx) {
      if constexpr (OUT_MODE == 1) {
        float inv = (rSum > 0.0f) ? fast_rcp(rSum) : 0.0f;
        bool live = (r < S) && is_valid_pos(r);
        __half2 invH = __float2half2_rn(live ? inv : 0.0f);
        __half2 h0 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[0][halfIdx]), invH);
        __half2 h1 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[1][halfIdx]), invH);
        __half2 h2 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[2][halfIdx]), invH);
        __half2 h3 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[3][halfIdx]), invH);
        uint32_t u0 = *reinterpret_cast<uint32_t*>(&h0), u1 = *reinterpret_cast<uint32_t*>(&h1),
                 u2 = *reinterpret_cast<uint32_t*>(&h2), u3 = *reinterpret_cast<uint32_t*>(&h3);
        transpose4x4_q4(u0, u1, u2, u3, q4);
        if (r < S) {
          int global_row = b * S + r;
          *reinterpret_cast<uint4*>(O_fp16 + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = make_uint4(u0, u1, u2, u3);
        }
      } else if constexpr (OUT_MODE == 2) {
        bool live = (r < S) && is_valid_pos(r);
        __half2 h0, h1, h2, h3;
        float sc, inv_s;
        if constexpr (USE_RAW_EP) {
          h0 = *reinterpret_cast<__half2*>(&oAccH[0][halfIdx]);
          h1 = *reinterpret_cast<__half2*>(&oAccH[1][halfIdx]);
          h2 = *reinterpret_cast<__half2*>(&oAccH[2][halfIdx]);
          h3 = *reinterpret_cast<__half2*>(&oAccH[3][halfIdx]);
          __half2 hmx = __hmax2(__hmax2(__habs2(h0), __habs2(h1)), __hmax2(__habs2(h2), __habs2(h3)));
          float inv = (rSum > 0.0f) ? fast_rcp(rSum) : 0.0f;
          float2 mf = __half22float2(hmx);
          float amax = fmaxf(mf.x, mf.y);
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
          sc = live ? (fmaxf(amax * inv, 1e-12f) * (1.0f / 127.0f)) : 0.0f;
          inv_s = (live && amax > 1e-12f) ? (127.0f * fast_rcp(amax)) : 0.0f;
        } else {
          float inv = (rSum > 0.0f) ? fast_rcp(rSum) : 0.0f;
          __half2 invH = __float2half2_rn(live ? inv : 0.0f);
          h0 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[0][halfIdx]), invH);
          h1 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[1][halfIdx]), invH);
          h2 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[2][halfIdx]), invH);
          h3 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[3][halfIdx]), invH);
          __half2 hmx = __hmax2(__hmax2(__habs2(h0), __habs2(h1)), __hmax2(__habs2(h2), __habs2(h3)));
          float2 mf = __half22float2(hmx);
          float amax = fmaxf(mf.x, mf.y);
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
          float mxC = fmaxf(amax, 1e-12f);
          sc = live ? (mxC * (1.0f / 127.0f)) : 0.0f;
          inv_s = live ? (127.0f * fast_rcp(mxC)) : 0.0f;
        }
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2), f3 = __half22float2(h3);
        uint32_t u0 = pack_s8x4_ptx(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
        uint32_t u1 = pack_s8x4_ptx(f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s);
        uint32_t b0 = u0 & 0xFFFFu, b1 = u0 >> 16, b2 = u1 & 0xFFFFu, b3 = u1 >> 16;
        transpose4x4_q4(b0, b1, b2, b3, q4);
        uint2 out8;
        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.x) : "r"(b0), "r"(b1));
        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.y) : "r"(b2), "r"(b3));
        if (r < S) {
          int global_row = b * S + r;
          *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(O_mx) + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = out8;
          if (q4 == 0) O_grp_scale[(size_t)h * Mp_alloc + global_row] = sc;
        }
      } else {
        // v6.3 RAW_EP + 4-SHFL coalesced 64-bit uint2 MXFP8 writes (100% warp-safe & mask-exact!)
        bool live = (r < S) && is_valid_pos(r);
        __half2 h0 = *reinterpret_cast<__half2*>(&oAccH[0][halfIdx]);
        __half2 h1 = *reinterpret_cast<__half2*>(&oAccH[1][halfIdx]);
        __half2 h2 = *reinterpret_cast<__half2*>(&oAccH[2][halfIdx]);
        __half2 h3 = *reinterpret_cast<__half2*>(&oAccH[3][halfIdx]);
        __half2 hmx = __hmax2(__hmax2(__habs2(h0), __habs2(h1)), __hmax2(__habs2(h2), __habs2(h3)));
        float inv = (rSum > 0.0f) ? fast_rcp(rSum) : 0.0f;
        float2 mf = __half22float2(hmx);
        float amax = fmaxf(mf.x, mf.y);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        float inv_s = 0.0f;
        uint8_t e8 = live ? amax_to_e8m0(amax * inv, inv_s) : 0;
        float sc_raw = live ? (inv * inv_s) : 0.0f;
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2), f3 = __half22float2(h3);
        uint32_t b0 = live ? float2_to_fp8x2(f0.x * sc_raw, f0.y * sc_raw) : 0u;
        uint32_t b1 = live ? float2_to_fp8x2(f1.x * sc_raw, f1.y * sc_raw) : 0u;
        uint32_t b2 = live ? float2_to_fp8x2(f2.x * sc_raw, f2.y * sc_raw) : 0u;
        uint32_t b3 = live ? float2_to_fp8x2(f3.x * sc_raw, f3.y * sc_raw) : 0u;
        transpose4x4_q4(b0, b1, b2, b3, q4);
        uint2 out8;
        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.x) : "r"(b0), "r"(b1));
        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.y) : "r"(b2), "r"(b3));
        if (r < S) {
          int global_row = b * S + r;
          *reinterpret_cast<uint2*>(O_mx + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = out8;
          if (q4 == 0) O_swz[swz_scale_off(global_row, h, K_SB)] = e8;
        }
      }
    };
    write_row(r0, rowSum0, 0);
    write_row(r1, rowSum1, 1);
  }
}

// ============================================================================
// Trunk Kernel 2A2: MEGA-FUSED V3 FP16 2-Q-TILE/WARP (32x32 Q/warp) Attention!
// Halves K & V ldmatrix SMEM traffic via 2-Q-tile register reuse (STACK:0!)
// ============================================================================
template<int BOARD_LEN, int H_DIM, bool USE_QKNORM, bool HAS_MASK, int OUT_MODE, int Q_SPLITS, int NWARPS, int MIN_BLKS, int BKV = 64>
__global__ void __launch_bounds__(NWARPS * 32, MIN_BLKS)
megaFusedAttnV3Fp16_2QKernel(
  const half* __restrict__ QKV,
  const half* __restrict__ qGamma,
  const half* __restrict__ kGamma,
  const half2* __restrict__ ropeCosSin,
  const uint32_t* __restrict__ maskBits,
  uint8_t* __restrict__ O_mx,
  uint8_t* __restrict__ O_swz,
  half* __restrict__ O_fp16,
  float* __restrict__ O_grp_scale,
  int Mp_alloc,
  float qEps, float kEps
) {
  constexpr int C_DIM = H_DIM * 32;
  constexpr int QKV_STRIDE = C_DIM * 3;
  constexpr int K_SB = C_DIM / 128;
  constexpr int S = BOARD_LEN * BOARD_LEN;
  constexpr int S_PAD = ((S + 63) / 64) * 64;
  constexpr int NUM_TILES = S_PAD / BKV;
  constexpr int WORDS_PER_TILE = BKV / 32;
  constexpr int MASK_WORDS = S_PAD / 32;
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

  constexpr bool USE_STATIC_SMEM = (BOARD_LEN == 15) || (!HAS_MASK);
  half* kSmem;
  half* vSmem;
  uint32_t* s_mBits;
  if constexpr (USE_STATIC_SMEM) {
    __shared__ __align__(16) half st_kv[2 * S_PAD * D];
    __shared__ uint32_t st_mb[HAS_MASK ? MASK_WORDS : 1];
    kSmem = st_kv;
    vSmem = st_kv + S_PAD * D;
    s_mBits = st_mb;
  } else {
    extern __shared__ __align__(16) half dyn_smem[];
    kSmem = dyn_smem;
    vSmem = dyn_smem + S_PAD * D;
    s_mBits = reinterpret_cast<uint32_t*>(dyn_smem + 2 * S_PAD * D);
  }

  if constexpr (HAS_MASK) {
    if (tid < MASK_WORDS) s_mBits[tid] = maskBits[(size_t)b * MASK_WORDS + tid];
  }

  const half* Qbase = QKV + (size_t)b * S * QKV_STRIDE + h * D;
  const half* Kbase = Qbase + C_DIM;
  const half* Vbase = Qbase + C_DIM * 2;
  const half2* ropeHead = ropeCosSin + (size_t)h * S * 16;

  #pragma unroll
  for (int i = tid; i < S * 4; i += NTHREADS) {
    int row = i >> 2, chunk = i & 3;
    cp_async16(&kSmem[(row << 5) | ((chunk ^ (row & 3)) << 3)], Kbase + (size_t)row * QKV_STRIDE + (chunk << 3));
  }
  asm volatile("cp.async.commit_group;\n");
  #pragma unroll
  for (int i = tid; i < S * 4; i += NTHREADS) {
    int row = i >> 2, chunk = i & 3;
    cp_async16(&vSmem[(row << 5) | ((chunk ^ (row & 3)) << 3)], Vbase + (size_t)row * QKV_STRIDE + (chunk << 3));
  }
  asm volatile("cp.async.commit_group;\n");
  for (int i = tid; i < (S_PAD - S) * 4; i += NTHREADS) {
    int row = S + (i >> 2), chunk = i & 3;
    int swz = (row << 5) | ((chunk ^ (row & 3)) << 3);
    *reinterpret_cast<uint4*>(&kSmem[swz]) = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&vSmem[swz]) = make_uint4(0, 0, 0, 0);
  }
  asm volatile("cp.async.wait_group 1;\n");
  __syncthreads();

  auto is_valid_pos = [&](int pos) -> bool {
    if constexpr (HAS_MASK) {
      return (pos < S) && (((s_mBits[pos >> 5] >> (pos & 31)) & 1u) != 0u);
    } else {
      return pos < S;
    }
  };

  {
    float2 kg0 = make_float2(1.0f, 1.0f), kg1 = kg0, kg2_ = kg0, kg3 = kg0;
    if constexpr (USE_QKNORM) {
      uint4 kg_u = *reinterpret_cast<const uint4*>(kGamma + q4 * 8);
      kg0  = __half22float2(*reinterpret_cast<const half2*>(&kg_u.x));
      kg1  = __half22float2(*reinterpret_cast<const half2*>(&kg_u.y));
      kg2_ = __half22float2(*reinterpret_cast<const half2*>(&kg_u.z));
      kg3  = __half22float2(*reinterpret_cast<const half2*>(&kg_u.w));
    }
    constexpr int ROW_STEP = NTHREADS >> 2;
    const int row_grp = tid >> 2;
    for (int base = 0; base < S; base += ROW_STEP) {
      int row = base + row_grp;
      bool live = (row < S);
      int r_safe = live ? row : 0;
      int swz = (r_safe << 5) | ((q4 ^ (r_safe & 3)) << 3);
      uint4 kv = *reinterpret_cast<const uint4*>(&kSmem[swz]);
      float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kv.x));
      float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kv.y));
      float2 k2 = __half22float2(*reinterpret_cast<const half2*>(&kv.z));
      float2 k3 = __half22float2(*reinterpret_cast<const half2*>(&kv.w));
      float rstd = 1.0f;
      if constexpr (USE_QKNORM) {
        float ss = k0.x*k0.x + k0.y*k0.y + k1.x*k1.x + k1.y*k1.y +
                   k2.x*k2.x + k2.y*k2.y + k3.x*k3.x + k3.y*k3.y;
        ss += __shfl_xor_sync(0xffffffff, ss, 1);
        ss += __shfl_xor_sync(0xffffffff, ss, 2);
        rstd = rsqrtf(ss * (1.0f / 32.0f) + kEps);
      }
      if (live) {
        uint4 cs_u = *reinterpret_cast<const uint4*>(ropeHead + row * 16 + q4 * 4);
        auto apply_kr = [&](float2 v, float2 g, uint32_t csu) -> uint32_t {
          float a = USE_QKNORM ? (v.x * rstd * g.x) : v.x;
          float b_ = USE_QKNORM ? (v.y * rstd * g.y) : v.y;
          float2 cs = __half22float2(*reinterpret_cast<const half2*>(&csu));
          return pack_h2(a * cs.x - b_ * cs.y, a * cs.y + b_ * cs.x);
        };
        *reinterpret_cast<uint4*>(&kSmem[swz]) = make_uint4(
          apply_kr(k0, kg0, cs_u.x), apply_kr(k1, kg1, cs_u.y),
          apply_kr(k2, kg2_, cs_u.z), apply_kr(k3, kg3, cs_u.w));
      }
    }
  }
  asm volatile("cp.async.wait_group 0;\n");
  __syncthreads();

  const float scaleLog2 = 0.17677669529663687f * 1.4426950408889634f;
  constexpr int TOTAL_QTILES = (S + 15) / 16;
  constexpr int TOTAL_PAIRS = (TOTAL_QTILES + 1) / 2;
  constexpr int PAIRS_PER_SPLIT = (TOTAL_PAIRS + Q_SPLITS - 1) / Q_SPLITS;
  constexpr int PAIRS_PER_WARP = (PAIRS_PER_SPLIT + NWARPS - 1) / NWARPS;

  float2 qg0 = make_float2(1.0f, 1.0f), qg1 = qg0, qg2_ = qg0, qg3 = qg0;
  if constexpr (USE_QKNORM) {
    uint4 qg_u = __ldg(reinterpret_cast<const uint4*>(qGamma + q4 * 8));
    qg0  = __half22float2(*reinterpret_cast<const half2*>(&qg_u.x));
    qg1  = __half22float2(*reinterpret_cast<const half2*>(&qg_u.y));
    qg2_ = __half22float2(*reinterpret_cast<const half2*>(&qg_u.z));
    qg3  = __half22float2(*reinterpret_cast<const half2*>(&qg_u.w));
  }

  #pragma unroll 1
  for (int qp = 0; qp < PAIRS_PER_WARP; qp++) {
    int pairIdx = qSplit * PAIRS_PER_SPLIT + warp + qp * NWARPS;
    int qt0 = pairIdx * 2;
    if (qt0 >= TOTAL_QTILES) continue;

    if constexpr (HAS_MASK) {
      if (s_mBits[pairIdx] == 0u) {
        auto zero_row = [&](int r) {
          if (r >= S) return;
          int global_row = b * S + r;
          if constexpr (OUT_MODE == 1) {
            *reinterpret_cast<uint4*>(O_fp16 + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = make_uint4(0, 0, 0, 0);
          } else if constexpr (OUT_MODE == 2) {
            *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(O_mx) + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = make_uint2(0, 0);
            if (q4 == 0) O_grp_scale[(size_t)h * Mp_alloc + global_row] = 0.0f;
          } else {
            uint8_t* dst = O_mx + (size_t)global_row * C_DIM + h * 32;
            #pragma unroll
            for (int nt = 0; nt < 4; nt++) *reinterpret_cast<uint16_t*>(dst + nt * 8 + q4 * 2) = 0;
            if (q4 == 0) O_swz[swz_scale_off(global_row, h, K_SB)] = 0;
          }
        };
        int base0 = qt0 * 16;
        zero_row(base0 + gr);      zero_row(base0 + gr + 8);
        zero_row(base0 + 16 + gr); zero_row(base0 + 24 + gr);
        continue;
      }
    }

    uint32_t qA[2][2][4];
    {
      auto load_q_row = [&](int r, uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
        const bool live = (r < S);
        const int r_safe = live ? r : 0;
        uint4 qv  = live ? *reinterpret_cast<const uint4*>(Qbase + (size_t)r_safe * QKV_STRIDE + q4 * 8) : make_uint4(0, 0, 0, 0);
        uint4 csu = live ? __ldg(reinterpret_cast<const uint4*>(ropeHead + r_safe * 16 + q4 * 4)) : make_uint4(0, 0, 0, 0);
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&qv.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&qv.y));
        float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&qv.z));
        float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&qv.w));
        float rstd = scaleLog2;
        if constexpr (USE_QKNORM) {
          float ss = f0.x*f0.x + f0.y*f0.y + f1.x*f1.x + f1.y*f1.y +
                     f2.x*f2.x + f2.y*f2.y + f3.x*f3.x + f3.y*f3.y;
          ss += __shfl_xor_sync(0xffffffff, ss, 1);
          ss += __shfl_xor_sync(0xffffffff, ss, 2);
          rstd = rsqrtf(ss * (1.0f / 32.0f) + qEps) * scaleLog2;
        }
        auto apply_qr = [&](float2 v, float2 g, uint32_t c) -> uint32_t {
          float a = USE_QKNORM ? (v.x * rstd * g.x) : (v.x * rstd);
          float b_ = USE_QKNORM ? (v.y * rstd * g.y) : (v.y * rstd);
          float2 cs = __half22float2(*reinterpret_cast<const half2*>(&c));
          return pack_h2(a * cs.x - b_ * cs.y, a * cs.y + b_ * cs.x);
        };
        o0 = live ? apply_qr(f0, qg0,  csu.x) : 0u;
        o1 = live ? apply_qr(f1, qg1,  csu.y) : 0u;
        o2 = live ? apply_qr(f2, qg2_, csu.z) : 0u;
        o3 = live ? apply_qr(f3, qg3,  csu.w) : 0u;
        transpose4x4_q4(o0, o1, o2, o3, q4);
      };
      #pragma unroll
      for (int qi = 0; qi < 2; qi++) {
        int qRowStart = (qt0 + qi) * 16;
        load_q_row(qRowStart + gr,     qA[qi][0][0], qA[qi][0][2], qA[qi][1][0], qA[qi][1][2]);
        load_q_row(qRowStart + gr + 8, qA[qi][0][1], qA[qi][0][3], qA[qi][1][1], qA[qi][1][3]);
      }
    }

    uint32_t oAcc[2][4][2] = {};
    float rowMax[2][2] = {{-1e30f, -1e30f}, {-1e30f, -1e30f}};
    float rowSum[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    bool isFirst = true;

    #pragma unroll 1
    for (int tile = 0; tile < NUM_TILES; tile++) {
      uint32_t anyMask = 0xFFFFFFFFu, allMask = 0xFFFFFFFFu;
      if constexpr (HAS_MASK) {
        anyMask = 0u;
        allMask = 0xFFFFFFFFu;
        #pragma unroll
        for (int wi = 0; wi < WORDS_PER_TILE; wi++) {
          uint32_t w = s_mBits[tile * WORDS_PER_TILE + wi];
          anyMask |= w;
          allMask &= w;
        }
        if (anyMask == 0u) continue;
      }
      const int kvOff = tile * BKV;
      uint32_t sH[2][NT][2];
      #pragma unroll
      for (int qi = 0; qi < 2; qi++)
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) { sH[qi][nt][0] = 0u; sH[qi][nt][1] = 0u; }

      #pragma unroll
      for (int kt = 0; kt < 2; kt++) {
        #pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
          uint32_t bf[4];
          int kr = kvOff + ntp * 16 + ((lane >> 4) & 1) * 8 + (lane & 7);
          int kc = kt * 16 + ((lane >> 3) & 1) * 8;
          ldmatrix_x4(bf[0], bf[1], bf[2], bf[3], &kSmem[swz_off32(kr, kc)]);
          mma_f16_16816(sH[0][2 * ntp],     qA[0][kt], bf);
          mma_f16_16816(sH[1][2 * ntp],     qA[1][kt], bf);
          mma_f16_16816(sH[0][2 * ntp + 1], qA[0][kt], bf + 2);
          mma_f16_16816(sH[1][2 * ntp + 1], qA[1][kt], bf + 2);
        }
      }

      #pragma unroll
      for (int qi = 0; qi < 2; qi++) {
        __half2 hmax0 = __float2half2_rn(-65504.0f), hmax1 = __float2half2_rn(-65504.0f);
        if constexpr (HAS_MASK) {
          if (allMask != 0xFFFFFFFFu) {
            #pragma unroll
            for (int nt = 0; nt < NT; nt++) {
              uint32_t w = s_mBits[tile * WORDS_PER_TILE + (nt >> 2)];
              uint32_t pair = (w >> (((nt & 3) << 3) + (q4 << 1))) & 3u;
              uint32_t keep = ((pair & 1u) ? 0x0000FFFFu : 0u) | ((pair & 2u) ? 0xFFFF0000u : 0u);
              uint32_t fill = 0xFBFFFBFFu & ~keep;
              sH[qi][nt][0] = (sH[qi][nt][0] & keep) | fill;
              sH[qi][nt][1] = (sH[qi][nt][1] & keep) | fill;
            }
          }
          #pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[qi][nt][0]));
            hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[qi][nt][1]));
          }
        } else {
          if (tile < NUM_TILES - 1) {
            #pragma unroll
            for (int nt = 0; nt < NT; nt++) {
              hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[qi][nt][0]));
              hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[qi][nt][1]));
            }
          } else {
            #pragma unroll
            for (int nt = 0; nt < NT; nt++) {
              int c0 = kvOff + nt * 8 + q4 * 2;
              uint32_t keep = ((c0 < S) ? 0x0000FFFFu : 0u) | ((c0 + 1 < S) ? 0xFFFF0000u : 0u);
              uint32_t fill = 0xFBFFFBFFu & ~keep;
              sH[qi][nt][0] = (sH[qi][nt][0] & keep) | fill;
              sH[qi][nt][1] = (sH[qi][nt][1] & keep) | fill;
              hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[qi][nt][0]));
              hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[qi][nt][1]));
            }
          }
        }
        float2 hm0f = __half22float2(hmax0), hm1f = __half22float2(hmax1);
        float m0 = fmaxf(hm0f.x, hm0f.y), m1 = fmaxf(hm1f.x, hm1f.y);
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));
        float newMax0 = isFirst ? m0 : fmaxf(rowMax[qi][0], m0);
        float newMax1 = isFirst ? m1 : fmaxf(rowMax[qi][1], m1);
        if (!isFirst) {
          float a0 = fast_exp2(rowMax[qi][0] - newMax0);
          float a1 = fast_exp2(rowMax[qi][1] - newMax1);
          rowSum[qi][0] *= a0; rowSum[qi][1] *= a1;
          __half2 a0h = __float2half2_rn(a0), a1h = __float2half2_rn(a1);
          #pragma unroll
          for (int nt = 0; nt < 4; nt++) {
            __half2 v0 = __hmul2(*reinterpret_cast<__half2*>(&oAcc[qi][nt][0]), a0h);
            __half2 v1 = __hmul2(*reinterpret_cast<__half2*>(&oAcc[qi][nt][1]), a1h);
            oAcc[qi][nt][0] = *reinterpret_cast<uint32_t*>(&v0);
            oAcc[qi][nt][1] = *reinterpret_cast<uint32_t*>(&v1);
          }
        }
        rowMax[qi][0] = newMax0; rowMax[qi][1] = newMax1;
      }
      isFirst = false;

      float sum[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
      #pragma unroll
      for (int c = 0; c < NT / 4; c++) {
        uint32_t pA[2][2][4];
        #pragma unroll
        for (int qi = 0; qi < 2; qi++) {
          float nm0 = rowMax[qi][0], nm1 = rowMax[qi][1];
          #pragma unroll
          for (int sub = 0; sub < 2; sub++) {
            int kt2 = 2 * c + sub;
            float2 f00 = __half22float2(*reinterpret_cast<__half2*>(&sH[qi][2*kt2][0]));
            float2 f01 = __half22float2(*reinterpret_cast<__half2*>(&sH[qi][2*kt2][1]));
            float2 f10 = __half22float2(*reinterpret_cast<__half2*>(&sH[qi][2*kt2+1][0]));
            float2 f11 = __half22float2(*reinterpret_cast<__half2*>(&sH[qi][2*kt2+1][1]));
            float p00 = fast_exp2(f00.x - nm0), p01 = fast_exp2(f00.y - nm0);
            float p02 = fast_exp2(f01.x - nm1), p03 = fast_exp2(f01.y - nm1);
            float p10 = fast_exp2(f10.x - nm0), p11 = fast_exp2(f10.y - nm0);
            float p12 = fast_exp2(f11.x - nm1), p13 = fast_exp2(f11.y - nm1);
            sum[qi][0] += (p00 + p01) + (p10 + p11);
            sum[qi][1] += (p02 + p03) + (p12 + p13);
            pA[qi][sub][0] = pack_h2(p00, p01);
            pA[qi][sub][1] = pack_h2(p02, p03);
            pA[qi][sub][2] = pack_h2(p10, p11);
            pA[qi][sub][3] = pack_h2(p12, p13);
          }
        }
        int vr = kvOff + c * 32 + lane;
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          uint32_t bf[4];
          ldmatrix_x4_trans(bf[0], bf[1], bf[2], bf[3], &vSmem[swz_off32(vr, nt * 8)]);
          mma_f16_16816(oAcc[0][nt], pA[0][0], bf);
          mma_f16_16816(oAcc[1][nt], pA[1][0], bf);
          mma_f16_16816(oAcc[0][nt], pA[0][1], bf + 2);
          mma_f16_16816(oAcc[1][nt], pA[1][1], bf + 2);
        }
      }
      #pragma unroll
      for (int qi = 0; qi < 2; qi++) {
        sum[qi][0] += __shfl_xor_sync(0xffffffff, sum[qi][0], 1);
        sum[qi][0] += __shfl_xor_sync(0xffffffff, sum[qi][0], 2);
        sum[qi][1] += __shfl_xor_sync(0xffffffff, sum[qi][1], 1);
        sum[qi][1] += __shfl_xor_sync(0xffffffff, sum[qi][1], 2);
        rowSum[qi][0] += sum[qi][0];
        rowSum[qi][1] += sum[qi][1];
      }
    }

    #pragma unroll
    for (int qi = 0; qi < 2; qi++) {
      int qRowStart = (qt0 + qi) * 16;
      float inv0 = (rowSum[qi][0] > 0.0f) ? (1.0f / rowSum[qi][0]) : 0.0f;
      float inv1 = (rowSum[qi][1] > 0.0f) ? (1.0f / rowSum[qi][1]) : 0.0f;
      auto write_row = [&](int r, float inv, int halfIdx) {
        if constexpr (OUT_MODE == 1) {
          bool live = (r < S) && is_valid_pos(r);
          __half2 invH = __float2half2_rn(live ? inv : 0.0f);
          __half2 h0 = __hmul2(*reinterpret_cast<__half2*>(&oAcc[qi][0][halfIdx]), invH);
          __half2 h1 = __hmul2(*reinterpret_cast<__half2*>(&oAcc[qi][1][halfIdx]), invH);
          __half2 h2 = __hmul2(*reinterpret_cast<__half2*>(&oAcc[qi][2][halfIdx]), invH);
          __half2 h3 = __hmul2(*reinterpret_cast<__half2*>(&oAcc[qi][3][halfIdx]), invH);
          uint32_t u0 = *reinterpret_cast<uint32_t*>(&h0), u1 = *reinterpret_cast<uint32_t*>(&h1),
                   u2 = *reinterpret_cast<uint32_t*>(&h2), u3 = *reinterpret_cast<uint32_t*>(&h3);
          transpose4x4_q4(u0, u1, u2, u3, q4);
          if (r < S) {
            int global_row = b * S + r;
            *reinterpret_cast<uint4*>(O_fp16 + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = make_uint4(u0, u1, u2, u3);
          }
        } else if constexpr (OUT_MODE == 2) {
          bool live = (r < S) && is_valid_pos(r);
          __half2 invH = __float2half2_rn(live ? inv : 0.0f);
          __half2 h0 = __hmul2(*reinterpret_cast<__half2*>(&oAcc[qi][0][halfIdx]), invH);
          __half2 h1 = __hmul2(*reinterpret_cast<__half2*>(&oAcc[qi][1][halfIdx]), invH);
          __half2 h2 = __hmul2(*reinterpret_cast<__half2*>(&oAcc[qi][2][halfIdx]), invH);
          __half2 h3 = __hmul2(*reinterpret_cast<__half2*>(&oAcc[qi][3][halfIdx]), invH);
          __half2 hmx = __hmax2(__hmax2(__habs2(h0), __habs2(h1)), __hmax2(__habs2(h2), __habs2(h3)));
          float2 mf = __half22float2(hmx);
          float amax = fmaxf(mf.x, mf.y);
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
          float sc = live ? (fmaxf(amax, 1e-12f) * (1.0f / 127.0f)) : 0.0f;
          float inv_s = live ? (127.0f / fmaxf(amax, 1e-12f)) : 0.0f;
          float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2), f3 = __half22float2(h3);
          uint32_t u0 = pack_s8x4_ptx(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
          uint32_t u1 = pack_s8x4_ptx(f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s);
          uint32_t b0 = u0 & 0xFFFFu, b1 = u0 >> 16, b2 = u1 & 0xFFFFu, b3 = u1 >> 16;
          transpose4x4_q4(b0, b1, b2, b3, q4);
          uint2 out8;
          asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.x) : "r"(b0), "r"(b1));
          asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.y) : "r"(b2), "r"(b3));
          if (r < S) {
            int global_row = b * S + r;
            *reinterpret_cast<uint2*>(reinterpret_cast<int8_t*>(O_mx) + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = out8;
            if (q4 == 0) O_grp_scale[(size_t)h * Mp_alloc + global_row] = sc;
          }
        } else {
          // v6.3 RAW_EP + 4-SHFL coalesced 64-bit uint2 MXFP8 writes!
          bool live = (r < S) && is_valid_pos(r);
          __half2 h0 = *reinterpret_cast<__half2*>(&oAcc[qi][0][halfIdx]);
          __half2 h1 = *reinterpret_cast<__half2*>(&oAcc[qi][1][halfIdx]);
          __half2 h2 = *reinterpret_cast<__half2*>(&oAcc[qi][2][halfIdx]);
          __half2 h3 = *reinterpret_cast<__half2*>(&oAcc[qi][3][halfIdx]);
          __half2 hmx = __hmax2(__hmax2(__habs2(h0), __habs2(h1)), __hmax2(__habs2(h2), __habs2(h3)));
          float2 mf = __half22float2(hmx);
          float amax = fmaxf(mf.x, mf.y);
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
          float inv_s = 0.0f;
          uint8_t e8 = live ? amax_to_e8m0(amax * inv, inv_s) : 0;
          float sc_raw = live ? (inv * inv_s) : 0.0f;
          float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2), f3 = __half22float2(h3);
          uint32_t b0 = live ? float2_to_fp8x2(f0.x * sc_raw, f0.y * sc_raw) : 0u;
          uint32_t b1 = live ? float2_to_fp8x2(f1.x * sc_raw, f1.y * sc_raw) : 0u;
          uint32_t b2 = live ? float2_to_fp8x2(f2.x * sc_raw, f2.y * sc_raw) : 0u;
          uint32_t b3 = live ? float2_to_fp8x2(f3.x * sc_raw, f3.y * sc_raw) : 0u;
          transpose4x4_q4(b0, b1, b2, b3, q4);
          uint2 out8;
          asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.x) : "r"(b0), "r"(b1));
          asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.y) : "r"(b2), "r"(b3));
          if (r < S) {
            int global_row = b * S + r;
            *reinterpret_cast<uint2*>(O_mx + (size_t)global_row * C_DIM + h * 32 + q4 * 8) = out8;
            if (q4 == 0) O_swz[swz_scale_off(global_row, h, K_SB)] = e8;
          }
        }
      };
      write_row(qRowStart + gr, inv0, 0);
      write_row(qRowStart + gr + 8, inv1, 1);
    }
  }
}

// ============================================================================
// Trunk Kernel 2B: MEGA-FUSED V3 FP8 E4M3 Attention (24.8 KB SMEM -> 4 CTAs/SM!)
// ============================================================================
template<int H_DIM, bool USE_QKNORM, bool HAS_MASK, int Q_SPLITS, int NWARPS, int MIN_BLKS>
__global__ void __launch_bounds__(NWARPS * 32, MIN_BLKS)
megaFusedAttnV3Fp8Kernel(
  const half* __restrict__ QKV,
  const half* __restrict__ qGamma,
  const half* __restrict__ kGamma,
  const half2* __restrict__ ropeCosSin,
  const uint32_t* __restrict__ maskBits,
  uint8_t* __restrict__ O_mx,
  uint8_t* __restrict__ O_swz,
  float qEps, float kEps
) {
  constexpr int C_DIM = H_DIM * 32;
  constexpr int QKV_STRIDE = C_DIM * 3;
  constexpr int K_SB = C_DIM / 128;
  constexpr int S = 225;
  constexpr int BKV = 64;
  constexpr int NUM_TILES = 4;
  constexpr int D = 32;
  constexpr int NT = 8;
  constexpr int NTHREADS = NWARPS * 32;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int q4 = lane & 3;

  const int qSplit = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;

  __shared__ __align__(16) uint8_t smem_raw[24640];
  __shared__ float smem_vScale[32];
  __shared__ float smem_kMax[NWARPS];
  __shared__ uint32_t s_mBits[8];

  if constexpr (HAS_MASK) {
    if (tid < 8) s_mBits[tid] = maskBits[(size_t)b * 8 + tid];
  }

  uint32_t* kSmem_u32 = reinterpret_cast<uint32_t*>(smem_raw);
  uint32_t* vSmem_u32 = reinterpret_cast<uint32_t*>(smem_raw + 8192);
  half*     kvStage   = reinterpret_cast<half*>(smem_raw + 10240);

  const half* Qbase = QKV + (size_t)b * S * QKV_STRIDE + h * D;
  const half* Kbase = Qbase + C_DIM;
  const half* Vbase = Qbase + C_DIM * 2;
  const half2* ropeHead = ropeCosSin + (size_t)h * S * 16;

  #pragma unroll
  for (int i = tid; i < S * 4; i += NTHREADS) {
    int row = i >> 2;
    int d0 = (i & 3) << 3;
    cp_async16(&kvStage[row * 32 + d0], Kbase + (size_t)row * QKV_STRIDE + d0);
  }
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
  __syncthreads();

  auto is_valid_pos = [&](int pos) -> bool {
    if constexpr (HAS_MASK) {
      return (pos < S) && (((s_mBits[pos >> 5] >> (pos & 31)) & 1u) != 0u);
    } else {
      return pos < S;
    }
  };

  float local_kmax = 0.0f;
  {
    float2 kg0 = make_float2(1.0f, 1.0f), kg1 = kg0, kg2_ = kg0, kg3 = kg0;
    if constexpr (USE_QKNORM) {
      const half2* kg2 = reinterpret_cast<const half2*>(kGamma);
      kg0  = __half22float2(kg2[2 * q4]);
      kg1  = __half22float2(kg2[2 * q4 + 1]);
      kg2_ = __half22float2(kg2[8 + 2 * q4]);
      kg3  = __half22float2(kg2[8 + 2 * q4 + 1]);
    }
    constexpr int ROW_STEP = NTHREADS >> 2;
    const int row_grp = tid >> 2;
    for (int base = 0; base < S; base += ROW_STEP) {
      int row = base + row_grp;
      bool live = (row < S);
      int r_safe = live ? row : 0;
      uint2 v01 = *reinterpret_cast<const uint2*>(&kvStage[r_safe * 32 + 4 * q4]);
      uint2 v23 = *reinterpret_cast<const uint2*>(&kvStage[r_safe * 32 + 16 + 4 * q4]);
      float2 k0 = __half22float2(*reinterpret_cast<half2*>(&v01.x));
      float2 k1 = __half22float2(*reinterpret_cast<half2*>(&v01.y));
      float2 k2 = __half22float2(*reinterpret_cast<half2*>(&v23.x));
      float2 k3 = __half22float2(*reinterpret_cast<half2*>(&v23.y));
      float rstd = 1.0f;
      if constexpr (USE_QKNORM) {
        float ss = k0.x*k0.x + k0.y*k0.y + k1.x*k1.x + k1.y*k1.y +
                   k2.x*k2.x + k2.y*k2.y + k3.x*k3.x + k3.y*k3.y;
        ss += __shfl_xor_sync(0xffffffff, ss, 1);
        ss += __shfl_xor_sync(0xffffffff, ss, 2);
        rstd = rsqrtf(ss * (1.0f / 32.0f) + kEps);
      }
      if (live) {
        const half2* rcs = ropeHead + row * 16;
        auto rot = [&](float2 v, float2 g, half2 cs_h, float& mx) -> uint32_t {
          float a = USE_QKNORM ? (v.x * rstd * g.x) : v.x;
          float b_ = USE_QKNORM ? (v.y * rstd * g.y) : v.y;
          float2 cs = __half22float2(cs_h);
          float rx = a * cs.x - b_ * cs.y;
          float ry = a * cs.y + b_ * cs.x;
          mx = fmaxf(mx, fmaxf(fabsf(rx), fabsf(ry)));
          return pack_h2(rx, ry);
        };
        uint2 o01, o23;
        o01.x = rot(k0, kg0,  rcs[2 * q4],     local_kmax);
        o01.y = rot(k1, kg1,  rcs[2 * q4 + 1], local_kmax);
        o23.x = rot(k2, kg2_, rcs[8 + 2 * q4], local_kmax);
        o23.y = rot(k3, kg3,  rcs[9 + 2 * q4], local_kmax);
        *reinterpret_cast<uint2*>(&kvStage[row * 32 + 4 * q4])      = o01;
        *reinterpret_cast<uint2*>(&kvStage[row * 32 + 16 + 4 * q4]) = o23;
      }
    }
  }
  local_kmax = fmaxf(local_kmax, __shfl_xor_sync(0xffffffff, local_kmax, 16));
  local_kmax = fmaxf(local_kmax, __shfl_xor_sync(0xffffffff, local_kmax, 8));
  local_kmax = fmaxf(local_kmax, __shfl_xor_sync(0xffffffff, local_kmax, 4));
  local_kmax = fmaxf(local_kmax, __shfl_xor_sync(0xffffffff, local_kmax, 2));
  local_kmax = fmaxf(local_kmax, __shfl_xor_sync(0xffffffff, local_kmax, 1));
  if (lane == 0) smem_kMax[warp] = local_kmax;
  __syncthreads();

  float kAmax = smem_kMax[0];
  #pragma unroll
  for (int w = 1; w < NWARPS; w++) kAmax = fmaxf(kAmax, smem_kMax[w]);
  const float kScale = fmaxf(kAmax, 1e-6f) * (1.0f / 32.0f);
  const float invKScale = 1.0f / kScale;

  for (int idx = tid; idx < 256 * 8; idx += NTHREADS) {
    int row = idx >> 3;
    int col_u32 = idx & 7;
    uint32_t packed = 0u;
    if (row < S) {
      uint2 v = *reinterpret_cast<const uint2*>(&kvStage[row * 32 + col_u32 * 4]);
      float2 f0 = __half22float2(*reinterpret_cast<half2*>(&v.x));
      float2 f1 = __half22float2(*reinterpret_cast<half2*>(&v.y));
      uint16_t e0 = float2_to_fp8x2(f0.x * invKScale, f0.y * invKScale);
      uint16_t e1 = float2_to_fp8x2(f1.x * invKScale, f1.y * invKScale);
      packed = uint32_t(e0) | (uint32_t(e1) << 16);
    }
    kSmem_u32[(row << 3) | (col_u32 ^ (row & 7))] = packed;
  }
  __syncthreads();

  #pragma unroll
  for (int i = tid; i < S * 4; i += NTHREADS) {
    int row = i >> 2;
    int d0 = (i & 3) << 3;
    cp_async16(&kvStage[row * 32 + d0], Vbase + (size_t)row * QKV_STRIDE + d0);
  }
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
  __syncthreads();

  {
    float vmx = 0.0f;
    for (int row = warp; row < S; row += NWARPS)
      vmx = fmaxf(vmx, fabsf(__half2float(kvStage[row * 32 + lane])));
    float* vmx_part = reinterpret_cast<float*>(smem_raw + 8192);
    vmx_part[warp * 32 + lane] = vmx;
    __syncthreads();
    if (warp == 0) {
      float m = vmx_part[lane];
      #pragma unroll
      for (int w = 1; w < NWARPS; w++) m = fmaxf(m, vmx_part[w * 32 + lane]);
      smem_vScale[lane] = fmaxf(m, 1e-6f) * (1.0f / 16.0f);
    }
  }
  __syncthreads();

  auto pack_v_blocks = [&](int bStart, int bEnd) {
    int total = (bEnd - bStart) * 256;
    for (int idx = tid; idx < total; idx += NTHREADS) {
      int kb_idx = bStart + (idx >> 8);
      int d = idx & 31;
      int u32_k = (idx >> 5) & 7;
      int half_blk = u32_k >> 2;
      int q4_v = u32_k & 3;
      int rA = kb_idx * 32 + half_blk * 16 + 2 * q4_v;
      float invVs = 1.0f / smem_vScale[d];
      float f0 = (rA     < S) ? __half2float(kvStage[(rA)     * 32 + d]) * invVs : 0.0f;
      float f1 = (rA + 1 < S) ? __half2float(kvStage[(rA + 1) * 32 + d]) * invVs : 0.0f;
      float f2 = (rA + 8 < S) ? __half2float(kvStage[(rA + 8) * 32 + d]) * invVs : 0.0f;
      float f3 = (rA + 9 < S) ? __half2float(kvStage[(rA + 9) * 32 + d]) * invVs : 0.0f;
      uint16_t e0 = float2_to_fp8x2(f0, f1);
      uint16_t e1 = float2_to_fp8x2(f2, f3);
      vSmem_u32[(kb_idx * 32 + d) * 8 + (u32_k ^ (d & 7))] = uint32_t(e0) | (uint32_t(e1) << 16);
    }
  };
  pack_v_blocks(0, 2);
  __syncthreads();
  pack_v_blocks(2, 6);
  __syncthreads();
  pack_v_blocks(6, 8);
  __syncthreads();

  const float baseScaleLog2 = kScale * (0.17677669529663687f * 1.4426950408889634f);
  constexpr int TOTAL_QTILES = 15;
  constexpr int QTILES_PER_SPLIT = (TOTAL_QTILES + Q_SPLITS - 1) / Q_SPLITS;
  constexpr int QTILES_PER_WARP = (QTILES_PER_SPLIT + NWARPS - 1) / NWARPS;

  #pragma unroll 1
  for (int qt = 0; qt < QTILES_PER_WARP; qt++) {
    int qTileIdx = qSplit * QTILES_PER_SPLIT + warp + qt * NWARPS;
    if (qTileIdx >= TOTAL_QTILES) continue;
    int qRowStart = qTileIdx * 16;

    if constexpr (HAS_MASK) {
      uint32_t qMask16 = (s_mBits[qTileIdx >> 1] >> ((qTileIdx & 1) << 4)) & 0xFFFFu;
      if (qMask16 == 0u) {
        auto zero_row = [&](int r) {
          if (r >= S) return;
          int global_row = b * S + r;
          uint8_t* dst = O_mx + (size_t)global_row * C_DIM + h * 32;
          #pragma unroll
          for (int nt = 0; nt < 4; nt++)
            *reinterpret_cast<uint16_t*>(dst + nt * 8 + q4 * 2) = 0;
          if (q4 == 0) O_swz[swz_scale_off(global_row, h, K_SB)] = 0;
        };
        zero_row(qRowStart + gr);
        zero_row(qRowStart + gr + 8);
        continue;
      }
    }

    uint32_t qA[4];
    float scaleLog2_0, scaleLog2_1;
    {
      float2 qg0 = make_float2(1.0f, 1.0f), qg1 = qg0, qg2_ = qg0, qg3 = qg0;
      if constexpr (USE_QKNORM) {
        const half2* qg2 = reinterpret_cast<const half2*>(qGamma);
        qg0  = __half22float2(qg2[2 * q4]);
        qg1  = __half22float2(qg2[2 * q4 + 1]);
        qg2_ = __half22float2(qg2[8 + 2 * q4]);
        qg3  = __half22float2(qg2[8 + 2 * q4 + 1]);
      }
      const int r0 = qRowStart + gr;
      const int r1 = r0 + 8;
      const bool v0 = (r0 < S), v1 = (r1 < S);
      const half* p0 = Qbase + (size_t)(v0 ? r0 : 0) * QKV_STRIDE;
      const half* p1 = Qbase + (size_t)(v1 ? r1 : 0) * QKV_STRIDE;
      uint2 u0a = v0 ? *reinterpret_cast<const uint2*>(p0 + 4 * q4)      : make_uint2(0, 0);
      uint2 u0b = v0 ? *reinterpret_cast<const uint2*>(p0 + 16 + 4 * q4) : make_uint2(0, 0);
      uint2 u1a = v1 ? *reinterpret_cast<const uint2*>(p1 + 4 * q4)      : make_uint2(0, 0);
      uint2 u1b = v1 ? *reinterpret_cast<const uint2*>(p1 + 16 + 4 * q4) : make_uint2(0, 0);

      float2 f00 = __half22float2(*reinterpret_cast<half2*>(&u0a.x));
      float2 f01 = __half22float2(*reinterpret_cast<half2*>(&u0a.y));
      float2 f02 = __half22float2(*reinterpret_cast<half2*>(&u0b.x));
      float2 f03 = __half22float2(*reinterpret_cast<half2*>(&u0b.y));
      float2 f10 = __half22float2(*reinterpret_cast<half2*>(&u1a.x));
      float2 f11 = __half22float2(*reinterpret_cast<half2*>(&u1a.y));
      float2 f12 = __half22float2(*reinterpret_cast<half2*>(&u1b.x));
      float2 f13 = __half22float2(*reinterpret_cast<half2*>(&u1b.y));

      float rstd0 = 1.0f, rstd1 = 1.0f;
      if constexpr (USE_QKNORM) {
        float ss0 = f00.x*f00.x + f00.y*f00.y + f01.x*f01.x + f01.y*f01.y +
                    f02.x*f02.x + f02.y*f02.y + f03.x*f03.x + f03.y*f03.y;
        ss0 += __shfl_xor_sync(0xffffffff, ss0, 1);
        ss0 += __shfl_xor_sync(0xffffffff, ss0, 2);
        rstd0 = rsqrtf(ss0 * (1.0f / 32.0f) + qEps);

        float ss1 = f10.x*f10.x + f10.y*f10.y + f11.x*f11.x + f11.y*f11.y +
                    f12.x*f12.x + f12.y*f12.y + f13.x*f13.x + f13.y*f13.y;
        ss1 += __shfl_xor_sync(0xffffffff, ss1, 1);
        ss1 += __shfl_xor_sync(0xffffffff, ss1, 2);
        rstd1 = rsqrtf(ss1 * (1.0f / 32.0f) + qEps);
      }

      auto qrot = [](float2 v, float rstd, float2 g, half2 cs_h) -> float2 {
        float a = USE_QKNORM ? (v.x * rstd * g.x) : v.x;
        float b_ = USE_QKNORM ? (v.y * rstd * g.y) : v.y;
        float2 cs = __half22float2(cs_h);
        return make_float2(a * cs.x - b_ * cs.y, a * cs.y + b_ * cs.x);
      };
      const half2* rcs0 = ropeCosSin + ((size_t)h * S + (v0 ? r0 : 0)) * 16;
      const half2* rcs1 = ropeCosSin + ((size_t)h * S + (v1 ? r1 : 0)) * 16;
      float2 q00 = qrot(f00, rstd0, qg0,  rcs0[2 * q4]);
      float2 q01 = qrot(f01, rstd0, qg1,  rcs0[2 * q4 + 1]);
      float2 q02 = qrot(f02, rstd0, qg2_, rcs0[8 + 2 * q4]);
      float2 q03 = qrot(f03, rstd0, qg3,  rcs0[9 + 2 * q4]);
      float mx0 = fmaxf(fmaxf(fmaxf(fabsf(q00.x), fabsf(q00.y)), fmaxf(fabsf(q01.x), fabsf(q01.y))),
                        fmaxf(fmaxf(fabsf(q02.x), fabsf(q02.y)), fmaxf(fabsf(q03.x), fabsf(q03.y))));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1));
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
      float qScale0 = fmaxf(mx0, 1e-6f) * (1.0f / 32.0f);
      float invQ0 = v0 ? (1.0f / qScale0) : 0.0f;
      scaleLog2_0 = qScale0 * baseScaleLog2;
      qA[0] = uint32_t(float2_to_fp8x2(q00.x * invQ0, q00.y * invQ0)) | (uint32_t(float2_to_fp8x2(q01.x * invQ0, q01.y * invQ0)) << 16);
      qA[2] = uint32_t(float2_to_fp8x2(q02.x * invQ0, q02.y * invQ0)) | (uint32_t(float2_to_fp8x2(q03.x * invQ0, q03.y * invQ0)) << 16);

      float2 q10 = qrot(f10, rstd1, qg0,  rcs1[2 * q4]);
      float2 q11 = qrot(f11, rstd1, qg1,  rcs1[2 * q4 + 1]);
      float2 q12 = qrot(f12, rstd1, qg2_, rcs1[8 + 2 * q4]);
      float2 q13 = qrot(f13, rstd1, qg3,  rcs1[9 + 2 * q4]);
      float mx1 = fmaxf(fmaxf(fmaxf(fabsf(q10.x), fabsf(q10.y)), fmaxf(fabsf(q11.x), fabsf(q11.y))),
                        fmaxf(fmaxf(fabsf(q12.x), fabsf(q12.y)), fmaxf(fabsf(q13.x), fabsf(q13.y))));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
      float qScale1 = fmaxf(mx1, 1e-6f) * (1.0f / 32.0f);
      float invQ1 = v1 ? (1.0f / qScale1) : 0.0f;
      scaleLog2_1 = qScale1 * baseScaleLog2;
      qA[1] = uint32_t(float2_to_fp8x2(q10.x * invQ1, q10.y * invQ1)) | (uint32_t(float2_to_fp8x2(q11.x * invQ1, q11.y * invQ1)) << 16);
      qA[3] = uint32_t(float2_to_fp8x2(q12.x * invQ1, q12.y * invQ1)) | (uint32_t(float2_to_fp8x2(q13.x * invQ1, q13.y * invQ1)) << 16);
    }

    uint32_t oAccH[4][2] = {{0,0},{0,0},{0,0},{0,0}};
    float rowMax0 = -1e30f, rowMax1 = -1e30f;
    float rowSum0 = 0.0f, rowSum1 = 0.0f;
    bool isFirst = true;

    #pragma unroll 1
    for (int tile = 0; tile < NUM_TILES; tile++) {
      uint32_t mLo = 0xFFFFFFFFu, mHi = 0xFFFFFFFFu;
      if constexpr (HAS_MASK) {
        mLo = s_mBits[tile * 2];
        mHi = s_mBits[tile * 2 + 1];
        if ((mLo | mHi) == 0u) continue;
      }
      const int kvOff = tile * BKV;
      uint32_t sH[NT][2];
      #pragma unroll
      for (int nt = 0; nt < NT; nt++) {
        sH[nt][0] = 0u; sH[nt][1] = 0u;
        int kr = kvOff + nt * 8 + gr;
        uint32_t b_frag[2];
        b_frag[0] = kSmem_u32[(kr << 3) | (q4 ^ gr)];
        b_frag[1] = kSmem_u32[(kr << 3) | ((4 + q4) ^ gr)];
        mma_fp8_f16_16832(sH[nt], qA, b_frag);
      }

      const bool needMask = HAS_MASK ? ((mLo & mHi) != 0xFFFFFFFFu) : (tile == NUM_TILES - 1);
      __half2 hmax0 = __float2half2_rn(-65504.0f);
      __half2 hmax1 = __float2half2_rn(-65504.0f);
      if (needMask) {
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          uint32_t keep;
          if constexpr (HAS_MASK) {
            uint32_t w = (nt < 4) ? mLo : mHi;
            uint32_t pair = (w >> (((nt & 3) << 3) + (q4 << 1))) & 3u;
            keep = ((pair & 1u) ? 0x0000FFFFu : 0u) | ((pair & 2u) ? 0xFFFF0000u : 0u);
          } else {
            int c0 = kvOff + nt * 8 + q4 * 2;
            keep = ((c0 < S) ? 0x0000FFFFu : 0u) | ((c0 + 1 < S) ? 0xFFFF0000u : 0u);
          }
          uint32_t fill = 0xFBFFFBFFu & ~keep;
          sH[nt][0] = (sH[nt][0] & keep) | fill;
          sH[nt][1] = (sH[nt][1] & keep) | fill;
        }
      }
      #pragma unroll
      for (int nt = 0; nt < NT; nt++) {
        hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[nt][0]));
        hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[nt][1]));
      }
      float2 hm0f = __half22float2(hmax0);
      float2 hm1f = __half22float2(hmax1);
      float m0 = fmaxf(hm0f.x, hm0f.y) * scaleLog2_0;
      float m1 = fmaxf(hm1f.x, hm1f.y) * scaleLog2_1;
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));

      float newMax0 = isFirst ? m0 : fmaxf(rowMax0, m0);
      float newMax1 = isFirst ? m1 : fmaxf(rowMax1, m1);
      if (!isFirst) {
        float alpha0 = fast_exp2(rowMax0 - newMax0);
        float alpha1 = fast_exp2(rowMax1 - newMax1);
        rowSum0 *= alpha0; rowSum1 *= alpha1;
        __half2 a0h = __float2half2_rn(alpha0);
        __half2 a1h = __float2half2_rn(alpha1);
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          __half2 v0 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[nt][0]), a0h);
          __half2 v1 = __hmul2(*reinterpret_cast<__half2*>(&oAccH[nt][1]), a1h);
          oAccH[nt][0] = *reinterpret_cast<uint32_t*>(&v0);
          oAccH[nt][1] = *reinterpret_cast<uint32_t*>(&v1);
        }
      }
      isFirst = false;
      rowMax0 = newMax0; rowMax1 = newMax1;

      float sum0 = 0.0f, sum1 = 0.0f;
      #pragma unroll
      for (int kt = 0; kt < 2; kt++) {
        float2 f00 = __half22float2(*reinterpret_cast<__half2*>(&sH[4*kt+0][0]));
        float2 f01 = __half22float2(*reinterpret_cast<__half2*>(&sH[4*kt+0][1]));
        float2 f10 = __half22float2(*reinterpret_cast<__half2*>(&sH[4*kt+1][0]));
        float2 f11 = __half22float2(*reinterpret_cast<__half2*>(&sH[4*kt+1][1]));
        float2 f20 = __half22float2(*reinterpret_cast<__half2*>(&sH[4*kt+2][0]));
        float2 f21 = __half22float2(*reinterpret_cast<__half2*>(&sH[4*kt+2][1]));
        float2 f30 = __half22float2(*reinterpret_cast<__half2*>(&sH[4*kt+3][0]));
        float2 f31 = __half22float2(*reinterpret_cast<__half2*>(&sH[4*kt+3][1]));
        float p00 = fast_exp2(fmaf(f00.x, scaleLog2_0, -newMax0)), p01 = fast_exp2(fmaf(f00.y, scaleLog2_0, -newMax0));
        float p02 = fast_exp2(fmaf(f01.x, scaleLog2_1, -newMax1)), p03 = fast_exp2(fmaf(f01.y, scaleLog2_1, -newMax1));
        float p10 = fast_exp2(fmaf(f10.x, scaleLog2_0, -newMax0)), p11 = fast_exp2(fmaf(f10.y, scaleLog2_0, -newMax0));
        float p12 = fast_exp2(fmaf(f11.x, scaleLog2_1, -newMax1)), p13 = fast_exp2(fmaf(f11.y, scaleLog2_1, -newMax1));
        float p20 = fast_exp2(fmaf(f20.x, scaleLog2_0, -newMax0)), p21 = fast_exp2(fmaf(f20.y, scaleLog2_0, -newMax0));
        float p22 = fast_exp2(fmaf(f21.x, scaleLog2_1, -newMax1)), p23 = fast_exp2(fmaf(f21.y, scaleLog2_1, -newMax1));
        float p30 = fast_exp2(fmaf(f30.x, scaleLog2_0, -newMax0)), p31 = fast_exp2(fmaf(f30.y, scaleLog2_0, -newMax0));
        float p32 = fast_exp2(fmaf(f31.x, scaleLog2_1, -newMax1)), p33 = fast_exp2(fmaf(f31.y, scaleLog2_1, -newMax1));
        if (needMask) {
          if constexpr (HAS_MASK) {
            uint32_t w = ((kt == 0) ? mLo : mHi) >> (q4 << 1);
            if (!(w & (1u << 0)))  { p00 = 0.0f; p02 = 0.0f; }
            if (!(w & (1u << 1)))  { p01 = 0.0f; p03 = 0.0f; }
            if (!(w & (1u << 8)))  { p10 = 0.0f; p12 = 0.0f; }
            if (!(w & (1u << 9)))  { p11 = 0.0f; p13 = 0.0f; }
            if (!(w & (1u << 16))) { p20 = 0.0f; p22 = 0.0f; }
            if (!(w & (1u << 17))) { p21 = 0.0f; p23 = 0.0f; }
            if (!(w & (1u << 24))) { p30 = 0.0f; p32 = 0.0f; }
            if (!(w & (1u << 25))) { p31 = 0.0f; p33 = 0.0f; }
          } else {
            int c0 = kvOff + (4*kt) * 8 + q4 * 2;
            if (c0      >= S) { p00 = 0; p02 = 0; } if (c0 + 1  >= S) { p01 = 0; p03 = 0; }
            if (c0 + 8  >= S) { p10 = 0; p12 = 0; } if (c0 + 9  >= S) { p11 = 0; p13 = 0; }
            if (c0 + 16 >= S) { p20 = 0; p22 = 0; } if (c0 + 17 >= S) { p21 = 0; p23 = 0; }
            if (c0 + 24 >= S) { p30 = 0; p32 = 0; } if (c0 + 25 >= S) { p31 = 0; p33 = 0; }
          }
        }
        sum0 += (p00 + p01) + (p10 + p11) + (p20 + p21) + (p30 + p31);
        sum1 += (p02 + p03) + (p12 + p13) + (p22 + p23) + (p32 + p33);
        uint32_t pA[4];
        pA[0] = uint32_t(float2_to_fp8x2(p00*16.f, p01*16.f)) | (uint32_t(float2_to_fp8x2(p10*16.f, p11*16.f)) << 16);
        pA[1] = uint32_t(float2_to_fp8x2(p02*16.f, p03*16.f)) | (uint32_t(float2_to_fp8x2(p12*16.f, p13*16.f)) << 16);
        pA[2] = uint32_t(float2_to_fp8x2(p20*16.f, p21*16.f)) | (uint32_t(float2_to_fp8x2(p30*16.f, p31*16.f)) << 16);
        pA[3] = uint32_t(float2_to_fp8x2(p22*16.f, p23*16.f)) | (uint32_t(float2_to_fp8x2(p32*16.f, p33*16.f)) << 16);

        int kb_idx = tile * 2 + kt;
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          int d_idx = nt * 8 + gr;
          uint32_t b_frag[2];
          b_frag[0] = vSmem_u32[(kb_idx * 32 + d_idx) * 8 + (q4 ^ (d_idx & 7))];
          b_frag[1] = vSmem_u32[(kb_idx * 32 + d_idx) * 8 + ((4 + q4) ^ (d_idx & 7))];
          mma_fp8_f16_16832(oAccH[nt], pA, b_frag);
        }
      }
      sum0 += __shfl_xor_sync(0xffffffff, sum0, 1);
      sum0 += __shfl_xor_sync(0xffffffff, sum0, 2);
      sum1 += __shfl_xor_sync(0xffffffff, sum1, 1);
      sum1 += __shfl_xor_sync(0xffffffff, sum1, 2);
      rowSum0 += sum0; rowSum1 += sum1;
    }

    float inv0 = (rowSum0 > 0.0f) ? ((1.0f / 16.0f) / rowSum0) : 0.0f;
    float inv1 = (rowSum1 > 0.0f) ? ((1.0f / 16.0f) / rowSum1) : 0.0f;
    int r0 = qRowStart + gr;
    int r1 = r0 + 8;

    auto write_row = [&](int r, float inv, int halfIdx) {
      if (r >= S) return;
      bool live = is_valid_pos(r);
      float o[8];
      float amax = 0.0f;
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        float2 v = __half22float2(*reinterpret_cast<__half2*>(&oAccH[nt][halfIdx]));
        o[2*nt]   = live ? (v.x * inv * smem_vScale[nt * 8 + q4 * 2])     : 0.0f;
        o[2*nt+1] = live ? (v.y * inv * smem_vScale[nt * 8 + q4 * 2 + 1]) : 0.0f;
        amax = fmaxf(amax, fmaxf(fabsf(o[2*nt]), fabsf(o[2*nt+1])));
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
      float inv_s = 0.0f;
      uint8_t e8 = live ? amax_to_e8m0(amax, inv_s) : 0;
      int global_row = b * S + r;
      uint8_t* dst = O_mx + (size_t)global_row * C_DIM + h * 32;
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        int d0 = nt * 8 + q4 * 2;
        *reinterpret_cast<uint16_t*>(dst + d0) = live ? float2_to_fp8x2(o[2*nt] * inv_s, o[2*nt+1] * inv_s) : 0;
      }
      if (q4 == 0) O_swz[swz_scale_off(global_row, h, K_SB)] = e8;
    };
    write_row(r0, inv0, 0);
    write_row(r1, inv1, 1);
  }
}

// ============================================================================
// Trunk Kernel 3A: SM 8.9 / SM 12.0 Parameterized Static FUSED INT8 GEMM (+Res)
// Compile-time N_DIM + S2/S3-1bar cp.async pipeline + __ldg(float2) weight scales +
// warp-safe 4-SHFL Zero-SMEM epilogue (with pre-issued residual LDG!) / XOR-swizzled SMEM epilogue!
// ============================================================================
template<int K_DIM, int N_DIM, bool ADD_RES, int BM, int BN, int WM_W, int WN_W, bool SWIZZLE, int MB, int STAGES, bool SHFL_EP, bool PREF_AB = false>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MB)
fusedInt8GemmTileKernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  int M
) {
  constexpr int NTH = WM_W * WN_W * 32;
  constexpr int WM = BM / WM_W;
  constexpr int WN = BN / WN_W;
  constexpr int MR = WM / 16;
  constexpr int NT = WN / 8;

  __shared__ __align__(16) union {
    struct {
      int8_t a[STAGES][BM * 64];
      int8_t w[STAGES][BN * 64];
    } main;
    half ep[SHFL_EP ? 1 : (BM * BN)];
  } smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int q4 = lane & 3;
  const int wm = (WN_W == 2) ? (warp >> 1) : ((WN_W == 4) ? (warp >> 2) : (warp / WN_W));
  const int wn = (WN_W == 2) ? (warp & 1)  : ((WN_W == 4) ? (warp & 3)  : (warp % WN_W));

  int mTile, nTile;
  if constexpr (SWIZZLE) {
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
  } else {
    mTile = blockIdx.x;
    nTile = blockIdx.y;
  }
  const int mBase = mTile * BM;
  const int nBase = nTile * BN;

  constexpr int A_VEC = (BM * 64) / 16;
  constexpr int W_VEC = (BN * 64) / 16;
  constexpr int A_FULL = A_VEC / NTH, A_REM = A_VEC % NTH;
  constexpr int W_FULL = W_VEC / NTH, W_REM = W_VEC % NTH;
  auto load_stage = [&](int stage, int kStage) {
    const int kOff = kStage * 64;
    if constexpr (A_VEC == 512 && W_VEC == 512 && NTH == 256) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 256, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ (r & 3)) << 4);
        cp_async16(&smem.main.a[stage][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
        cp_async16(&smem.main.w[stage][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (A_VEC == 384 && W_VEC == 512 && NTH == 192) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 192, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ (r & 3)) << 4);
        cp_async16(&smem.main.a[stage][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
        cp_async16(&smem.main.w[stage][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
      if (tid < 128) {
        int idx = tid + 384, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ (r & 3)) << 4);
        cp_async16(&smem.main.w[stage][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (A_VEC == 256 && W_VEC == 512 && NTH == 128) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx0 = tid + i * 128, r0 = idx0 >> 2, c0 = idx0 & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
        int idx1 = tid + (i + 2) * 128, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ (r1 & 3)) << 4);
        cp_async16(&smem.main.a[stage][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
        cp_async16(&smem.main.w[stage][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
        cp_async16(&smem.main.w[stage][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c1 << 4));
      }
    } else if constexpr (A_VEC == 512 && W_VEC == 256 && NTH == 128) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx0 = tid + i * 128, r0 = idx0 >> 2, c0 = idx0 & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
        int idx1 = tid + (i + 2) * 128, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ (r1 & 3)) << 4);
        cp_async16(&smem.main.a[stage][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
        cp_async16(&smem.main.w[stage][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
        cp_async16(&smem.main.a[stage][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c1 << 4));
      }
    } else {
      #pragma unroll
      for (int i = 0; i < A_FULL; i++) {
        int idx = tid + i * NTH;
        int r = idx >> 2, c = idx & 3;
        int swz = (r << 6) | ((c ^ (r & 3)) << 4);
        cp_async16(&smem.main.a[stage][swz], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
      if constexpr (A_REM > 0) {
        if (tid < A_REM) {
          int idx = tid + A_FULL * NTH;
          int r = idx >> 2, c = idx & 3;
          int swz = (r << 6) | ((c ^ (r & 3)) << 4);
          cp_async16(&smem.main.a[stage][swz], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
        }
      }
      #pragma unroll
      for (int i = 0; i < W_FULL; i++) {
        int idx = tid + i * NTH;
        int r = idx >> 2, c = idx & 3;
        int swz = (r << 6) | ((c ^ (r & 3)) << 4);
        cp_async16(&smem.main.w[stage][swz], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
      if constexpr (W_REM > 0) {
        if (tid < W_REM) {
          int idx = tid + W_FULL * NTH;
          int r = idx >> 2, c = idx & 3;
          int swz = (r << 6) | ((c ^ (r & 3)) << 4);
          cp_async16(&smem.main.w[stage][swz], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
        }
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  int32_t acc[MR][NT][4];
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
        ldmatrix_x4(aF[0][mr][0], aF[0][mr][1], aF[0][mr][2], aF[0][mr][3], &smem.main.a[cur][(ar << 6) | ((ac ^ (ar & 3)) << 4)]);
      }
      {
        int br = wn * WN + (lane >> 4) * 8 + (lane & 7);
        int bc = ((lane >> 3) & 1);
        ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], &smem.main.w[cur][(br << 6) | ((bc ^ (br & 3)) << 4)]);
      }
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        #pragma unroll
        for (int ntp = 0; ntp < 4; ntp++) {
          int c = (kk * 4 + ntp) & 1, nxt = c ^ 1;
          if (ntp + 1 < 4) {
            int br = wn * WN + (2 * (ntp + 1) + (lane >> 4)) * 8 + (lane & 7);
            int bc = kk * 2 + ((lane >> 3) & 1);
            ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3], &smem.main.w[cur][(br << 6) | ((bc ^ (br & 3)) << 4)]);
          } else if (kk == 0) {
            #pragma unroll
            for (int mr = 0; mr < 2; mr++) {
              int ar = wm * WM + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
              int ac = 2 + (lane >> 4);
              ldmatrix_x4(aF[1][mr][0], aF[1][mr][1], aF[1][mr][2], aF[1][mr][3], &smem.main.a[cur][(ar << 6) | ((ac ^ (ar & 3)) << 4)]);
            }
            int br = wn * WN + (lane >> 4) * 8 + (lane & 7);
            int bc = 2 + ((lane >> 3) & 1);
            ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3], &smem.main.w[cur][(br << 6) | ((bc ^ (br & 3)) << 4)]);
          }
          mma_s8_16832(acc[0][2 * ntp],     aF[kk][0], &b[c][0]);
          mma_s8_16832(acc[1][2 * ntp],     aF[kk][1], &b[c][0]);
          mma_s8_16832(acc[0][2 * ntp + 1], aF[kk][0], &b[c][2]);
          mma_s8_16832(acc[1][2 * ntp + 1], aF[kk][1], &b[c][2]);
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
          int aswz = (ar << 6) | ((ac ^ (ar & 3)) << 4);
          ldmatrix_x4(aFrag[mr][0], aFrag[mr][1], aFrag[mr][2], aFrag[mr][3], &smem.main.a[cur][aswz]);
        }
        #pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
          int br = wn * WN + (2 * ntp + (lane >> 4)) * 8 + (lane & 7);
          int bc = kk * 2 + ((lane >> 3) & 1);
          int bswz = (br << 6) | ((bc ^ (br & 3)) << 4);
          uint32_t b0[2], b1[2];
          ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], &smem.main.w[cur][bswz]);
          #pragma unroll
          for (int mr = 0; mr < MR; mr++) mma_s8_16832(acc[mr][2 * ntp], aFrag[mr], b0);
          #pragma unroll
          for (int mr = 0; mr < MR; mr++) mma_s8_16832(acc[mr][2 * ntp + 1], aFrag[mr], b1);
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
      if (ks + 1 < K_STAGES) { asm volatile("cp.async.wait_group 1;\n"); }
      else                   { asm volatile("cp.async.wait_group 0;\n"); }
      __syncthreads();
      if (ks + 2 < K_STAGES) load_stage((ks + 2) % 3, ks + 2);
      compute_stage(ks % 3);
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
      if (ks + 1 < K_STAGES || !SHFL_EP) __syncthreads();
    }
  }

  if constexpr (SHFL_EP) {
    // Ballot-masked warp-safe ZERO-SMEM 4-SHFL epilogue (pre-issued residual uint4 LDG when ADD_RES=true!)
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
      const uint32_t m0 = __ballot_sync(0xffffffff, live0);
      const uint32_t m1 = __ballot_sync(0xffffffff, live1);
      uint4 cur0[NT / 4], cur1[NT / 4];
      if constexpr (ADD_RES) {
        #pragma unroll
        for (int g = 0; g < NT / 4; g++) {
          cur0[g] = live0 ? *reinterpret_cast<const uint4*>(D + (size_t)r0 * N_DIM + nBase + wn * WN + g * 32 + q4 * 8) : make_uint4(0, 0, 0, 0);
          cur1[g] = live1 ? *reinterpret_cast<const uint4*>(D + (size_t)r1 * N_DIM + nBase + wn * WN + g * 32 + q4 * 8) : make_uint4(0, 0, 0, 0);
        }
      }
      if (live0) {
        const float sa0 = sA[r0];
        #pragma unroll
        for (int g = 0; g < NT / 4; g++) {
          uint32_t v0 = pack_h2((float)acc[mr][4*g+0][0]*sa0*sw2[4*g+0].x, (float)acc[mr][4*g+0][1]*sa0*sw2[4*g+0].y);
          uint32_t v1 = pack_h2((float)acc[mr][4*g+1][0]*sa0*sw2[4*g+1].x, (float)acc[mr][4*g+1][1]*sa0*sw2[4*g+1].y);
          uint32_t v2 = pack_h2((float)acc[mr][4*g+2][0]*sa0*sw2[4*g+2].x, (float)acc[mr][4*g+2][1]*sa0*sw2[4*g+2].y);
          uint32_t v3 = pack_h2((float)acc[mr][4*g+3][0]*sa0*sw2[4*g+3].x, (float)acc[mr][4*g+3][1]*sa0*sw2[4*g+3].y);
          transpose4x4_q4_active(v0, v1, v2, v3, q4, m0);
          uint4 val = make_uint4(v0, v1, v2, v3);
          if constexpr (ADD_RES) {
            half2* vh = reinterpret_cast<half2*>(&val);
            const half2* ch = reinterpret_cast<const half2*>(&cur0[g]);
            #pragma unroll
            for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
          }
          *reinterpret_cast<uint4*>(D + (size_t)r0 * N_DIM + nBase + wn * WN + g * 32 + q4 * 8) = val;
        }
      }
      if (live1) {
        const float sa1 = sA[r1];
        #pragma unroll
        for (int g = 0; g < NT / 4; g++) {
          uint32_t v0 = pack_h2((float)acc[mr][4*g+0][2]*sa1*sw2[4*g+0].x, (float)acc[mr][4*g+0][3]*sa1*sw2[4*g+0].y);
          uint32_t v1 = pack_h2((float)acc[mr][4*g+1][2]*sa1*sw2[4*g+1].x, (float)acc[mr][4*g+1][3]*sa1*sw2[4*g+1].y);
          uint32_t v2 = pack_h2((float)acc[mr][4*g+2][2]*sa1*sw2[4*g+2].x, (float)acc[mr][4*g+2][3]*sa1*sw2[4*g+2].y);
          uint32_t v3 = pack_h2((float)acc[mr][4*g+3][2]*sa1*sw2[4*g+3].x, (float)acc[mr][4*g+3][3]*sa1*sw2[4*g+3].y);
          transpose4x4_q4_active(v0, v1, v2, v3, q4, m1);
          uint4 val = make_uint4(v0, v1, v2, v3);
          if constexpr (ADD_RES) {
            half2* vh = reinterpret_cast<half2*>(&val);
            const half2* ch = reinterpret_cast<const half2*>(&cur1[g]);
            #pragma unroll
            for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
          }
          *reinterpret_cast<uint4*>(D + (size_t)r1 * N_DIM + nBase + wn * WN + g * 32 + q4 * 8) = val;
        }
      }
    }
  } else {
    if constexpr (STAGES == 3) __syncthreads();
    constexpr int C8_STRIDE = BN / 8;
    constexpr int SWZ_MASK = ((C8_STRIDE & 7) == 0) ? 7 : 3;
    #pragma unroll
    for (int mr = 0; mr < MR; mr++) {
      #pragma unroll
      for (int hr = 0; hr < 2; hr++) {
        int local_r = wm * WM + mr * 16 + hr * 8 + gr;
        int global_r = mBase + local_r;
        float sa = (global_r < M) ? sA[global_r] : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < NT; nt++) {
          float2 sw = __ldg(reinterpret_cast<const float2*>(sW + nBase + wn * WN + nt * 8 + q4 * 2));
          float v0 = (float)acc[mr][nt][hr * 2]     * sa * sw.x;
          float v1 = (float)acc[mr][nt][hr * 2 + 1] * sa * sw.y;
          int sc8 = (wn * NT + nt) ^ (local_r & SWZ_MASK);
          *reinterpret_cast<half2*>(&smem.ep[local_r * BN + sc8 * 8 + q4 * 2]) = __floats2half2_rn(v0, v1);
        }
      }
    }
    __syncthreads();

    constexpr int EP_VECS = (BM * BN) / 8;
    constexpr int EP_FULL = EP_VECS / NTH, EP_REM = EP_VECS % NTH;
    auto store_ep = [&](int idx) {
      int r = (C8_STRIDE == 8) ? (idx >> 3) : ((C8_STRIDE == 16) ? (idx >> 4) : (idx / C8_STRIDE));
      int c8 = (C8_STRIDE == 8) ? (idx & 7) : ((C8_STRIDE == 16) ? (idx & 15) : (idx - r * C8_STRIDE));
      int gr_out = mBase + r;
      if (gr_out < M) {
        int sc8 = c8 ^ (r & SWZ_MASK);
        uint4 val = *reinterpret_cast<const uint4*>(&smem.ep[r * BN + sc8 * 8]);
        half* dst = D + (size_t)gr_out * N_DIM + nBase + c8 * 8;
        if constexpr (ADD_RES) {
          uint4 cur = *reinterpret_cast<const uint4*>(dst);
          half2* vh = reinterpret_cast<half2*>(&val);
          const half2* ch = reinterpret_cast<const half2*>(&cur);
          #pragma unroll
          for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
        }
        *reinterpret_cast<uint4*>(dst) = val;
      }
    };
    #pragma unroll
    for (int i = 0; i < EP_FULL; i++) store_ep(tid + i * NTH);
    if constexpr (EP_REM > 0) { if (tid < EP_REM) store_ep(tid + EP_FULL * NTH); }
  }
}

// ============================================================================
// Trunk Kernel 3B1: Parameterized Static FUSED DUAL-FFN INT8 -> FP16 (SM 8.9!)
// True 1-barrier STAGES=3 pipeline + interleaved ldmatrix(bg) before mma(accU) +
// MUFU.TANH SiLU + __ldg(float2) weight scales + warp-safe 4-SHFL ZERO-SMEM epilogue!
// ============================================================================
template<int C_DIM, int FFN_DIM, int BM, int WM_W, int WN_W, int MB, int STAGES, bool HAS_CLIP, bool UNROLL_K = true>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MB)
fusedDualFfnInt8Fp16TileKernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA,
  const int8_t* __restrict__ W_ug,
  const float*  __restrict__ sW_ug,
  half* __restrict__ P_fp16,
  int M, float clip
) {
  constexpr int BN = 64;
  constexpr int NTH = WM_W * WN_W * 32;
  constexpr int WM = BM / WM_W;
  constexpr int WN = BN / WN_W; // 32 (WN_W == 2)
  constexpr int MR = WM / 16;
  constexpr int NT = WN / 8;    // 4

  __shared__ __align__(16) struct {
    int8_t a[STAGES][BM * 64];
    int8_t wu[STAGES][64 * 64];
    int8_t wg[STAGES][64 * 64];
  } smem;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int q4 = lane & 3;
  const int wm = (WN_W == 2) ? (warp >> 1) : (warp / WN_W);
  const int wn = (WN_W == 2) ? (warp & 1)  : (warp % WN_W);

  int mTile, nTile;
  {
    constexpr int GROUP_M = 8;
    const int numM = gridDim.x;
    constexpr int numN = FFN_DIM / 64;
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
  const int nBase = nTile * 64;
  // v5.1 Interleaved W_ug [FFN/64, 2, 64, C]: W_up & W_gt adjacent per 64-col tile for L2 locality!
  const int8_t* W_up = W_ug + (size_t)nTile * 128 * C_DIM;
  const int8_t* W_gt = W_up + (size_t)64 * C_DIM;

  constexpr int A_VEC = (BM * 64) / 16;
  constexpr int W_VEC = (64 * 64) / 16;
  constexpr int A_FULL = A_VEC / NTH, A_REM = A_VEC % NTH;
  constexpr int W_FULL = W_VEC / NTH, W_REM = W_VEC % NTH;
  auto load_stage = [&](int stage, int kStage) {
    const int kOff = kStage * 64;
    if constexpr (A_VEC == 512 && W_VEC == 256 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      int idx1 = tid + 256, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ (r1 & 3)) << 4);
      cp_async16(&smem.a[stage][sw0],  A    + (size_t)(mBase + r0) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wu[stage][sw0], W_up + (size_t)r0 * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.a[stage][sw1],  A    + (size_t)(mBase + r1) * C_DIM + kOff + (c1 << 4));
      cp_async16(&smem.wg[stage][sw0], W_gt + (size_t)r0 * C_DIM + kOff + (c0 << 4));
    } else if constexpr (A_VEC == 256 && W_VEC == 256 && NTH == 128) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 128, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ (r & 3)) << 4);
        cp_async16(&smem.a[stage][sw],  A    + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wu[stage][sw], W_up + (size_t)r * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wg[stage][sw], W_gt + (size_t)r * C_DIM + kOff + (c << 4));
      }
    } else {
      #pragma unroll
      for (int i = 0; i < A_FULL; i++) {
        int idx = tid + i * NTH;
        int r = idx >> 2, c = idx & 3;
        int swz = (r << 6) | ((c ^ (r & 3)) << 4);
        cp_async16(&smem.a[stage][swz], A + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
      }
      if constexpr (A_REM > 0) {
        if (tid < A_REM) {
          int idx = tid + A_FULL * NTH;
          int r = idx >> 2, c = idx & 3;
          int swz = (r << 6) | ((c ^ (r & 3)) << 4);
          cp_async16(&smem.a[stage][swz], A + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
        }
      }
      #pragma unroll
      for (int i = 0; i < W_FULL; i++) {
        int idx = tid + i * NTH;
        int r = idx >> 2, c = idx & 3;
        int swz = (r << 6) | ((c ^ (r & 3)) << 4);
        cp_async16(&smem.wu[stage][swz], W_up + (size_t)r * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wg[stage][swz], W_gt + (size_t)r * C_DIM + kOff + (c << 4));
      }
      if constexpr (W_REM > 0) {
        if (tid < W_REM) {
          int idx = tid + W_FULL * NTH;
          int r = idx >> 2, c = idx & 3;
          int swz = (r << 6) | ((c ^ (r & 3)) << 4);
          cp_async16(&smem.wu[stage][swz], W_up + (size_t)r * C_DIM + kOff + (c << 4));
          cp_async16(&smem.wg[stage][swz], W_gt + (size_t)r * C_DIM + kOff + (c << 4));
        }
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  int32_t accU[MR][NT][4], accG[MR][NT][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < NT; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) { accU[mr][nt][k] = 0; accG[mr][nt][k] = 0; }

  auto compute_stage = [&](int cur) {
    if constexpr (MR == 2 && NT == 4) {
      uint32_t aF[2][4], bu0[2], bu1[2], bg0[2], bg1[2];
      #pragma unroll
      for (int mr = 0; mr < 2; mr++) {
        int ar = wm * WM + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = (lane >> 4);
        ldmatrix_x4(aF[mr][0], aF[mr][1], aF[mr][2], aF[mr][3], &smem.a[cur][(ar << 6) | ((ac ^ (ar & 3)) << 4)]);
      }
      {
        int br = wn * WN + (lane >> 4) * 8 + (lane & 7), bc = ((lane >> 3) & 1), sw = (br << 6) | ((bc ^ (br & 3)) << 4);
        ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][sw]);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][sw]);
      }
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        mma_s8_16832(accU[0][0], aF[0], bu0); mma_s8_16832(accU[0][1], aF[0], bu1);
        mma_s8_16832(accU[1][0], aF[1], bu0); mma_s8_16832(accU[1][1], aF[1], bu1);
        {
          int br = wn * WN + (2 + (lane >> 4)) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
          ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br << 6) | ((bc ^ (br & 3)) << 4)]);
        }
        mma_s8_16832(accG[0][0], aF[0], bg0); mma_s8_16832(accG[0][1], aF[0], bg1);
        mma_s8_16832(accG[1][0], aF[1], bg0); mma_s8_16832(accG[1][1], aF[1], bg1);
        {
          int br = wn * WN + (2 + (lane >> 4)) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
          ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br << 6) | ((bc ^ (br & 3)) << 4)]);
        }
        mma_s8_16832(accU[0][2], aF[0], bu0); mma_s8_16832(accU[0][3], aF[0], bu1);
        mma_s8_16832(accU[1][2], aF[1], bu0); mma_s8_16832(accU[1][3], aF[1], bu1);
        if (kk == 0) {
          int br = wn * WN + (lane >> 4) * 8 + (lane & 7), bc = 2 + ((lane >> 3) & 1);
          ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br << 6) | ((bc ^ (br & 3)) << 4)]);
        }
        mma_s8_16832(accG[0][2], aF[0], bg0); mma_s8_16832(accG[0][3], aF[0], bg1);
        if (kk == 0) {
          int ar = wm * WM + ((lane >> 3) & 1) * 8 + (lane & 7), ac = 2 + (lane >> 4);
          ldmatrix_x4(aF[0][0], aF[0][1], aF[0][2], aF[0][3], &smem.a[cur][(ar << 6) | ((ac ^ (ar & 3)) << 4)]);
        }
        mma_s8_16832(accG[1][2], aF[1], bg0); mma_s8_16832(accG[1][3], aF[1], bg1);
        if (kk == 0) {
          int ar = wm * WM + 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = 2 + (lane >> 4);
          ldmatrix_x4(aF[1][0], aF[1][1], aF[1][2], aF[1][3], &smem.a[cur][(ar << 6) | ((ac ^ (ar & 3)) << 4)]);
          int br = wn * WN + (lane >> 4) * 8 + (lane & 7), bc = 2 + ((lane >> 3) & 1);
          ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br << 6) | ((bc ^ (br & 3)) << 4)]);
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
          int aswz = (ar << 6) | ((ac ^ (ar & 3)) << 4);
          ldmatrix_x4(aFrag[mr][0], aFrag[mr][1], aFrag[mr][2], aFrag[mr][3], &smem.a[cur][aswz]);
        }
        uint32_t bu0[2], bu1[2], bg0[2], bg1[2];
        {
          int br0 = wn * WN + (lane >> 4) * 8 + (lane & 7);
          int bc = kk * 2 + ((lane >> 3) & 1);
          int bswz0 = (br0 << 6) | ((bc ^ (br0 & 3)) << 4);
          ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][bswz0]);
          ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][bswz0]);
        }
        #pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
          #pragma unroll
          for (int mr = 0; mr < MR; mr++) mma_s8_16832(accU[mr][2 * ntp], aFrag[mr], bu0);
          #pragma unroll
          for (int mr = 0; mr < MR; mr++) mma_s8_16832(accU[mr][2 * ntp + 1], aFrag[mr], bu1);
          if (ntp + 1 < NT / 2) {
            int brN = wn * WN + (2 * (ntp + 1) + (lane >> 4)) * 8 + (lane & 7);
            int bc = kk * 2 + ((lane >> 3) & 1);
            ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(brN << 6) | ((bc ^ (brN & 3)) << 4)]);
          }
          #pragma unroll
          for (int mr = 0; mr < MR; mr++) mma_s8_16832(accG[mr][2 * ntp], aFrag[mr], bg0);
          #pragma unroll
          for (int mr = 0; mr < MR; mr++) mma_s8_16832(accG[mr][2 * ntp + 1], aFrag[mr], bg1);
          if (ntp + 1 < NT / 2) {
            int brN = wn * WN + (2 * (ntp + 1) + (lane >> 4)) * 8 + (lane & 7);
            int bc = kk * 2 + ((lane >> 3) & 1);
            ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(brN << 6) | ((bc ^ (brN & 3)) << 4)]);
          }
        }
      }
    }
  };

  constexpr int K_STAGES = C_DIM / 64;
  if constexpr (STAGES == 3) {
    load_stage(0, 0);
    load_stage(1, 1);
    #pragma unroll (UNROLL_K ? 16 : 1)
    for (int ks = 0; ks < K_STAGES; ks++) {
      if (ks + 1 < K_STAGES) { asm volatile("cp.async.wait_group 1;\n"); }
      else                   { asm volatile("cp.async.wait_group 0;\n"); }
      __syncthreads();
      if (ks + 2 < K_STAGES) load_stage((ks + 2) % 3, ks + 2);
      compute_stage(ks % 3);
    }
  } else {
    load_stage(0, 0);
    #pragma unroll (UNROLL_K ? 16 : 1)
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

  // Zero-SMEM, zero-barrier warp-safe 4-SHFL epilogue with preloaded __ldg(float2) scales + MUFU.TANH SiLU!
  float2 swu[NT], swg[NT];
  #pragma unroll
  for (int nt = 0; nt < NT; nt++) {
    int c0 = nTile * 128 + wn * WN + nt * 8 + q4 * 2;
    swu[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0));
    swg[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0 + 64));
    swu[nt].x *= 0.5f; swu[nt].y *= 0.5f;
  }
  auto act2 = [&](int32_t iu0, int32_t iu1, int32_t ig0, int32_t ig1, float sa, float2 wu, float2 wg) -> uint32_t {
    float hu0 = (float)iu0 * sa * wu.x, hu1 = (float)iu1 * sa * wu.y;
    float g0 = (float)ig0 * sa * wg.x, g1 = (float)ig1 * sa * wg.y;
    float su0 = fmaf(hu0, fast_tanh(hu0), hu0);
    float su1 = fmaf(hu1, fast_tanh(hu1), hu1);
    if constexpr (HAS_CLIP) {
      su0 = fminf(fmaxf(su0, -clip), clip); g0 = fminf(fmaxf(g0, -clip), clip);
      su1 = fminf(fmaxf(su1, -clip), clip); g1 = fminf(fmaxf(g1, -clip), clip);
    }
    return pack_h2(su0 * g0, su1 * g1);
  };
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int global_r = mBase + wm * WM + mr * 16 + hr * 8 + gr;
      const bool live = (global_r < M);
      const float sa = live ? sA[global_r] : 0.0f;
      uint32_t v0 = live ? act2(accU[mr][0][hr*2], accU[mr][0][hr*2+1], accG[mr][0][hr*2], accG[mr][0][hr*2+1], sa, swu[0], swg[0]) : 0u;
      uint32_t v1 = live ? act2(accU[mr][1][hr*2], accU[mr][1][hr*2+1], accG[mr][1][hr*2], accG[mr][1][hr*2+1], sa, swu[1], swg[1]) : 0u;
      uint32_t v2 = live ? act2(accU[mr][2][hr*2], accU[mr][2][hr*2+1], accG[mr][2][hr*2], accG[mr][2][hr*2+1], sa, swu[2], swg[2]) : 0u;
      uint32_t v3 = live ? act2(accU[mr][3][hr*2], accU[mr][3][hr*2+1], accG[mr][3][hr*2], accG[mr][3][hr*2+1], sa, swu[3], swg[3]) : 0u;
      transpose4x4_q4(v0, v1, v2, v3, q4);
      if (live) {
        *reinterpret_cast<uint4*>(P_fp16 + (size_t)global_r * FFN_DIM + nBase + wn * 32 + q4 * 8) = make_uint4(v0, v1, v2, v3);
      }
    }
  }
}

// ============================================================================
// Trunk Kernel 3B1-G64-WM (v5.0): FUSED DUAL-FFN WM4x2/WM2x2 -> DIRECT GROUP-64 INT8!
// Interleaved ldmatrix_x4 prefetch + half2 regs (16 regs) + 1 KB s_mx exchange -> STACK: 0!
// Beats WM8x1 by -9.0 us/L on b36 and -1.6 us/L on b24!
// ============================================================================
template<int C_DIM, int FFN_DIM, int BM, int WM_W, int MB, int STAGES, bool HAS_CLIP>
__global__ void __launch_bounds__(WM_W * 2 * 32, MB)
dualFfnWmGrp64Int8Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA,
  const int8_t* __restrict__ W_ug,
  const float*  __restrict__ sW_ug,
  int8_t* __restrict__ P_i8,
  float*  __restrict__ sP_col,
  int M, int Mp_alloc, float clip
) {
  constexpr int NTH = WM_W * 2 * 32;
  constexpr int WM = BM / WM_W; // 32
  constexpr int MR = WM / 16;   // 2
  constexpr int A_VEC = (BM * 64) / 16;
  constexpr int W_VEC = (64 * 64) / 16;
  constexpr int A_FULL = A_VEC / NTH;
  constexpr int W_FULL = W_VEC / NTH;

  __shared__ __align__(16) struct {
    int8_t a[STAGES][BM * 64];
    int8_t wu[STAGES][64 * 64];
    int8_t wg[STAGES][64 * 64];
  } smem;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = FFN_DIM / 64;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mTile = firstM + (inGrp % gm), nTile = inGrp / gm;
  const int mBase = mTile * BM, nBase = nTile * 64;
  // v5.1 Interleaved W_ug [FFN/64, 2, 64, C]: W_up & W_gt adjacent per 64-col tile!
  const int8_t* W_up = W_ug + (size_t)nTile * 128 * C_DIM;
  const int8_t* W_gt = W_up + (size_t)64 * C_DIM;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (A_VEC == 512 && W_VEC == 256 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      int r1 = r0 + 64, sw1 = (r1 << 6) | ((c0 ^ (r1 & 3)) << 4);
      cp_async16(&smem.a[st][sw0],  A    + (size_t)(mBase + r0) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wu[st][sw0], W_up + (size_t)r0 * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.a[st][sw1],  A    + (size_t)(mBase + r1) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wg[st][sw0], W_gt + (size_t)r0 * C_DIM + kOff + (c0 << 4));
    } else if constexpr (A_VEC == 256 && W_VEC == 256 && NTH == 128) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 128, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ (r & 3)) << 4);
        cp_async16(&smem.a[st][sw],  A    + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wu[st][sw], W_up + (size_t)r * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wg[st][sw], W_gt + (size_t)r * C_DIM + kOff + (c << 4));
      }
    } else if constexpr (A_VEC == 384 && NTH == 192 && W_VEC == 256) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 192, r = idx >> 2, c = idx & 3;
        cp_async16(&smem.a[st][(r << 6) | ((c ^ (r & 3)) << 4)], A + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
      }
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      cp_async16(&smem.wu[st][sw0], W_up + (size_t)r0 * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wg[st][sw0], W_gt + (size_t)r0 * C_DIM + kOff + (c0 << 4));
      if (tid < 64) {
        int idx1 = tid + 192, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ (r1 & 3)) << 4);
        cp_async16(&smem.wu[st][sw1], W_up + (size_t)r1 * C_DIM + kOff + (c1 << 4));
        cp_async16(&smem.wg[st][sw1], W_gt + (size_t)r1 * C_DIM + kOff + (c1 << 4));
      }
    } else {
      #pragma unroll
      for (int i = 0; i < A_FULL; i++) {
        int idx = tid + i * NTH, r = idx >> 2, c = idx & 3;
        cp_async16(&smem.a[st][(r << 6) | ((c ^ (r & 3)) << 4)], A + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int i = 0; i < W_FULL; i++) {
        int idx = tid + i * NTH, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ (r & 3)) << 4);
        cp_async16(&smem.wu[st][sw], W_up + (size_t)r * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wg[st][sw], W_gt + (size_t)r * C_DIM + kOff + (c << 4));
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  int32_t accU[MR][4][4], accG[MR][4][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) { accU[mr][nt][k] = 0; accG[mr][nt][k] = 0; }

  auto comp = [&](int cur) {
    uint32_t aF[2][4], bu0[2], bu1[2], bg0[2], bg1[2];
    #pragma unroll
    for (int mr = 0; mr < 2; mr++) {
      int ar = wm*WM + mr*16 + ((lane>>3)&1)*8 + (lane&7), ac = (lane>>4);
      ldmatrix_x4(aF[mr][0], aF[mr][1], aF[mr][2], aF[mr][3], &smem.a[cur][(ar<<6)|((ac^(ar&3))<<4)]);
    }
    {
      int br = wn*32 + (lane>>4)*8 + (lane&7), bc = ((lane>>3)&1), sw = (br<<6)|((bc^(br&3))<<4);
      ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][sw]);
      ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][sw]);
    }
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      mma_s8_16832(accU[0][0], aF[0], bu0); mma_s8_16832(accU[0][1], aF[0], bu1);
      mma_s8_16832(accU[1][0], aF[1], bu0); mma_s8_16832(accU[1][1], aF[1], bu1);
      {
        int br = wn*32 + (2 + (lane>>4))*8 + (lane&7), bc = kk*2 + ((lane>>3)&1);
        ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br<<6)|((bc^(br&3))<<4)]);
      }
      mma_s8_16832(accG[0][0], aF[0], bg0); mma_s8_16832(accG[0][1], aF[0], bg1);
      mma_s8_16832(accG[1][0], aF[1], bg0); mma_s8_16832(accG[1][1], aF[1], bg1);
      {
        int br = wn*32 + (2 + (lane>>4))*8 + (lane&7), bc = kk*2 + ((lane>>3)&1);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br<<6)|((bc^(br&3))<<4)]);
      }
      mma_s8_16832(accU[0][2], aF[0], bu0); mma_s8_16832(accU[0][3], aF[0], bu1);
      mma_s8_16832(accU[1][2], aF[1], bu0); mma_s8_16832(accU[1][3], aF[1], bu1);
      if (kk == 0) {
        int br = wn*32 + (lane>>4)*8 + (lane&7), bc = 2 + ((lane>>3)&1);
        ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br<<6)|((bc^(br&3))<<4)]);
      }
      mma_s8_16832(accG[0][2], aF[0], bg0); mma_s8_16832(accG[0][3], aF[0], bg1);
      if (kk == 0) {
        int ar = wm*WM + ((lane>>3)&1)*8 + (lane&7), ac = 2 + (lane>>4);
        ldmatrix_x4(aF[0][0], aF[0][1], aF[0][2], aF[0][3], &smem.a[cur][(ar<<6)|((ac^(ar&3))<<4)]);
      }
      mma_s8_16832(accG[1][2], aF[1], bg0); mma_s8_16832(accG[1][3], aF[1], bg1);
      if (kk == 0) {
        int ar = wm*WM + 16 + ((lane>>3)&1)*8 + (lane&7), ac = 2 + (lane>>4);
        ldmatrix_x4(aF[1][0], aF[1][1], aF[1][2], aF[1][3], &smem.a[cur][(ar<<6)|((ac^(ar&3))<<4)]);
        int br = wn*32 + (lane>>4)*8 + (lane&7), bc = 2 + ((lane>>3)&1);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br<<6)|((bc^(br&3))<<4)]);
      }
    }
  };

  constexpr int KS = C_DIM / 64;
  if constexpr (STAGES == 3) {
    ld(0, 0); ld(1, 1);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
      else             asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
      comp(ks % 3);
    }
  } else {
    ld(0, 0);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      int cur = ks & 1;
      if (ks + 1 < KS) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
      else             { asm volatile("cp.async.wait_group 0;\n"); }
      __syncthreads();
      comp(cur);
      if (ks + 1 < KS) __syncthreads();
    }
  }

  __syncthreads();
  float* s_mx = reinterpret_cast<float*>(smem.a[0]); // [2][BM] (<= 1 KB!)
  float2 swu[4], swg[4];
  #pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    int c0 = nTile * 128 + wn*32 + nt*8 + q4*2;
    swu[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0));
    swg[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0 + 64));
    swu[nt].x *= 0.5f; swu[nt].y *= 0.5f;
  }
  __half2 hp[MR * 2][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      int ridx = mr * 2 + hr;
      int lr = wm*WM + mr*16 + hr*8 + gr;
      int gr_out = mBase + lr;
      bool live = (gr_out < M);
      float sa = live ? sA[gr_out] : 0.0f;
      __half2 hmx = __float2half2_rn(0.0f);
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        float h0 = (float)accU[mr][nt][hr*2]   * sa * swu[nt].x;
        float h1 = (float)accU[mr][nt][hr*2+1] * sa * swu[nt].y;
        float g0 = (float)accG[mr][nt][hr*2]   * sa * swg[nt].x;
        float g1 = (float)accG[mr][nt][hr*2+1] * sa * swg[nt].y;
        float su0 = fmaf(h0, fast_tanh(h0), h0), su1 = fmaf(h1, fast_tanh(h1), h1);
        if constexpr (HAS_CLIP) {
          su0 = fminf(fmaxf(su0, -clip), clip); g0 = fminf(fmaxf(g0, -clip), clip);
          su1 = fminf(fmaxf(su1, -clip), clip); g1 = fminf(fmaxf(g1, -clip), clip);
        }
        hp[ridx][nt] = live ? __floats2half2_rn(su0 * g0, su1 * g1) : __float2half2_rn(0.0f);
        hmx = __hmax2(hmx, __habs2(hp[ridx][nt]));
      }
      float2 mf = __half22float2(hmx);
      float mx = fmaxf(mf.x, mf.y);
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
      if (q4 == 0) s_mx[wn * BM + lr] = mx;
    }
  }
  __syncthreads();
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      int ridx = mr * 2 + hr;
      int lr = wm*WM + mr*16 + hr*8 + gr;
      int gr_out = mBase + lr;
      bool live = (gr_out < M);
      float mx = fmaxf(s_mx[lr], s_mx[BM + lr]);
      float mxC = fmaxf(mx, 1e-12f);
      float sc = live ? (mxC * (1.0f / 127.0f)) : 0.0f;
      float inv_s = live ? (127.0f * fast_rcp(mxC)) : 0.0f;
      float2 f0 = __half22float2(hp[ridx][0]), f1 = __half22float2(hp[ridx][1]);
      float2 f2 = __half22float2(hp[ridx][2]), f3 = __half22float2(hp[ridx][3]);
      uint32_t u0 = pack_s8x4_ptx(f0.x*inv_s, f0.y*inv_s, f1.x*inv_s, f1.y*inv_s);
      uint32_t u1 = pack_s8x4_ptx(f2.x*inv_s, f2.y*inv_s, f3.x*inv_s, f3.y*inv_s);
      uint32_t b0 = u0 & 0xFFFFu, b1 = u0 >> 16, b2 = u1 & 0xFFFFu, b3 = u1 >> 16;
      transpose4x4_q4(b0, b1, b2, b3, q4);
      uint2 out8;
      asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.x) : "r"(b0), "r"(b1));
      asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.y) : "r"(b2), "r"(b3));
      if (gr_out < Mp_alloc) {
        *reinterpret_cast<uint2*>(P_i8 + (size_t)gr_out * FFN_DIM + nBase + wn*32 + q4*8) = out8;
        if (wn == 0 && q4 == 0) sP_col[(size_t)nTile * Mp_alloc + gr_out] = sc;
      }
    }
  }
}

// ============================================================================
// Trunk Kernel 3B1-G128 (v6.7): FUSED DUAL-FFN INT8 -> DIRECT GROUP-128 INT8!
// 64x128 (8 warps, 40 KB static SMEM, MB=2, 0 B stack, full unroll).
// Reads standard 64-col interleaved W_ug (zero layout changes), pairs with
// gemmDnGrp128Kernel to halve DOWN I2F+FFMA work (-7% to -14.5% total FFN!).
// ============================================================================
template<int C_DIM, int FFN_DIM, bool HAS_CLIP>
__global__ void __launch_bounds__(256, 2)
dualFfnGrp128Int8Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA,
  const int8_t* __restrict__ W_ug,
  const float*  __restrict__ sW_ug,
  int8_t* __restrict__ P_i8,
  float*  __restrict__ sP_col,
  int M, int Mp_alloc, float clip
) {
  __shared__ __align__(16) struct {
    int8_t a[2][64 * 64];
    int8_t wu[2][128 * 64];
    int8_t wg[2][128 * 64];
  } smem;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;
  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = FFN_DIM / 128;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mTile = firstM + (inGrp % gm), nTile = inGrp / gm;
  const int mBase = mTile * 64, nBase = nTile * 128;

  const int8_t* W_base = W_ug + (size_t)(2 * nTile) * 128 * C_DIM;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    const int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
    const int r1 = r0 + 64, sw1 = (r1 << 6) | ((c0 ^ (r1 & 3)) << 4);
    cp_async16(&smem.a[st][sw0],  A      + (size_t)(mBase + r0) * C_DIM + kOff + (c0 << 4));
    cp_async16(&smem.wu[st][sw0], W_base + (size_t)(r0      ) * C_DIM + kOff + (c0 << 4));
    cp_async16(&smem.wg[st][sw0], W_base + (size_t)(r0 +  64) * C_DIM + kOff + (c0 << 4));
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
      for (int k = 0; k < 4; k++) { accU[mr][nt][k] = 0; accG[mr][nt][k] = 0; }

  auto comp = [&](int cur) {
    uint32_t aF[2][4], bu0[2], bu1[2], bg0[2], bg1[2];
    #pragma unroll
    for (int mr = 0; mr < 2; mr++) {
      int ar = wm*32 + mr*16 + ((lane>>3)&1)*8 + (lane&7), ac = (lane>>4);
      ldmatrix_x4(aF[mr][0], aF[mr][1], aF[mr][2], aF[mr][3], &smem.a[cur][(ar<<6)|((ac^(ar&3))<<4)]);
    }
    {
      int br = wn*32 + (lane>>4)*8 + (lane&7), bc = ((lane>>3)&1), sw = (br<<6)|((bc^(br&3))<<4);
      ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][sw]);
      ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][sw]);
    }
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      mma_s8_16832(accU[0][0], aF[0], bu0); mma_s8_16832(accU[0][1], aF[0], bu1);
      mma_s8_16832(accU[1][0], aF[1], bu0); mma_s8_16832(accU[1][1], aF[1], bu1);
      { int br = wn*32 + (2+(lane>>4))*8 + (lane&7), bc = kk*2+((lane>>3)&1); ldmatrix_x4(bu0[0],bu0[1],bu1[0],bu1[1], &smem.wu[cur][(br<<6)|((bc^(br&3))<<4)]); }
      mma_s8_16832(accG[0][0], aF[0], bg0); mma_s8_16832(accG[0][1], aF[0], bg1);
      mma_s8_16832(accG[1][0], aF[1], bg0); mma_s8_16832(accG[1][1], aF[1], bg1);
      { int br = wn*32 + (2+(lane>>4))*8 + (lane&7), bc = kk*2+((lane>>3)&1); ldmatrix_x4(bg0[0],bg0[1],bg1[0],bg1[1], &smem.wg[cur][(br<<6)|((bc^(br&3))<<4)]); }
      mma_s8_16832(accU[0][2], aF[0], bu0); mma_s8_16832(accU[0][3], aF[0], bu1);
      mma_s8_16832(accU[1][2], aF[1], bu0); mma_s8_16832(accU[1][3], aF[1], bu1);
      if (kk == 0) { int br = wn*32 + (lane>>4)*8 + (lane&7), bc = 2+((lane>>3)&1); ldmatrix_x4(bu0[0],bu0[1],bu1[0],bu1[1], &smem.wu[cur][(br<<6)|((bc^(br&3))<<4)]); }
      mma_s8_16832(accG[0][2], aF[0], bg0); mma_s8_16832(accG[0][3], aF[0], bg1);
      if (kk == 0) { int ar = wm*32 + ((lane>>3)&1)*8 + (lane&7), ac = 2+(lane>>4); ldmatrix_x4(aF[0][0],aF[0][1],aF[0][2],aF[0][3], &smem.a[cur][(ar<<6)|((ac^(ar&3))<<4)]); }
      mma_s8_16832(accG[1][2], aF[1], bg0); mma_s8_16832(accG[1][3], aF[1], bg1);
      if (kk == 0) {
        int ar = wm*32 + 16 + ((lane>>3)&1)*8 + (lane&7), ac = 2+(lane>>4);
        ldmatrix_x4(aF[1][0],aF[1][1],aF[1][2],aF[1][3], &smem.a[cur][(ar<<6)|((ac^(ar&3))<<4)]);
        int br = wn*32 + (lane>>4)*8 + (lane&7), bc = 2+((lane>>3)&1);
        ldmatrix_x4(bg0[0],bg0[1],bg1[0],bg1[1], &smem.wg[cur][(br<<6)|((bc^(br&3))<<4)]);
      }
    }
  };

  constexpr int KS = C_DIM / 64;
  ld(0, 0);
  #pragma unroll
  for (int ks = 0; ks < KS; ks++) {
    int cur = ks & 1;
    if (ks + 1 < KS) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
    else             { asm volatile("cp.async.wait_group 0;\n"); }
    __syncthreads();
    comp(cur);
    if (ks + 1 < KS) __syncthreads();
  }
  __syncthreads();

  float* s_amax = reinterpret_cast<float*>(&smem.a[0][0]); // [64][4] = 1 KB
  const int subT = 2 * nTile + (wn >> 1);
  const int subW = wn & 1;
  float2 swu[4], swg[4];
  #pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    int c0_ = subT * 128 + subW * 32 + nt * 8 + q4 * 2;
    swu[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0_));
    swg[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0_ + 64));
    swu[nt].x *= 0.5f; swu[nt].y *= 0.5f;
  }
  float p[2][2][8];
  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      int lr = wm*32 + mr*16 + hr*8 + gr;
      int gr_out = mBase + lr;
      bool live = (gr_out < M);
      float sa = live ? sA[gr_out] : 0.0f;
      float amax = 0.0f;
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        float h0 = (float)accU[mr][nt][hr*2]   * sa * swu[nt].x;
        float h1 = (float)accU[mr][nt][hr*2+1] * sa * swu[nt].y;
        float g0 = (float)accG[mr][nt][hr*2]   * sa * swg[nt].x;
        float g1 = (float)accG[mr][nt][hr*2+1] * sa * swg[nt].y;
        float su0 = fmaf(h0, fast_tanh(h0), h0), su1 = fmaf(h1, fast_tanh(h1), h1);
        if constexpr (HAS_CLIP) {
          su0 = fminf(fmaxf(su0, -clip), clip); g0 = fminf(fmaxf(g0, -clip), clip);
          su1 = fminf(fmaxf(su1, -clip), clip); g1 = fminf(fmaxf(g1, -clip), clip);
        }
        float v0 = live ? (su0 * g0) : 0.0f;
        float v1 = live ? (su1 * g1) : 0.0f;
        p[mr][hr][2*nt] = v0; p[mr][hr][2*nt+1] = v1;
        amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
      if (q4 == 0) s_amax[lr * 4 + wn] = amax;
    }
  }
  __syncthreads();
  float* sColOut = sP_col + (size_t)nTile * Mp_alloc;
  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      int lr = wm*32 + mr*16 + hr*8 + gr;
      int gr_out = mBase + lr;
      bool live = (gr_out < M);
      float amax = fmaxf(fmaxf(s_amax[lr*4+0], s_amax[lr*4+1]), fmaxf(s_amax[lr*4+2], s_amax[lr*4+3]));
      float mxC = fmaxf(amax, 1e-12f);
      float sc = live ? (mxC * (1.0f / 127.0f)) : 0.0f;
      float inv_s = live ? (127.0f * fast_rcp(mxC)) : 0.0f;
      uint32_t u0 = pack_s8x4_ptx(p[mr][hr][0]*inv_s, p[mr][hr][1]*inv_s, p[mr][hr][2]*inv_s, p[mr][hr][3]*inv_s);
      uint32_t u1 = pack_s8x4_ptx(p[mr][hr][4]*inv_s, p[mr][hr][5]*inv_s, p[mr][hr][6]*inv_s, p[mr][hr][7]*inv_s);
      uint32_t b0 = u0 & 0xFFFFu, b1 = u0 >> 16, b2 = u1 & 0xFFFFu, b3 = u1 >> 16;
      transpose4x4_q4(b0, b1, b2, b3, q4);
      uint2 out8;
      asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.x) : "r"(b0), "r"(b1));
      asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.y) : "r"(b2), "r"(b3));
      if (gr_out < Mp_alloc) {
        *reinterpret_cast<uint2*>(P_i8 + (size_t)gr_out * FFN_DIM + nBase + wn*32 + q4*8) = out8;
        if (wn == 0 && q4 == 0) sColOut[gr_out] = sc;
      }
    }
  }
}

// ============================================================================
// Trunk Kernel 3B1-G64 (v4.0): FUSED DUAL-FFN INT8 -> DIRECT GROUP-64 INT8!
// WM_W=BM/16, WN_W=1 -> each warp owns 16 rows x ALL 64 cols -> ZERO SMEM
// epilogue, ZERO barriers, 128-bit coalesced writes, column-major sP_col!
// Deletes standalone fp16ToInt8RowQuantKernel<FFN> AND improves unclipped b24 accuracy!
// ============================================================================
template<int C_DIM, int FFN_DIM, int BM, int WM_W, int MB, int STAGES, bool HAS_CLIP>
__global__ void __launch_bounds__(WM_W * 32, MB)
dualFfnGrp64Int8Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA,
  const int8_t* __restrict__ W_ug,
  const float*  __restrict__ sW_ug,
  int8_t* __restrict__ P_i8,
  float*  __restrict__ sP_col,
  int M, int Mp_alloc, float clip
) {
  constexpr int NTH = WM_W * 32;
  constexpr int A_VEC = (BM * 64) / 16;
  constexpr int W_VEC = (64 * 64) / 16;
  constexpr int A_FULL = A_VEC / NTH;
  constexpr int W_FULL = W_VEC / NTH;

  __shared__ __align__(16) struct {
    int8_t a[STAGES][BM * 64];
    int8_t wu[STAGES][64 * 64];
    int8_t wg[STAGES][64 * 64];
  } smem;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = FFN_DIM / 64;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mTile = firstM + (inGrp % gm), nTile = inGrp / gm;
  const int mBase = mTile * BM, nBase = nTile * 64;
  // v5.1 Interleaved W_ug [FFN/64, 2, 64, C]: W_up & W_gt adjacent per 64-col tile!
  const int8_t* W_up = W_ug + (size_t)nTile * 128 * C_DIM;
  const int8_t* W_gt = W_up + (size_t)64 * C_DIM;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (A_VEC == 512 && W_VEC == 256 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      int r1 = r0 + 64, sw1 = (r1 << 6) | ((c0 ^ (r1 & 3)) << 4);
      cp_async16(&smem.a[st][sw0],  A    + (size_t)(mBase + r0) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wu[st][sw0], W_up + (size_t)r0 * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.a[st][sw1],  A    + (size_t)(mBase + r1) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wg[st][sw0], W_gt + (size_t)r0 * C_DIM + kOff + (c0 << 4));
    } else if constexpr (A_VEC == 256 && W_VEC == 256 && NTH == 128) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 128, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ (r & 3)) << 4);
        cp_async16(&smem.a[st][sw],  A    + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wu[st][sw], W_up + (size_t)r * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wg[st][sw], W_gt + (size_t)r * C_DIM + kOff + (c << 4));
      }
    } else if constexpr (A_VEC == 384 && NTH == 192 && W_VEC == 256) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 192, r = idx >> 2, c = idx & 3;
        cp_async16(&smem.a[st][(r << 6) | ((c ^ (r & 3)) << 4)], A + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
      }
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      cp_async16(&smem.wu[st][sw0], W_up + (size_t)r0 * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wg[st][sw0], W_gt + (size_t)r0 * C_DIM + kOff + (c0 << 4));
      if (tid < 64) {
        int idx1 = tid + 192, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ (r1 & 3)) << 4);
        cp_async16(&smem.wu[st][sw1], W_up + (size_t)r1 * C_DIM + kOff + (c1 << 4));
        cp_async16(&smem.wg[st][sw1], W_gt + (size_t)r1 * C_DIM + kOff + (c1 << 4));
      }
    } else {
      #pragma unroll
      for (int i = 0; i < A_FULL; i++) {
        int idx = tid + i * NTH, r = idx >> 2, c = idx & 3;
        cp_async16(&smem.a[st][(r << 6) | ((c ^ (r & 3)) << 4)], A + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int i = 0; i < W_FULL; i++) {
        int idx = tid + i * NTH, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ (r & 3)) << 4);
        cp_async16(&smem.wu[st][sw], W_up + (size_t)r * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wg[st][sw], W_gt + (size_t)r * C_DIM + kOff + (c << 4));
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  int32_t accU[8][4], accG[8][4];
  #pragma unroll
  for (int nt = 0; nt < 8; nt++)
    #pragma unroll
    for (int k = 0; k < 4; k++) { accU[nt][k] = 0; accG[nt][k] = 0; }

  auto comp = [&](int cur) {
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      uint32_t aF[4];
      {
        int ar = warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
        int ac = kk * 2 + (lane >> 4);
        ldmatrix_x4(aF[0], aF[1], aF[2], aF[3], &smem.a[cur][(ar << 6) | ((ac ^ (ar & 3)) << 4)]);
      }
      uint32_t bu0[2], bu1[2], bg0[2], bg1[2];
      {
        int br = (lane >> 4) * 8 + (lane & 7);
        int bc = kk * 2 + ((lane >> 3) & 1);
        int sw = (br << 6) | ((bc ^ (br & 3)) << 4);
        ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][sw]);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][sw]);
      }
      #pragma unroll
      for (int ntp = 0; ntp < 4; ntp++) {
        mma_s8_16832(accU[2*ntp], aF, bu0);
        mma_s8_16832(accU[2*ntp+1], aF, bu1);
        if (ntp + 1 < 4) {
          int br = (2*(ntp+1) + (lane >> 4)) * 8 + (lane & 7);
          int bc = kk * 2 + ((lane >> 3) & 1);
          ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br << 6) | ((bc ^ (br & 3)) << 4)]);
        }
        mma_s8_16832(accG[2*ntp], aF, bg0);
        mma_s8_16832(accG[2*ntp+1], aF, bg1);
        if (ntp + 1 < 4) {
          int br = (2*(ntp+1) + (lane >> 4)) * 8 + (lane & 7);
          int bc = kk * 2 + ((lane >> 3) & 1);
          ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br << 6) | ((bc ^ (br & 3)) << 4)]);
        }
      }
    }
  };

  constexpr int KS = C_DIM / 64;
  if constexpr (STAGES == 3) {
    ld(0, 0); ld(1, 1);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
      else             asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
      comp(ks % 3);
    }
  } else {
    ld(0, 0);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      int cur = ks & 1;
      if (ks + 1 < KS) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
      else             { asm volatile("cp.async.wait_group 0;\n"); }
      __syncthreads();
      comp(cur);
      if (ks + 1 < KS) __syncthreads();
    }
  }

  // Group-64 INT8 Epilogue: ZERO SMEM, ZERO BARRIERS!
  #pragma unroll
  for (int hr = 0; hr < 2; hr++) {
    int global_r = mBase + warp * 16 + hr * 8 + gr;
    bool live = (global_r < M);
    float sa = live ? sA[global_r] : 0.0f;
    float p[16];
    float mx = 0.0f;
    #pragma unroll
    for (int nt = 0; nt < 8; nt++) {
      int c0 = nTile * 128 + nt * 8 + q4 * 2;
      float2 wu = __ldg(reinterpret_cast<const float2*>(sW_ug + c0));
      float2 wg = __ldg(reinterpret_cast<const float2*>(sW_ug + c0 + 64));
      float u0 = (float)accU[nt][hr*2] * sa * wu.x, u1 = (float)accU[nt][hr*2+1] * sa * wu.y;
      float g0 = (float)accG[nt][hr*2] * sa * wg.x, g1 = (float)accG[nt][hr*2+1] * sa * wg.y;
      float h0 = 0.5f * u0, h1 = 0.5f * u1;
      float su0 = fmaf(h0, fast_tanh(h0), h0), su1 = fmaf(h1, fast_tanh(h1), h1);
      if constexpr (HAS_CLIP) {
        su0 = fminf(fmaxf(su0, -clip), clip); g0 = fminf(fmaxf(g0, -clip), clip);
        su1 = fminf(fmaxf(su1, -clip), clip); g1 = fminf(fmaxf(g1, -clip), clip);
      }
      float v0 = live ? (su0 * g0) : 0.0f;
      float v1 = live ? (su1 * g1) : 0.0f;
      p[2*nt] = v0; p[2*nt+1] = v1;
      mx = fmaxf(mx, fmaxf(fabsf(v0), fabsf(v1)));
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
    float mxC = fmaxf(mx, 1e-12f);
    float sc = live ? (mxC * (1.0f / 127.0f)) : 0.0f;
    float inv_s = live ? (127.0f * fast_rcp(mxC)) : 0.0f;

    uint32_t x[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      x[k] = pack_s8x4_ptx(p[2*k]*inv_s, p[2*k+1]*inv_s, p[2*(k+4)]*inv_s, p[2*(k+4)+1]*inv_s);
    }
    transpose4x4_q4(x[0], x[1], x[2], x[3], q4);
    uint2 lo8, hi8;
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo8.x) : "r"(x[0]), "r"(x[1]));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(lo8.y) : "r"(x[2]), "r"(x[3]));
    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(hi8.x) : "r"(x[0]), "r"(x[1]));
    asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(hi8.y) : "r"(x[2]), "r"(x[3]));
    if (global_r < Mp_alloc) {
      int8_t* dst = P_i8 + (size_t)global_r * FFN_DIM + nBase;
      *reinterpret_cast<uint2*>(dst + q4 * 8)      = lo8;
      *reinterpret_cast<uint2*>(dst + 32 + q4 * 8) = hi8;
      if (q4 == 0) sP_col[(size_t)nTile * Mp_alloc + global_r] = sc;
    }
  }
}

// ============================================================================
// Trunk Kernel 3A-G32 (v6.4): Group-32 INT8 OUT GEMM (+Residual)
// Direct __ldg(sA_col) (ZERO s_sA SMEM -> unlocks 128x128 STAGES=3 MB=2!) +
// NTP-outer B-prefetch for ALL MR==2 (both NT=4 and NT=8)!
// ============================================================================
template<int K_DIM, int N_DIM, int BM, int BN, int WM_W, int WN_W, int STAGES, int MB = 2, int UNR = 4>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MB)
gemmOutGrp32Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA_col,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  int M, int Mp_alloc
) {
  constexpr int NTH = WM_W * WN_W * 32;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MR = WM / 16, NT = WN / 8;
  constexpr int A_VEC = (BM * 64) / 16, W_VEC = (BN * 64) / 16;
  __shared__ __align__(16) struct { int8_t a[STAGES][BM * 64]; int8_t w[STAGES][BN * 64]; } smem;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = (WN_W == 2) ? (warp >> 1) : ((WN_W == 4) ? (warp >> 2) : (warp / WN_W));
  const int wn = (WN_W == 2) ? (warp & 1)  : ((WN_W == 4) ? (warp & 3)  : (warp - wm * WN_W));

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = N_DIM / BN;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mTile = firstM + (inGrp % gm), nTile = inGrp / gm;
  const int mBase = mTile * BM, nBase = nTile * BN;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (A_VEC == 512 && NTH == 256 && W_VEC == 512) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 256, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ (r & 3)) << 4);
        cp_async16(&smem.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
        cp_async16(&smem.w[st][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (A_VEC == 256 && W_VEC == 512 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      int idx1 = tid + 256, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ (r1 & 3)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c1 << 4));
    } else if constexpr (A_VEC == 512 && W_VEC == 256 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      int idx1 = tid + 256, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ (r1 & 3)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c1 << 4));
    } else if constexpr (A_VEC == 256 && W_VEC == 384 && NTH == 192) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      int idx1 = tid + 192, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ (r1 & 3)) << 4);
      cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c1 << 4));
      if (tid < 64) cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c1 << 4));
    } else if constexpr (A_VEC == 256 && W_VEC == 256 && NTH == 128) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 128, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ (r & 3)) << 4);
        cp_async16(&smem.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
        cp_async16(&smem.w[st][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (A_VEC == 384 && W_VEC == 256 && NTH == 192) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      int idx1 = tid + 192, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ (r1 & 3)) << 4);
      cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c1 << 4));
      if (tid < 64) cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c1 << 4));
    } else {
      #pragma unroll
      for (int idx = tid; idx < A_VEC; idx += NTH) {
        int r = idx >> 2, c = idx & 3;
        cp_async16(&smem.a[st][(r << 6) | ((c ^ (r & 3)) << 4)], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int idx = tid; idx < W_VEC; idx += NTH) {
        int r = idx >> 2, c = idx & 3;
        cp_async16(&smem.w[st][(r << 6) | ((c ^ (r & 3)) << 4)], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float accF[MR][NT][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < NT; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) accF[mr][nt][k] = 0.0f;

  auto comp = [&](int cur, int ks) {
    if constexpr (MR == 2 && (NT == 4 || K_DIM == 256)) {
      int r00 = mBase + wm * WM + gr, r01 = r00 + 8, r10 = r00 + 16, r11 = r00 + 24;
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const float* sCol = sA_col + (size_t)(ks * 2 + kk) * Mp_alloc;
        float sa00 = (r00 < M) ? __ldg(sCol + r00) : 0.0f;
        float sa01 = (r01 < M) ? __ldg(sCol + r01) : 0.0f;
        float sa10 = (r10 < M) ? __ldg(sCol + r10) : 0.0f;
        float sa11 = (r11 < M) ? __ldg(sCol + r11) : 0.0f;
        uint32_t a0[4], a1[4], b[2][4];
        {
          int ar0 = wm * WM + ((lane >> 3) & 1) * 8 + (lane & 7), ac = kk * 2 + (lane >> 4);
          int ar1 = ar0 + 16;
          ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], &smem.a[cur][(ar0 << 6) | ((ac ^ (ar0 & 3)) << 4)]);
          ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], &smem.a[cur][(ar1 << 6) | ((ac ^ (ar1 & 3)) << 4)]);
          int br0 = wn * WN + (lane >> 4) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
          ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], &smem.w[cur][(br0 << 6) | ((bc ^ (br0 & 3)) << 4)]);
        }
        #pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
          int c = ntp & 1, nxt = c ^ 1;
          if (ntp + 1 < NT / 2) {
            int br = wn * WN + (2 * (ntp + 1) + (lane >> 4)) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
            ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3], &smem.w[cur][(br << 6) | ((bc ^ (br & 3)) << 4)]);
          }
          int32_t t00[4]={0,0,0,0}, t01[4]={0,0,0,0}, t10[4]={0,0,0,0}, t11[4]={0,0,0,0};
          mma_s8_16832(t00, a0, &b[c][0]); mma_s8_16832(t01, a0, &b[c][2]);
          mma_s8_16832(t10, a1, &b[c][0]); mma_s8_16832(t11, a1, &b[c][2]);
          accF[0][2*ntp][0]   = fmaf((float)t00[0], sa00, accF[0][2*ntp][0]);
          accF[0][2*ntp][1]   = fmaf((float)t00[1], sa00, accF[0][2*ntp][1]);
          accF[0][2*ntp][2]   = fmaf((float)t00[2], sa01, accF[0][2*ntp][2]);
          accF[0][2*ntp][3]   = fmaf((float)t00[3], sa01, accF[0][2*ntp][3]);
          accF[0][2*ntp+1][0] = fmaf((float)t01[0], sa00, accF[0][2*ntp+1][0]);
          accF[0][2*ntp+1][1] = fmaf((float)t01[1], sa00, accF[0][2*ntp+1][1]);
          accF[0][2*ntp+1][2] = fmaf((float)t01[2], sa01, accF[0][2*ntp+1][2]);
          accF[0][2*ntp+1][3] = fmaf((float)t01[3], sa01, accF[0][2*ntp+1][3]);
          accF[1][2*ntp][0]   = fmaf((float)t10[0], sa10, accF[1][2*ntp][0]);
          accF[1][2*ntp][1]   = fmaf((float)t10[1], sa10, accF[1][2*ntp][1]);
          accF[1][2*ntp][2]   = fmaf((float)t10[2], sa11, accF[1][2*ntp][2]);
          accF[1][2*ntp][3]   = fmaf((float)t10[3], sa11, accF[1][2*ntp][3]);
          accF[1][2*ntp+1][0] = fmaf((float)t11[0], sa10, accF[1][2*ntp+1][0]);
          accF[1][2*ntp+1][1] = fmaf((float)t11[1], sa10, accF[1][2*ntp+1][1]);
          accF[1][2*ntp+1][2] = fmaf((float)t11[2], sa11, accF[1][2*ntp+1][2]);
          accF[1][2*ntp+1][3] = fmaf((float)t11[3], sa11, accF[1][2*ntp+1][3]);
        }
      }
    } else {
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const float* sCol = sA_col + (size_t)(ks * 2 + kk) * Mp_alloc;
        uint32_t aF[MR][4];
        float sa0[MR], sa1[MR];
        #pragma unroll
        for (int mr = 0; mr < MR; mr++) {
          int ar = wm*WM + mr*16 + ((lane>>3)&1)*8 + (lane&7), ac = kk*2 + (lane>>4);
          ldmatrix_x4(aF[mr][0], aF[mr][1], aF[mr][2], aF[mr][3], &smem.a[cur][(ar<<6)|((ac^(ar&3))<<4)]);
          int gr0 = mBase + wm*WM + mr*16 + gr;
          sa0[mr] = (gr0 < M) ? __ldg(sCol + gr0) : 0.0f;
          sa1[mr] = (gr0 + 8 < M) ? __ldg(sCol + gr0 + 8) : 0.0f;
        }
        #pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
          int br = wn*WN + (2*ntp + (lane>>4))*8 + (lane&7), bc = kk*2 + ((lane>>3)&1);
          uint32_t b0[2], b1[2];
          ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], &smem.w[cur][(br<<6)|((bc^(br&3))<<4)]);
          #pragma unroll
          for (int mr = 0; mr < MR; mr++) {
            int32_t t0[4] = {0,0,0,0}, t1[4] = {0,0,0,0};
            mma_s8_16832(t0, aF[mr], b0);
            mma_s8_16832(t1, aF[mr], b1);
            accF[mr][2*ntp][0]   = fmaf((float)t0[0], sa0[mr], accF[mr][2*ntp][0]);
            accF[mr][2*ntp][1]   = fmaf((float)t0[1], sa0[mr], accF[mr][2*ntp][1]);
            accF[mr][2*ntp][2]   = fmaf((float)t0[2], sa1[mr], accF[mr][2*ntp][2]);
            accF[mr][2*ntp][3]   = fmaf((float)t0[3], sa1[mr], accF[mr][2*ntp][3]);
            accF[mr][2*ntp+1][0] = fmaf((float)t1[0], sa0[mr], accF[mr][2*ntp+1][0]);
            accF[mr][2*ntp+1][1] = fmaf((float)t1[1], sa0[mr], accF[mr][2*ntp+1][1]);
            accF[mr][2*ntp+1][2] = fmaf((float)t1[2], sa1[mr], accF[mr][2*ntp+1][2]);
            accF[mr][2*ntp+1][3] = fmaf((float)t1[3], sa1[mr], accF[mr][2*ntp+1][3]);
          }
        }
      }
    }
  };

  constexpr int KS = K_DIM / 64;
  if constexpr (STAGES == 3) {
    ld(0, 0); ld(1, 1);
    #pragma unroll UNR
    for (int ks = 0; ks < KS; ks++) {
      if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
      else             asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
      comp(ks % 3, ks);
    }
  } else {
    ld(0, 0);
    #pragma unroll UNR
    for (int ks = 0; ks < KS; ks++) {
      int cur = ks & 1;
      if (ks + 1 < KS) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
      else             { asm volatile("cp.async.wait_group 0;\n"); }
      __syncthreads();
      comp(cur, ks);
      if (ks + 1 < KS) __syncthreads();
    }
  }

  // v6.1 LOW_EP epilogue: per-g __ldg(sW) cuts gemmOutGrp32<384> spills 48 -> 16 B!
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    const int r0 = mBase + wm*WM + mr*16 + gr, r1 = r0 + 8;
    const uint32_t m0 = __ballot_sync(0xffffffff, r0 < M);
    const uint32_t m1 = __ballot_sync(0xffffffff, r1 < M);
    #pragma unroll
    for (int g = 0; g < NT / 4; g++) {
      const int colBase = nBase + wn*WN + g*32;
      float2 sw0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4*2));
      float2 sw1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4*2));
      float2 sw2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4*2));
      float2 sw3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4*2));
      if (r0 < M) {
        uint4 cur0 = *reinterpret_cast<const uint4*>(D + (size_t)r0 * N_DIM + colBase + q4*8);
        uint32_t v0 = pack_h2(accF[mr][4*g+0][0]*sw0.x, accF[mr][4*g+0][1]*sw0.y);
        uint32_t v1 = pack_h2(accF[mr][4*g+1][0]*sw1.x, accF[mr][4*g+1][1]*sw1.y);
        uint32_t v2 = pack_h2(accF[mr][4*g+2][0]*sw2.x, accF[mr][4*g+2][1]*sw2.y);
        uint32_t v3 = pack_h2(accF[mr][4*g+3][0]*sw3.x, accF[mr][4*g+3][1]*sw3.y);
        transpose4x4_q4_active(v0, v1, v2, v3, q4, m0);
        uint4 val = make_uint4(v0, v1, v2, v3);
        half2* vh = reinterpret_cast<half2*>(&val);
        const half2* ch = reinterpret_cast<const half2*>(&cur0);
        #pragma unroll
        for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
        *reinterpret_cast<uint4*>(D + (size_t)r0 * N_DIM + colBase + q4*8) = val;
      }
      if (r1 < M) {
        uint4 cur1 = *reinterpret_cast<const uint4*>(D + (size_t)r1 * N_DIM + colBase + q4*8);
        uint32_t v0 = pack_h2(accF[mr][4*g+0][2]*sw0.x, accF[mr][4*g+0][3]*sw0.y);
        uint32_t v1 = pack_h2(accF[mr][4*g+1][2]*sw1.x, accF[mr][4*g+1][3]*sw1.y);
        uint32_t v2 = pack_h2(accF[mr][4*g+2][2]*sw2.x, accF[mr][4*g+2][3]*sw2.y);
        uint32_t v3 = pack_h2(accF[mr][4*g+3][2]*sw3.x, accF[mr][4*g+3][3]*sw3.y);
        transpose4x4_q4_active(v0, v1, v2, v3, q4, m1);
        uint4 val = make_uint4(v0, v1, v2, v3);
        half2* vh = reinterpret_cast<half2*>(&val);
        const half2* ch = reinterpret_cast<const half2*>(&cur1);
        #pragma unroll
        for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
        *reinterpret_cast<uint4*>(D + (size_t)r1 * N_DIM + colBase + q4*8) = val;
      }
    }
  }
}

// ============================================================================
// Trunk Kernel 3A-G32-W16 (v6.3): 16-Warp (4x4) 1-CTA/SM Group-32 INT8 OUT GEMM
// ZERO spills on b24, beats 64x128 at M=8100 & M=14400 on both b36 & b24!
// ============================================================================
template<int C>
__global__ void __launch_bounds__(512, 1)
gemmOutGrp32W16Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA_col,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  int M, int Mp_alloc
) {
  __shared__ __align__(16) struct { int8_t a[3][128 * 64]; int8_t w[3][128 * 64]; } smem;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = C / 128;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mBase = (firstM + (inGrp % gm)) * 128, nBase = (inGrp / gm) * 128;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ (r & 3)) << 4);
    cp_async16(&smem.a[st][sw], A + (size_t)(mBase + r) * C + kOff + (c << 4));
    cp_async16(&smem.w[st][sw], W + (size_t)(nBase + r) * C + kOff + (c << 4));
    asm volatile("cp.async.commit_group;\n");
  };

  float accF[2][4][4];
  #pragma unroll
  for (int mr = 0; mr < 2; mr++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) accF[mr][nt][k] = 0.0f;

  auto comp = [&](int cur, int ks) {
    int r00 = mBase + wm * 32 + gr, r01 = r00 + 8, r10 = r00 + 16, r11 = r00 + 24;
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      const float* sCol = sA_col + (size_t)(ks * 2 + kk) * Mp_alloc;
      float sa00 = (r00 < M) ? __ldg(sCol + r00) : 0.0f;
      float sa01 = (r01 < M) ? __ldg(sCol + r01) : 0.0f;
      float sa10 = (r10 < M) ? __ldg(sCol + r10) : 0.0f;
      float sa11 = (r11 < M) ? __ldg(sCol + r11) : 0.0f;
      uint32_t a0[4], a1[4], b0[4], b1[4];
      {
        int ar0 = wm * 32 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = kk * 2 + (lane >> 4);
        int ar1 = ar0 + 16;
        ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], &smem.a[cur][(ar0 << 6) | ((ac ^ (ar0 & 3)) << 4)]);
        ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], &smem.a[cur][(ar1 << 6) | ((ac ^ (ar1 & 3)) << 4)]);
      }
      {
        int br0 = wn * 32 + (lane >> 4) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
        int br1 = br0 + 16;
        ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.w[cur][(br0 << 6) | ((bc ^ (br0 & 3)) << 4)]);
        ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &smem.w[cur][(br1 << 6) | ((bc ^ (br1 & 3)) << 4)]);
      }
      auto dp = [&](int ntp, const uint32_t b[4]) {
        int32_t t00[4]={0,0,0,0}, t01[4]={0,0,0,0}, t10[4]={0,0,0,0}, t11[4]={0,0,0,0};
        mma_s8_16832(t00, a0, &b[0]); mma_s8_16832(t01, a0, &b[2]);
        mma_s8_16832(t10, a1, &b[0]); mma_s8_16832(t11, a1, &b[2]);
        accF[0][2*ntp][0]   = fmaf((float)t00[0], sa00, accF[0][2*ntp][0]);
        accF[0][2*ntp][1]   = fmaf((float)t00[1], sa00, accF[0][2*ntp][1]);
        accF[0][2*ntp][2]   = fmaf((float)t00[2], sa01, accF[0][2*ntp][2]);
        accF[0][2*ntp][3]   = fmaf((float)t00[3], sa01, accF[0][2*ntp][3]);
        accF[0][2*ntp+1][0] = fmaf((float)t01[0], sa00, accF[0][2*ntp+1][0]);
        accF[0][2*ntp+1][1] = fmaf((float)t01[1], sa00, accF[0][2*ntp+1][1]);
        accF[0][2*ntp+1][2] = fmaf((float)t01[2], sa01, accF[0][2*ntp+1][2]);
        accF[0][2*ntp+1][3] = fmaf((float)t01[3], sa01, accF[0][2*ntp+1][3]);
        accF[1][2*ntp][0]   = fmaf((float)t10[0], sa10, accF[1][2*ntp][0]);
        accF[1][2*ntp][1]   = fmaf((float)t10[1], sa10, accF[1][2*ntp][1]);
        accF[1][2*ntp][2]   = fmaf((float)t10[2], sa11, accF[1][2*ntp][2]);
        accF[1][2*ntp][3]   = fmaf((float)t10[3], sa11, accF[1][2*ntp][3]);
        accF[1][2*ntp+1][0] = fmaf((float)t11[0], sa10, accF[1][2*ntp+1][0]);
        accF[1][2*ntp+1][1] = fmaf((float)t11[1], sa10, accF[1][2*ntp+1][1]);
        accF[1][2*ntp+1][2] = fmaf((float)t11[2], sa11, accF[1][2*ntp+1][2]);
        accF[1][2*ntp+1][3] = fmaf((float)t11[3], sa11, accF[1][2*ntp+1][3]);
      };
      dp(0, b0); dp(1, b1);
    }
  };

  constexpr int KS = C / 64;
  ld(0, 0); ld(1, 1);
  #pragma unroll
  for (int ks = 0; ks < KS; ks++) {
    if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
    else             asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
    if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
    comp(ks % 3, ks);
  }

  const int colBase = nBase + wn * 32;
  float2 w0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4 * 2));
  float2 w1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4 * 2));
  float2 w2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4 * 2));
  float2 w3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4 * 2));
  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    const int r0 = mBase + wm * 32 + mr * 16 + gr, r1 = r0 + 8;
    const uint32_t m0 = __ballot_sync(0xffffffff, r0 < M);
    const uint32_t m1 = __ballot_sync(0xffffffff, r1 < M);
    if (r0 < M) {
      uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r0 * C + colBase + q4 * 8);
      uint32_t v0 = pack_h2(accF[mr][0][0]*w0.x, accF[mr][0][1]*w0.y);
      uint32_t v1 = pack_h2(accF[mr][1][0]*w1.x, accF[mr][1][1]*w1.y);
      uint32_t v2 = pack_h2(accF[mr][2][0]*w2.x, accF[mr][2][1]*w2.y);
      uint32_t v3 = pack_h2(accF[mr][3][0]*w3.x, accF[mr][3][1]*w3.y);
      transpose4x4_q4_active(v0, v1, v2, v3, q4, m0);
      uint4 val = make_uint4(v0, v1, v2, v3);
      half2* vh = reinterpret_cast<half2*>(&val);
      const half2* ch = reinterpret_cast<const half2*>(&cur);
      #pragma unroll
      for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
      *reinterpret_cast<uint4*>(D + (size_t)r0 * C + colBase + q4 * 8) = val;
    }
    if (r1 < M) {
      uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r1 * C + colBase + q4 * 8);
      uint32_t v0 = pack_h2(accF[mr][0][2]*w0.x, accF[mr][0][3]*w0.y);
      uint32_t v1 = pack_h2(accF[mr][1][2]*w1.x, accF[mr][1][3]*w1.y);
      uint32_t v2 = pack_h2(accF[mr][2][2]*w2.x, accF[mr][2][3]*w2.y);
      uint32_t v3 = pack_h2(accF[mr][3][2]*w3.x, accF[mr][3][3]*w3.y);
      transpose4x4_q4_active(v0, v1, v2, v3, q4, m1);
      uint4 val = make_uint4(v0, v1, v2, v3);
      half2* vh = reinterpret_cast<half2*>(&val);
      const half2* ch = reinterpret_cast<const half2*>(&cur);
      #pragma unroll
      for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
      *reinterpret_cast<uint4*>(D + (size_t)r1 * C + colBase + q4 * 8) = val;
    }
  }
}

// ============================================================================
// Trunk Kernel 3A-G64 (v6.4): Group-64 INT8 DOWN GEMM (+Residual)
// NTP-OUTER + B-PREFETCH for BOTH NT=4 AND NT=8 (128x128 s2 UNR=1 -> 24 B STACK,
// -2.83 us/L on b36 15x15 B=64 and -9.27 us/L on b36 19x19 B=64!!).
// ============================================================================
template<int K_DIM, int N_DIM, int BM, int BN, int WM_W, int WN_W, int STAGES, int MB = 2, int UNR = 16>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MB)
gemmDnGrp64Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA_col,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  int M, int Mp_alloc
) {
  constexpr int NTH = WM_W * WN_W * 32;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MR = WM / 16, NT = WN / 8;
  constexpr int A_VEC = (BM * 64) / 16, W_VEC = (BN * 64) / 16;
  __shared__ __align__(16) struct { int8_t a[STAGES][BM * 64]; int8_t w[STAGES][BN * 64]; } smem;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = (WN_W == 2) ? (warp >> 1) : ((WN_W == 4) ? (warp >> 2) : (warp / WN_W));
  const int wn = (WN_W == 2) ? (warp & 1)  : ((WN_W == 4) ? (warp & 3)  : (warp - wm * WN_W));

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = N_DIM / BN;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mTile = firstM + (inGrp % gm), nTile = inGrp / gm;
  const int mBase = mTile * BM, nBase = nTile * BN;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (A_VEC == 512 && W_VEC == 512 && NTH == 256) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 256, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ (r & 3)) << 4);
        cp_async16(&smem.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
        cp_async16(&smem.w[st][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (A_VEC == 512 && W_VEC == 384 && NTH == 384) {
      int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ (r & 3)) << 4);
      cp_async16(&smem.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      cp_async16(&smem.w[st][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      if (tid < 128) {
        int idx = tid + 384, r2 = idx >> 2, c2 = idx & 3, sw2 = (r2 << 6) | ((c2 ^ (r2 & 3)) << 4);
        cp_async16(&smem.a[st][sw2], A + (size_t)(mBase + r2) * K_DIM + kOff + (c2 << 4));
      }
    } else if constexpr (A_VEC == 256 && W_VEC == 512 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      int idx1 = tid + 256, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ (r1 & 3)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c1 << 4));
    } else if constexpr (A_VEC == 512 && W_VEC == 256 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      int idx1 = tid + 256, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ (r1 & 3)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c1 << 4));
    } else if constexpr (A_VEC == 256 && W_VEC == 384 && NTH == 192) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      int idx1 = tid + 192, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ (r1 & 3)) << 4);
      cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c1 << 4));
      if (tid < 64) cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c1 << 4));
    } else if constexpr (A_VEC == 256 && W_VEC == 256 && NTH == 128) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int idx = tid + i * 128, r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ (r & 3)) << 4);
        cp_async16(&smem.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
        cp_async16(&smem.w[st][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
    } else if constexpr (A_VEC == 384 && W_VEC == 256 && NTH == 192) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      int idx1 = tid + 192, r1 = idx1 >> 2, c1 = idx1 & 3, sw1 = (r1 << 6) | ((c1 ^ (r1 & 3)) << 4);
      cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c1 << 4));
      if (tid < 64) cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c1 << 4));
    } else {
      #pragma unroll
      for (int idx = tid; idx < A_VEC; idx += NTH) {
        int r = idx >> 2, c = idx & 3;
        cp_async16(&smem.a[st][(r << 6) | ((c ^ (r & 3)) << 4)], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int idx = tid; idx < W_VEC; idx += NTH) {
        int r = idx >> 2, c = idx & 3;
        cp_async16(&smem.w[st][(r << 6) | ((c ^ (r & 3)) << 4)], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float accF[MR][NT][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < NT; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) accF[mr][nt][k] = 0.0f;

  auto comp = [&](int cur, int ks) {
    const float* sCol = sA_col + (size_t)ks * Mp_alloc;
    if constexpr (MR == 2 && (NT == 4 || STAGES == 2)) {
      // v6.5 NTP-OUTER + B-PREFETCH for NT==4 (0 spills) and 128x128 s2 (24 B stack); s3 uses low-reg path!
      int r00 = mBase + wm * WM + gr, r01 = r00 + 8, r10 = r00 + 16, r11 = r00 + 24;
      float sa00 = (r00 < M) ? __ldg(sCol + r00) : 0.0f;
      float sa01 = (r01 < M) ? __ldg(sCol + r01) : 0.0f;
      float sa10 = (r10 < M) ? __ldg(sCol + r10) : 0.0f;
      float sa11 = (r11 < M) ? __ldg(sCol + r11) : 0.0f;
      uint32_t aF[2][2][4];
      #pragma unroll
      for (int kk = 0; kk < 2; kk++)
        #pragma unroll
        for (int mr = 0; mr < 2; mr++) {
          int ar = wm * WM + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = kk * 2 + (lane >> 4);
          ldmatrix_x4(aF[kk][mr][0], aF[kk][mr][1], aF[kk][mr][2], aF[kk][mr][3], &smem.a[cur][(ar << 6) | ((ac ^ (ar & 3)) << 4)]);
        }
      uint32_t b0[4], b1[4];
      {
        int br = wn * WN + (lane >> 4) * 8 + (lane & 7), bc0 = ((lane >> 3) & 1);
        ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.w[cur][(br << 6) | ((bc0 ^ (br & 3)) << 4)]);
      }
      #pragma unroll
      for (int ntp = 0; ntp < NT / 2; ntp++) {
        int br = wn * WN + (2 * ntp + (lane >> 4)) * 8 + (lane & 7), bc1 = 2 + ((lane >> 3) & 1);
        ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &smem.w[cur][(br << 6) | ((bc1 ^ (br & 3)) << 4)]);
        int32_t t00[4]={0,0,0,0}, t01[4]={0,0,0,0}, t10[4]={0,0,0,0}, t11[4]={0,0,0,0};
        mma_s8_16832(t00, aF[0][0], &b0[0]); mma_s8_16832(t01, aF[0][0], &b0[2]);
        mma_s8_16832(t10, aF[0][1], &b0[0]); mma_s8_16832(t11, aF[0][1], &b0[2]);
        if (ntp + 1 < NT / 2) {
          int brN = wn * WN + (2 * (ntp + 1) + (lane >> 4)) * 8 + (lane & 7), bc0 = ((lane >> 3) & 1);
          ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.w[cur][(brN << 6) | ((bc0 ^ (brN & 3)) << 4)]);
        }
        mma_s8_16832(t00, aF[1][0], &b1[0]); mma_s8_16832(t01, aF[1][0], &b1[2]);
        mma_s8_16832(t10, aF[1][1], &b1[0]); mma_s8_16832(t11, aF[1][1], &b1[2]);
        accF[0][2*ntp][0]   = fmaf((float)t00[0], sa00, accF[0][2*ntp][0]);
        accF[0][2*ntp][1]   = fmaf((float)t00[1], sa00, accF[0][2*ntp][1]);
        accF[0][2*ntp][2]   = fmaf((float)t00[2], sa01, accF[0][2*ntp][2]);
        accF[0][2*ntp][3]   = fmaf((float)t00[3], sa01, accF[0][2*ntp][3]);
        accF[0][2*ntp+1][0] = fmaf((float)t01[0], sa00, accF[0][2*ntp+1][0]);
        accF[0][2*ntp+1][1] = fmaf((float)t01[1], sa00, accF[0][2*ntp+1][1]);
        accF[0][2*ntp+1][2] = fmaf((float)t01[2], sa01, accF[0][2*ntp+1][2]);
        accF[0][2*ntp+1][3] = fmaf((float)t01[3], sa01, accF[0][2*ntp+1][3]);
        accF[1][2*ntp][0]   = fmaf((float)t10[0], sa10, accF[1][2*ntp][0]);
        accF[1][2*ntp][1]   = fmaf((float)t10[1], sa10, accF[1][2*ntp][1]);
        accF[1][2*ntp][2]   = fmaf((float)t10[2], sa11, accF[1][2*ntp][2]);
        accF[1][2*ntp][3]   = fmaf((float)t10[3], sa11, accF[1][2*ntp][3]);
        accF[1][2*ntp+1][0] = fmaf((float)t11[0], sa10, accF[1][2*ntp+1][0]);
        accF[1][2*ntp+1][1] = fmaf((float)t11[1], sa10, accF[1][2*ntp+1][1]);
        accF[1][2*ntp+1][2] = fmaf((float)t11[2], sa11, accF[1][2*ntp+1][2]);
        accF[1][2*ntp+1][3] = fmaf((float)t11[3], sa11, accF[1][2*ntp+1][3]);
      }
    } else {
      #pragma unroll
      for (int mr = 0; mr < MR; mr++) {
        uint32_t aF[2][4];
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
          int ar = wm*WM + mr*16 + ((lane>>3)&1)*8 + (lane&7), ac = kk*2 + (lane>>4);
          ldmatrix_x4(aF[kk][0], aF[kk][1], aF[kk][2], aF[kk][3], &smem.a[cur][(ar<<6)|((ac^(ar&3))<<4)]);
        }
        int gr0 = mBase + wm*WM + mr*16 + gr;
        float sa0 = (gr0 < M) ? __ldg(sCol + gr0) : 0.0f;
        float sa1 = (gr0 + 8 < M) ? __ldg(sCol + gr0 + 8) : 0.0f;
        #pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
          int32_t t0[4] = {0,0,0,0}, t1[4] = {0,0,0,0};
          #pragma unroll
          for (int kk = 0; kk < 2; kk++) {
            int br = wn*WN + (2*ntp + (lane>>4))*8 + (lane&7), bc = kk*2 + ((lane>>3)&1);
            uint32_t b0[2], b1[2];
            ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], &smem.w[cur][(br<<6)|((bc^(br&3))<<4)]);
            mma_s8_16832(t0, aF[kk], b0);
            mma_s8_16832(t1, aF[kk], b1);
          }
          accF[mr][2*ntp][0]   = fmaf((float)t0[0], sa0, accF[mr][2*ntp][0]);
          accF[mr][2*ntp][1]   = fmaf((float)t0[1], sa0, accF[mr][2*ntp][1]);
          accF[mr][2*ntp][2]   = fmaf((float)t0[2], sa1, accF[mr][2*ntp][2]);
          accF[mr][2*ntp][3]   = fmaf((float)t0[3], sa1, accF[mr][2*ntp][3]);
          accF[mr][2*ntp+1][0] = fmaf((float)t1[0], sa0, accF[mr][2*ntp+1][0]);
          accF[mr][2*ntp+1][1] = fmaf((float)t1[1], sa0, accF[mr][2*ntp+1][1]);
          accF[mr][2*ntp+1][2] = fmaf((float)t1[2], sa1, accF[mr][2*ntp+1][2]);
          accF[mr][2*ntp+1][3] = fmaf((float)t1[3], sa1, accF[mr][2*ntp+1][3]);
        }
      }
    }
  };

  constexpr int KS = K_DIM / 64;
  if constexpr (STAGES == 3) {
    ld(0, 0); ld(1, 1);
    #pragma unroll UNR
    for (int ks = 0; ks < KS; ks++) {
      if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
      else             asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
      comp(ks % 3, ks);
    }
  } else {
    ld(0, 0);
    #pragma unroll UNR
    for (int ks = 0; ks < KS; ks++) {
      int cur = ks & 1;
      if (ks + 1 < KS) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
      else             { asm volatile("cp.async.wait_group 0;\n"); }
      __syncthreads();
      comp(cur, ks);
      if (ks + 1 < KS) __syncthreads();
    }
  }

  // v5.0 LOW_REG epilogue: on-the-fly __ldg(sW) & sequential r0/r1 residual load cuts gemmDnGrp64 spills (184 -> 32-64 B)!
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    const int r0 = mBase + wm*WM + mr*16 + gr, r1 = r0 + 8;
    const uint32_t m0 = __ballot_sync(0xffffffff, r0 < M);
    const uint32_t m1 = __ballot_sync(0xffffffff, r1 < M);
    if (r0 < M) {
      #pragma unroll
      for (int g = 0; g < NT / 4; g++) {
        const int colBase = nBase + wn*WN + g*32;
        uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r0 * N_DIM + colBase + q4*8);
        float2 w0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4*2));
        float2 w1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4*2));
        float2 w2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4*2));
        float2 w3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4*2));
        uint32_t v0 = pack_h2(accF[mr][4*g+0][0]*w0.x, accF[mr][4*g+0][1]*w0.y);
        uint32_t v1 = pack_h2(accF[mr][4*g+1][0]*w1.x, accF[mr][4*g+1][1]*w1.y);
        uint32_t v2 = pack_h2(accF[mr][4*g+2][0]*w2.x, accF[mr][4*g+2][1]*w2.y);
        uint32_t v3 = pack_h2(accF[mr][4*g+3][0]*w3.x, accF[mr][4*g+3][1]*w3.y);
        transpose4x4_q4_active(v0, v1, v2, v3, q4, m0);
        uint4 val = make_uint4(v0, v1, v2, v3);
        half2* vh = reinterpret_cast<half2*>(&val);
        const half2* ch = reinterpret_cast<const half2*>(&cur);
        #pragma unroll
        for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
        *reinterpret_cast<uint4*>(D + (size_t)r0 * N_DIM + colBase + q4*8) = val;
      }
    }
    if (r1 < M) {
      #pragma unroll
      for (int g = 0; g < NT / 4; g++) {
        const int colBase = nBase + wn*WN + g*32;
        uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r1 * N_DIM + colBase + q4*8);
        float2 w0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4*2));
        float2 w1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4*2));
        float2 w2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4*2));
        float2 w3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4*2));
        uint32_t v0 = pack_h2(accF[mr][4*g+0][2]*w0.x, accF[mr][4*g+0][3]*w0.y);
        uint32_t v1 = pack_h2(accF[mr][4*g+1][2]*w1.x, accF[mr][4*g+1][3]*w1.y);
        uint32_t v2 = pack_h2(accF[mr][4*g+2][2]*w2.x, accF[mr][4*g+2][3]*w2.y);
        uint32_t v3 = pack_h2(accF[mr][4*g+3][2]*w3.x, accF[mr][4*g+3][3]*w3.y);
        transpose4x4_q4_active(v0, v1, v2, v3, q4, m1);
        uint4 val = make_uint4(v0, v1, v2, v3);
        half2* vh = reinterpret_cast<half2*>(&val);
        const half2* ch = reinterpret_cast<const half2*>(&cur);
        #pragma unroll
        for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
        *reinterpret_cast<uint4*>(D + (size_t)r1 * N_DIM + colBase + q4*8) = val;
      }
    }
  }
}

// ============================================================================
// Trunk Kernel 3A-G64-W16 (v6.0): 16-Warp (4x4) 1-CTA/SM Group-64 INT8 DOWN GEMM
// Only 32 accF regs -> 8 B STACK, NTP-outer halves W ldmatrix + prefetches b0/b1!
// Ideal for 1-wave regimes (e.g. b24 15x15 B=32: 114 CTAs = 1.00 wave of 114 SMs!)
// ============================================================================
template<int K_DIM, int N_DIM>
__global__ void __launch_bounds__(512, 1)
gemmDnGrp64W16Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA_col,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  int M, int Mp_alloc
) {
  __shared__ __align__(16) struct { int8_t a[3][128 * 64]; int8_t w[3][128 * 64]; } smem;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = N_DIM / 128;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mBase = (firstM + (inGrp % gm)) * 128, nBase = (inGrp / gm) * 128;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    int r = tid >> 2, c = tid & 3, sw = (r << 6) | ((c ^ (r & 3)) << 4);
    cp_async16(&smem.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
    cp_async16(&smem.w[st][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
    asm volatile("cp.async.commit_group;\n");
  };

  float accF[2][4][4];
  #pragma unroll
  for (int mr = 0; mr < 2; mr++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) accF[mr][nt][k] = 0.0f;

  auto comp = [&](int cur, int ks) {
    const float* sCol = sA_col + (size_t)ks * Mp_alloc;
    int r00 = mBase + wm * 32 + gr, r01 = r00 + 8, r10 = r00 + 16, r11 = r00 + 24;
    float sa00 = (r00 < M) ? __ldg(sCol + r00) : 0.0f;
    float sa01 = (r01 < M) ? __ldg(sCol + r01) : 0.0f;
    float sa10 = (r10 < M) ? __ldg(sCol + r10) : 0.0f;
    float sa11 = (r11 < M) ? __ldg(sCol + r11) : 0.0f;
    uint32_t aF[2][2][4];
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      #pragma unroll
      for (int mr = 0; mr < 2; mr++) {
        int ar = wm * 32 + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = kk * 2 + (lane >> 4);
        ldmatrix_x4(aF[kk][mr][0], aF[kk][mr][1], aF[kk][mr][2], aF[kk][mr][3], &smem.a[cur][(ar << 6) | ((ac ^ (ar & 3)) << 4)]);
      }
    }
    uint32_t b0[4], b1[4];
    {
      int br = wn * 32 + (lane >> 4) * 8 + (lane & 7), bc0 = ((lane >> 3) & 1);
      ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.w[cur][(br << 6) | ((bc0 ^ (br & 3)) << 4)]);
    }
    #pragma unroll
    for (int ntp = 0; ntp < 2; ntp++) {
      int br = wn * 32 + (2 * ntp + (lane >> 4)) * 8 + (lane & 7), bc1 = 2 + ((lane >> 3) & 1);
      ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &smem.w[cur][(br << 6) | ((bc1 ^ (br & 3)) << 4)]);
      int32_t t00[4]={0,0,0,0}, t01[4]={0,0,0,0}, t10[4]={0,0,0,0}, t11[4]={0,0,0,0};
      mma_s8_16832(t00, aF[0][0], &b0[0]); mma_s8_16832(t01, aF[0][0], &b0[2]);
      mma_s8_16832(t10, aF[0][1], &b0[0]); mma_s8_16832(t11, aF[0][1], &b0[2]);
      if (ntp == 0) {
        int brN = wn * 32 + (2 + (lane >> 4)) * 8 + (lane & 7), bc0 = ((lane >> 3) & 1);
        ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.w[cur][(brN << 6) | ((bc0 ^ (brN & 3)) << 4)]);
      }
      mma_s8_16832(t00, aF[1][0], &b1[0]); mma_s8_16832(t01, aF[1][0], &b1[2]);
      mma_s8_16832(t10, aF[1][1], &b1[0]); mma_s8_16832(t11, aF[1][1], &b1[2]);
      accF[0][2*ntp][0]   = fmaf((float)t00[0], sa00, accF[0][2*ntp][0]);
      accF[0][2*ntp][1]   = fmaf((float)t00[1], sa00, accF[0][2*ntp][1]);
      accF[0][2*ntp][2]   = fmaf((float)t00[2], sa01, accF[0][2*ntp][2]);
      accF[0][2*ntp][3]   = fmaf((float)t00[3], sa01, accF[0][2*ntp][3]);
      accF[0][2*ntp+1][0] = fmaf((float)t01[0], sa00, accF[0][2*ntp+1][0]);
      accF[0][2*ntp+1][1] = fmaf((float)t01[1], sa00, accF[0][2*ntp+1][1]);
      accF[0][2*ntp+1][2] = fmaf((float)t01[2], sa01, accF[0][2*ntp+1][2]);
      accF[0][2*ntp+1][3] = fmaf((float)t01[3], sa01, accF[0][2*ntp+1][3]);
      accF[1][2*ntp][0]   = fmaf((float)t10[0], sa10, accF[1][2*ntp][0]);
      accF[1][2*ntp][1]   = fmaf((float)t10[1], sa10, accF[1][2*ntp][1]);
      accF[1][2*ntp][2]   = fmaf((float)t10[2], sa11, accF[1][2*ntp][2]);
      accF[1][2*ntp][3]   = fmaf((float)t10[3], sa11, accF[1][2*ntp][3]);
      accF[1][2*ntp+1][0] = fmaf((float)t11[0], sa10, accF[1][2*ntp+1][0]);
      accF[1][2*ntp+1][1] = fmaf((float)t11[1], sa10, accF[1][2*ntp+1][1]);
      accF[1][2*ntp+1][2] = fmaf((float)t11[2], sa11, accF[1][2*ntp+1][2]);
      accF[1][2*ntp+1][3] = fmaf((float)t11[3], sa11, accF[1][2*ntp+1][3]);
    }
  };

  constexpr int KS = K_DIM / 64;
  ld(0, 0); ld(1, 1);
  #pragma unroll 16
  for (int ks = 0; ks < KS; ks++) {
    if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
    else             asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
    if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
    comp(ks % 3, ks);
  }

  const int colBase = nBase + wn * 32;
  float2 w0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4 * 2));
  float2 w1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4 * 2));
  float2 w2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4 * 2));
  float2 w3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4 * 2));
  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    const int r0 = mBase + wm * 32 + mr * 16 + gr, r1 = r0 + 8;
    const uint32_t m0 = __ballot_sync(0xffffffff, r0 < M);
    const uint32_t m1 = __ballot_sync(0xffffffff, r1 < M);
    if (r0 < M) {
      uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r0 * N_DIM + colBase + q4 * 8);
      uint32_t v0 = pack_h2(accF[mr][0][0]*w0.x, accF[mr][0][1]*w0.y);
      uint32_t v1 = pack_h2(accF[mr][1][0]*w1.x, accF[mr][1][1]*w1.y);
      uint32_t v2 = pack_h2(accF[mr][2][0]*w2.x, accF[mr][2][1]*w2.y);
      uint32_t v3 = pack_h2(accF[mr][3][0]*w3.x, accF[mr][3][1]*w3.y);
      transpose4x4_q4_active(v0, v1, v2, v3, q4, m0);
      uint4 val = make_uint4(v0, v1, v2, v3);
      half2* vh = reinterpret_cast<half2*>(&val);
      const half2* ch = reinterpret_cast<const half2*>(&cur);
      #pragma unroll
      for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
      *reinterpret_cast<uint4*>(D + (size_t)r0 * N_DIM + colBase + q4 * 8) = val;
    }
    if (r1 < M) {
      uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r1 * N_DIM + colBase + q4 * 8);
      uint32_t v0 = pack_h2(accF[mr][0][2]*w0.x, accF[mr][0][3]*w0.y);
      uint32_t v1 = pack_h2(accF[mr][1][2]*w1.x, accF[mr][1][3]*w1.y);
      uint32_t v2 = pack_h2(accF[mr][2][2]*w2.x, accF[mr][2][3]*w2.y);
      uint32_t v3 = pack_h2(accF[mr][3][2]*w3.x, accF[mr][3][3]*w3.y);
      transpose4x4_q4_active(v0, v1, v2, v3, q4, m1);
      uint4 val = make_uint4(v0, v1, v2, v3);
      half2* vh = reinterpret_cast<half2*>(&val);
      const half2* ch = reinterpret_cast<const half2*>(&cur);
      #pragma unroll
      for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
      *reinterpret_cast<uint4*>(D + (size_t)r1 * N_DIM + colBase + q4 * 8) = val;
    }
  }
}

// ============================================================================
// Trunk Kernel 3A-G128 (v6.7): Group-128 INT8 DOWN GEMM (+Residual)
// Accumulates TWO K=64 stages (K=128) in int32_t with b0/b1 ldmatrix prefetch
// before ONE FP32 scale flush -> halves I2F+FFMA CUDA-core work (-12% to -21%!)
// ============================================================================
template<int K_DIM, int N_DIM, int BM, int BN, int WM_W, int WN_W, int STAGES, int MB>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MB)
gemmDnGrp128Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA_col,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  int M, int Mp_alloc
) {
  constexpr int NTH = WM_W * WN_W * 32;
  constexpr int WM = BM / WM_W, WN = BN / WN_W;
  __shared__ __align__(16) struct { int8_t a[STAGES][BM * 64]; int8_t w[STAGES][BN * 64]; } smem;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = (WN_W == 2) ? (warp >> 1) : ((WN_W == 4) ? (warp >> 2) : (warp / WN_W));
  const int wn = (WN_W == 2) ? (warp & 1)  : ((WN_W == 4) ? (warp & 3)  : (warp - wm * WN_W));

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = N_DIM / BN;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mBase = (firstM + (inGrp % gm)) * BM, nBase = (inGrp / gm) * BN;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (BM == 64 && BN == 128 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      int r1 = r0 + 64, sw1 = (r1 << 6) | ((c0 ^ (r1 & 3)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c0 << 4));
    } else if constexpr (BM == 128 && BN == 64 && NTH == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      int r1 = r0 + 64, sw1 = (r1 << 6) | ((c0 ^ (r1 & 3)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c0 << 4));
    } else if constexpr (BM == 64 && BN == 96 && NTH == 192) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      int r1 = (tid + 192) >> 2, sw1 = (r1 << 6) | ((c0 ^ (r1 & 3)) << 4);
      cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c0 << 4));
      if (tid < 64) cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c0 << 4));
    } else if constexpr (BM == 96 && BN == 64 && NTH == 192) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      cp_async16(&smem.a[st][sw0], A + (size_t)(mBase + r0) * K_DIM + kOff + (c0 << 4));
      cp_async16(&smem.w[st][sw0], W + (size_t)(nBase + r0) * K_DIM + kOff + (c0 << 4));
      int r1 = (tid + 192) >> 2, sw1 = (r1 << 6) | ((c0 ^ (r1 & 3)) << 4);
      cp_async16(&smem.a[st][sw1], A + (size_t)(mBase + r1) * K_DIM + kOff + (c0 << 4));
      if (tid < 64) cp_async16(&smem.w[st][sw1], W + (size_t)(nBase + r1) * K_DIM + kOff + (c0 << 4));
    } else if constexpr (BM == 64 && BN == 64 && NTH == 128) {
      #pragma unroll
      for (int i = 0; i < 2; i++) {
        int r = (tid + i * 128) >> 2, c = tid & 3, sw = (r << 6) | ((c ^ (r & 3)) << 4);
        cp_async16(&smem.a[st][sw], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
        cp_async16(&smem.w[st][sw], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
      }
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
      int ar0 = wm*WM + ((lane>>3)&1)*8 + (lane&7), ar1 = ar0 + 16, ac = (lane>>4);
      ldmatrix_x4(aF[0][0], aF[0][1], aF[0][2], aF[0][3], &smem.a[cur][(ar0<<6)|((ac^(ar0&3))<<4)]);
      ldmatrix_x4(aF[1][0], aF[1][1], aF[1][2], aF[1][3], &smem.a[cur][(ar1<<6)|((ac^(ar1&3))<<4)]);
      int br0 = wn*WN + (lane>>4)*8 + (lane&7), bc = ((lane>>3)&1);
      ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.w[cur][(br0<<6)|((bc^(br0&3))<<4)]);
    }
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      {
        int br1 = wn*WN + (2 + (lane>>4))*8 + (lane&7), bc = kk*2 + ((lane>>3)&1);
        ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &smem.w[cur][(br1<<6)|((bc^(br1&3))<<4)]);
      }
      mma_s8_16832(accI[0][0], aF[0], &b0[0]); mma_s8_16832(accI[0][1], aF[0], &b0[2]);
      mma_s8_16832(accI[1][0], aF[1], &b0[0]); mma_s8_16832(accI[1][1], aF[1], &b0[2]);
      if (kk == 0) {
        int br0 = wn*WN + (lane>>4)*8 + (lane&7), bc = 2 + ((lane>>3)&1);
        ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.w[cur][(br0<<6)|((bc^(br0&3))<<4)]);
      }
      mma_s8_16832(accI[0][2], aF[0], &b1[0]); mma_s8_16832(accI[0][3], aF[0], &b1[2]);
      if (kk == 0) {
        int ar0 = wm*WM + ((lane>>3)&1)*8 + (lane&7), ac = 2 + (lane>>4);
        ldmatrix_x4(aF[0][0], aF[0][1], aF[0][2], aF[0][3], &smem.a[cur][(ar0<<6)|((ac^(ar0&3))<<4)]);
      }
      mma_s8_16832(accI[1][2], aF[1], &b1[0]); mma_s8_16832(accI[1][3], aF[1], &b1[2]);
      if (kk == 0) {
        int ar1 = wm*WM + 16 + ((lane>>3)&1)*8 + (lane&7), ac = 2 + (lane>>4);
        ldmatrix_x4(aF[1][0], aF[1][1], aF[1][2], aF[1][3], &smem.a[cur][(ar1<<6)|((ac^(ar1&3))<<4)]);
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

  ld(0, 0); ld(1, 1);
  #pragma unroll 8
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

    if (ks1 + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
    else              asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
    if (ks1 + 2 < KS) ld((ks1 + 2) % 3, ks1 + 2);
    comp_k64(ks1 % 3);
    flush128(g);
  }

  const int colBase = nBase + wn * 32;
  float2 w0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4 * 2));
  float2 w1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4 * 2));
  float2 w2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4 * 2));
  float2 w3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4 * 2));
  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    const int r0 = mBase + wm * WM + mr * 16 + gr, r1 = r0 + 8;
    const uint32_t m0 = __ballot_sync(0xffffffff, r0 < M);
    const uint32_t m1 = __ballot_sync(0xffffffff, r1 < M);
    if (r0 < M) {
      uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r0 * N_DIM + colBase + q4 * 8);
      uint32_t v0 = pack_h2(accF[mr][0][0]*w0.x, accF[mr][0][1]*w0.y);
      uint32_t v1 = pack_h2(accF[mr][1][0]*w1.x, accF[mr][1][1]*w1.y);
      uint32_t v2 = pack_h2(accF[mr][2][0]*w2.x, accF[mr][2][1]*w2.y);
      uint32_t v3 = pack_h2(accF[mr][3][0]*w3.x, accF[mr][3][1]*w3.y);
      transpose4x4_q4_active(v0, v1, v2, v3, q4, m0);
      uint4 val = make_uint4(v0, v1, v2, v3);
      half2* vh = reinterpret_cast<half2*>(&val);
      const half2* ch = reinterpret_cast<const half2*>(&cur);
      #pragma unroll
      for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
      *reinterpret_cast<uint4*>(D + (size_t)r0 * N_DIM + colBase + q4 * 8) = val;
    }
    if (r1 < M) {
      uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)r1 * N_DIM + colBase + q4 * 8);
      uint32_t v0 = pack_h2(accF[mr][0][2]*w0.x, accF[mr][0][3]*w0.y);
      uint32_t v1 = pack_h2(accF[mr][1][2]*w1.x, accF[mr][1][3]*w1.y);
      uint32_t v2 = pack_h2(accF[mr][2][2]*w2.x, accF[mr][2][3]*w2.y);
      uint32_t v3 = pack_h2(accF[mr][3][2]*w3.x, accF[mr][3][3]*w3.y);
      transpose4x4_q4_active(v0, v1, v2, v3, q4, m1);
      uint4 val = make_uint4(v0, v1, v2, v3);
      half2* vh = reinterpret_cast<half2*>(&val);
      const half2* ch = reinterpret_cast<const half2*>(&cur);
      #pragma unroll
      for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
      *reinterpret_cast<uint4*>(D + (size_t)r1 * N_DIM + colBase + q4 * 8) = val;
    }
  }
}

// ============================================================================
// Trunk Kernel 3A-RES-RMS (v6.4): FUSED OutGrp32 / DnGrp64 + Residual + RMSNorm->INT8!
// BN == C_DIM (256 or 384): each CTA owns ALL columns of BM rows, writing updated
// half residual D AND directly outputting next layer's RMSNorm INT8 Y_q + rowScale!
// Bit-exact (maxD=0.0, maxRS=3.7e-9), 0 spills, deletes standalone RMSNorm launches!
// ============================================================================
template<int K_DIM, int C_DIM, bool IS_GRP32, int BM, int WM_W, int WN_W, int STAGES, int MB>
__global__ void __launch_bounds__(WM_W * WN_W * 32, MB)
gemmGrpResRmsKernel(
  const int8_t* A,
  const float*  __restrict__ sA_col,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  const half* __restrict__ nextGamma,
  int8_t* Y_q,
  float* __restrict__ rowScale,
  int M, int Mp_alloc, float eps
) {
  constexpr int NTH = WM_W * WN_W * 32;
  constexpr int WM = BM / WM_W, WN = C_DIM / WN_W, MR = WM / 16, NT = WN / 8;
  constexpr int A_VEC = (BM * 64) / 16, W_VEC = (C_DIM * 64) / 16;
  constexpr int G_PER_W = NT / 4; // 1 (WN=32) or 2 (WN=64)
  union SmemLayout {
    struct { int8_t a[STAGES][BM * 64]; int8_t w[STAGES][C_DIM * 64]; } main;
    struct { float ss[BM][WN_W]; float mx[BM][WN_W]; } red;
  };
  extern __shared__ __align__(16) uint8_t dyn_smem_u8[];
  SmemLayout& smem = *reinterpret_cast<SmemLayout*>(dyn_smem_u8);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = (WN_W == 4) ? (warp >> 2) : ((WN_W == 8) ? (warp >> 3) : (warp / WN_W));
  const int wn = (WN_W == 4) ? (warp & 3)  : ((WN_W == 8) ? (warp & 7)  : (warp - wm * WN_W));
  const int mBase = blockIdx.x * BM;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    #pragma unroll
    for (int idx = tid; idx < A_VEC; idx += NTH) {
      int r = idx >> 2, c = idx & 3;
      cp_async16(&smem.main.a[st][(r << 6) | ((c ^ (r & 3)) << 4)], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
    }
    #pragma unroll
    for (int idx = tid; idx < W_VEC; idx += NTH) {
      int r = idx >> 2, c = idx & 3;
      cp_async16(&smem.main.w[st][(r << 6) | ((c ^ (r & 3)) << 4)], W + (size_t)r * K_DIM + kOff + (c << 4));
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float accF[MR][NT][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < NT; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) accF[mr][nt][k] = 0.0f;

  auto comp = [&](int cur, int ks) {
    int r00 = mBase + wm * WM + gr, r01 = r00 + 8, r10 = r00 + 16, r11 = r00 + 24;
    if constexpr (IS_GRP32) {
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const float* sCol = sA_col + (size_t)(ks * 2 + kk) * Mp_alloc;
        float sa00 = (r00 < M) ? __ldg(sCol + r00) : 0.0f;
        float sa01 = (r01 < M) ? __ldg(sCol + r01) : 0.0f;
        float sa10 = (r10 < M) ? __ldg(sCol + r10) : 0.0f;
        float sa11 = (r11 < M) ? __ldg(sCol + r11) : 0.0f;
        uint32_t a0[4], a1[4], b[2][4];
        {
          int ar0 = wm * WM + ((lane >> 3) & 1) * 8 + (lane & 7), ac = kk * 2 + (lane >> 4);
          ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], &smem.main.a[cur][(ar0 << 6) | ((ac ^ (ar0 & 3)) << 4)]);
          int ar1 = ar0 + 16;
          ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], &smem.main.a[cur][(ar1 << 6) | ((ac ^ (ar1 & 3)) << 4)]);
          int br0 = wn * WN + (lane >> 4) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
          ldmatrix_x4(b[0][0], b[0][1], b[0][2], b[0][3], &smem.main.w[cur][(br0 << 6) | ((bc ^ (br0 & 3)) << 4)]);
        }
        #pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
          int c = ntp & 1, nxt = c ^ 1;
          if (ntp + 1 < NT / 2) {
            int br = wn * WN + (2 * (ntp + 1) + (lane >> 4)) * 8 + (lane & 7), bc = kk * 2 + ((lane >> 3) & 1);
            ldmatrix_x4(b[nxt][0], b[nxt][1], b[nxt][2], b[nxt][3], &smem.main.w[cur][(br << 6) | ((bc ^ (br & 3)) << 4)]);
          }
          int32_t t00[4]={0,0,0,0}, t01[4]={0,0,0,0}, t10[4]={0,0,0,0}, t11[4]={0,0,0,0};
          mma_s8_16832(t00, a0, &b[c][0]); mma_s8_16832(t01, a0, &b[c][2]);
          mma_s8_16832(t10, a1, &b[c][0]); mma_s8_16832(t11, a1, &b[c][2]);
          accF[0][2*ntp][0]   = fmaf((float)t00[0], sa00, accF[0][2*ntp][0]);
          accF[0][2*ntp][1]   = fmaf((float)t00[1], sa00, accF[0][2*ntp][1]);
          accF[0][2*ntp][2]   = fmaf((float)t00[2], sa01, accF[0][2*ntp][2]);
          accF[0][2*ntp][3]   = fmaf((float)t00[3], sa01, accF[0][2*ntp][3]);
          accF[0][2*ntp+1][0] = fmaf((float)t01[0], sa00, accF[0][2*ntp+1][0]);
          accF[0][2*ntp+1][1] = fmaf((float)t01[1], sa00, accF[0][2*ntp+1][1]);
          accF[0][2*ntp+1][2] = fmaf((float)t01[2], sa01, accF[0][2*ntp+1][2]);
          accF[0][2*ntp+1][3] = fmaf((float)t01[3], sa01, accF[0][2*ntp+1][3]);
          accF[1][2*ntp][0]   = fmaf((float)t10[0], sa10, accF[1][2*ntp][0]);
          accF[1][2*ntp][1]   = fmaf((float)t10[1], sa10, accF[1][2*ntp][1]);
          accF[1][2*ntp][2]   = fmaf((float)t10[2], sa11, accF[1][2*ntp][2]);
          accF[1][2*ntp][3]   = fmaf((float)t10[3], sa11, accF[1][2*ntp][3]);
          accF[1][2*ntp+1][0] = fmaf((float)t11[0], sa10, accF[1][2*ntp+1][0]);
          accF[1][2*ntp+1][1] = fmaf((float)t11[1], sa10, accF[1][2*ntp+1][1]);
          accF[1][2*ntp+1][2] = fmaf((float)t11[2], sa11, accF[1][2*ntp+1][2]);
          accF[1][2*ntp+1][3] = fmaf((float)t11[3], sa11, accF[1][2*ntp+1][3]);
        }
      }
    } else {
      const float* sCol = sA_col + (size_t)ks * Mp_alloc;
      float sa00 = (r00 < M) ? __ldg(sCol + r00) : 0.0f;
      float sa01 = (r01 < M) ? __ldg(sCol + r01) : 0.0f;
      float sa10 = (r10 < M) ? __ldg(sCol + r10) : 0.0f;
      float sa11 = (r11 < M) ? __ldg(sCol + r11) : 0.0f;
      uint32_t aF[2][2][4];
      #pragma unroll
      for (int kk = 0; kk < 2; kk++)
        #pragma unroll
        for (int mr = 0; mr < 2; mr++) {
          int ar = wm * WM + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), ac = kk * 2 + (lane >> 4);
          ldmatrix_x4(aF[kk][mr][0], aF[kk][mr][1], aF[kk][mr][2], aF[kk][mr][3], &smem.main.a[cur][(ar << 6) | ((ac ^ (ar & 3)) << 4)]);
        }
      uint32_t b0[4], b1[4];
      {
        int br = wn * WN + (lane >> 4) * 8 + (lane & 7), bc0 = ((lane >> 3) & 1);
        ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.main.w[cur][(br << 6) | ((bc0 ^ (br & 3)) << 4)]);
      }
      #pragma unroll
      for (int ntp = 0; ntp < NT / 2; ntp++) {
        int br = wn * WN + (2 * ntp + (lane >> 4)) * 8 + (lane & 7), bc1 = 2 + ((lane >> 3) & 1);
        ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], &smem.main.w[cur][(br << 6) | ((bc1 ^ (br & 3)) << 4)]);
        int32_t t00[4]={0,0,0,0}, t01[4]={0,0,0,0}, t10[4]={0,0,0,0}, t11[4]={0,0,0,0};
        mma_s8_16832(t00, aF[0][0], &b0[0]); mma_s8_16832(t01, aF[0][0], &b0[2]);
        mma_s8_16832(t10, aF[0][1], &b0[0]); mma_s8_16832(t11, aF[0][1], &b0[2]);
        if (ntp + 1 < NT / 2) {
          int brN = wn * WN + (2 * (ntp + 1) + (lane >> 4)) * 8 + (lane & 7), bc0 = ((lane >> 3) & 1);
          ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], &smem.main.w[cur][(brN << 6) | ((bc0 ^ (brN & 3)) << 4)]);
        }
        mma_s8_16832(t00, aF[1][0], &b1[0]); mma_s8_16832(t01, aF[1][0], &b1[2]);
        mma_s8_16832(t10, aF[1][1], &b1[0]); mma_s8_16832(t11, aF[1][1], &b1[2]);
        accF[0][2*ntp][0]   = fmaf((float)t00[0], sa00, accF[0][2*ntp][0]);
        accF[0][2*ntp][1]   = fmaf((float)t00[1], sa00, accF[0][2*ntp][1]);
        accF[0][2*ntp][2]   = fmaf((float)t00[2], sa01, accF[0][2*ntp][2]);
        accF[0][2*ntp][3]   = fmaf((float)t00[3], sa01, accF[0][2*ntp][3]);
        accF[0][2*ntp+1][0] = fmaf((float)t01[0], sa00, accF[0][2*ntp+1][0]);
        accF[0][2*ntp+1][1] = fmaf((float)t01[1], sa00, accF[0][2*ntp+1][1]);
        accF[0][2*ntp+1][2] = fmaf((float)t01[2], sa01, accF[0][2*ntp+1][2]);
        accF[0][2*ntp+1][3] = fmaf((float)t01[3], sa01, accF[0][2*ntp+1][3]);
        accF[1][2*ntp][0]   = fmaf((float)t10[0], sa10, accF[1][2*ntp][0]);
        accF[1][2*ntp][1]   = fmaf((float)t10[1], sa10, accF[1][2*ntp][1]);
        accF[1][2*ntp][2]   = fmaf((float)t10[2], sa11, accF[1][2*ntp][2]);
        accF[1][2*ntp][3]   = fmaf((float)t10[3], sa11, accF[1][2*ntp][3]);
        accF[1][2*ntp+1][0] = fmaf((float)t11[0], sa10, accF[1][2*ntp+1][0]);
        accF[1][2*ntp+1][1] = fmaf((float)t11[1], sa10, accF[1][2*ntp+1][1]);
        accF[1][2*ntp+1][2] = fmaf((float)t11[2], sa11, accF[1][2*ntp+1][2]);
        accF[1][2*ntp+1][3] = fmaf((float)t11[3], sa11, accF[1][2*ntp+1][3]);
      }
    }
  };

  constexpr int KS = K_DIM / 64;
  if constexpr (STAGES == 3) {
    ld(0, 0); ld(1, 1);
    #pragma unroll 1
    for (int ks = 0; ks < KS; ks++) {
      if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
      else             asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
      comp(ks % 3, ks);
    }
  } else {
    ld(0, 0);
    #pragma unroll 1
    for (int ks = 0; ks < KS; ks++) {
      int cur = ks & 1;
      if (ks + 1 < KS) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
      else             { asm volatile("cp.async.wait_group 0;\n"); }
      __syncthreads();
      comp(cur, ks);
      if (ks + 1 < KS) __syncthreads();
    }
  }

  __syncthreads();
  uint4 hOut[4][G_PER_W];
  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int ridx = mr * 2 + hr;
      const int lr = wm * WM + mr * 16 + hr * 8 + gr;
      const int gr_out = mBase + lr;
      const bool live = (gr_out < M);
      const uint32_t mAct = __ballot_sync(0xffffffff, live);
      float ss = 0.0f;
      #pragma unroll
      for (int g = 0; g < G_PER_W; g++) {
        const int colBase = wn * WN + g * 32;
        if (live) {
          float2 sw0 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 0  + q4*2));
          float2 sw1 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 8  + q4*2));
          float2 sw2 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 16 + q4*2));
          float2 sw3 = __ldg(reinterpret_cast<const float2*>(sW + colBase + 24 + q4*2));
          uint4 cur = *reinterpret_cast<const uint4*>(D + (size_t)gr_out * C_DIM + colBase + q4*8);
          uint32_t v0 = pack_h2(accF[mr][4*g+0][hr*2]*sw0.x, accF[mr][4*g+0][hr*2+1]*sw0.y);
          uint32_t v1 = pack_h2(accF[mr][4*g+1][hr*2]*sw1.x, accF[mr][4*g+1][hr*2+1]*sw1.y);
          uint32_t v2 = pack_h2(accF[mr][4*g+2][hr*2]*sw2.x, accF[mr][4*g+2][hr*2+1]*sw2.y);
          uint32_t v3 = pack_h2(accF[mr][4*g+3][hr*2]*sw3.x, accF[mr][4*g+3][hr*2+1]*sw3.y);
          transpose4x4_q4_active(v0, v1, v2, v3, q4, mAct);
          uint4 val = make_uint4(v0, v1, v2, v3);
          half2* vh = reinterpret_cast<half2*>(&val);
          const half2* ch = reinterpret_cast<const half2*>(&cur);
          #pragma unroll
          for (int k = 0; k < 4; k++) {
            vh[k] = __hadd2(ch[k], vh[k]);
            float2 fv = __half22float2(vh[k]);
            ss = fmaf(fv.x, fv.x, fmaf(fv.y, fv.y, ss));
          }
          *reinterpret_cast<uint4*>(D + (size_t)gr_out * C_DIM + colBase + q4*8) = val;
          hOut[ridx][g] = val;
        }
      }
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      if (q4 == 0) smem.red.ss[lr][wn] = ss;
    }
  }
  __syncthreads();

  uint4 gam[G_PER_W];
  #pragma unroll
  for (int g = 0; g < G_PER_W; g++) {
    gam[g] = __ldg(reinterpret_cast<const uint4*>(nextGamma + wn * WN + g * 32 + q4 * 8));
  }
  float rstd_r[4];
  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int ridx = mr * 2 + hr;
      const int lr = wm * WM + mr * 16 + hr * 8 + gr;
      const int gr_out = mBase + lr;
      float ss_tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < WN_W; w++) ss_tot += smem.red.ss[lr][w];
      float rstd = rsqrtf(ss_tot * (1.0f / (float)C_DIM) + eps);
      rstd_r[ridx] = rstd;
      float mx = 0.0f;
      if (gr_out < M) {
        #pragma unroll
        for (int g = 0; g < G_PER_W; g++) {
          const half2* vh = reinterpret_cast<const half2*>(&hOut[ridx][g]);
          const half2* gh = reinterpret_cast<const half2*>(&gam[g]);
          #pragma unroll
          for (int k = 0; k < 4; k++) {
            float2 fv = __half22float2(vh[k]);
            float2 gv = __half22float2(gh[k]);
            mx = fmaxf(mx, fmaxf(fabsf(fv.x * rstd * gv.x), fabsf(fv.y * rstd * gv.y)));
          }
        }
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
      if (q4 == 0) smem.red.mx[lr][wn] = mx;
    }
  }
  __syncthreads();

  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int ridx = mr * 2 + hr;
      const int lr = wm * WM + mr * 16 + hr * 8 + gr;
      const int gr_out = mBase + lr;
      if (gr_out >= Mp_alloc) continue;
      if (gr_out >= M) {
        #pragma unroll
        for (int g = 0; g < G_PER_W; g++)
          *reinterpret_cast<uint2*>(Y_q + (size_t)gr_out * C_DIM + wn * WN + g * 32 + q4 * 8) = make_uint2(0u, 0u);
        if (wn == 0 && q4 == 0) rowScale[gr_out] = 0.0f;
        continue;
      }
      float mx_tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < WN_W; w++) mx_tot = fmaxf(mx_tot, smem.red.mx[lr][w]);
      float sc = fmaxf(mx_tot, 1e-12f) * (1.0f / 127.0f);
      float inv_s = (127.0f / fmaxf(mx_tot, 1e-12f)) * rstd_r[ridx];
      if (wn == 0 && q4 == 0) rowScale[gr_out] = sc;
      #pragma unroll
      for (int g = 0; g < G_PER_W; g++) {
        const half2* vh = reinterpret_cast<const half2*>(&hOut[ridx][g]);
        const half2* gh = reinterpret_cast<const half2*>(&gam[g]);
        float2 f0 = __half22float2(vh[0]), g0 = __half22float2(gh[0]);
        float2 f1 = __half22float2(vh[1]), g1 = __half22float2(gh[1]);
        float2 f2 = __half22float2(vh[2]), g2 = __half22float2(gh[2]);
        float2 f3 = __half22float2(vh[3]), g3 = __half22float2(gh[3]);
        uint2 out;
        out.x = pack_s8x4_ptx(f0.x*g0.x*inv_s, f0.y*g0.y*inv_s, f1.x*g1.x*inv_s, f1.y*g1.y*inv_s);
        out.y = pack_s8x4_ptx(f2.x*g2.x*inv_s, f2.y*g2.y*inv_s, f3.x*g3.x*inv_s, f3.y*g3.y*inv_s);
        *reinterpret_cast<uint2*>(Y_q + (size_t)gr_out * C_DIM + wn * WN + g * 32 + q4 * 8) = out;
      }
    }
  }
}

// ============================================================================
// Trunk Kernel 3B2 (v6.3): SM 12.0 FUSED DUAL-FFN INT8 -> ZERO-SMEM Direct MXFP8 / NVFP4!
// STAGES=3 1-barrier + 64-col interleaved W_ug + GROUP_M=8 + PREF_KK1 + MUFU.TANH + FOLD05
// + ZERO-SMEM 4-SHFL coalesced uint2 (MXFP8) or uint32_t (NVFP4) writes! (+6.4% to +10.7% on 5090!)
// ============================================================================
template<int C_DIM, int FFN_DIM, int BM, int WM_W, int MB, int STAGES, bool HAS_CLIP, bool OUT_NV4>
__global__ void __launch_bounds__(WM_W * 2 * 32, MB)
dualFfnInt8BlockScaleKernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA,
  const int8_t* __restrict__ W_ug,
  const float*  __restrict__ sW_ug,
  uint8_t* __restrict__ P_q,
  uint8_t* __restrict__ P_swz,
  int M, int Mp, float clip, float inv_gA_div6, float inv_gA
) {
  constexpr int NTH = WM_W * 2 * 32;
  constexpr int WM = BM / WM_W;
  constexpr int MR = WM / 16; // 2
  constexpr int A_VEC = (BM * 64) / 16;
  constexpr int W_VEC = (64 * 64) / 16;
  __shared__ __align__(16) struct {
    int8_t a[STAGES][BM * 64];
    int8_t wu[STAGES][64 * 64];
    int8_t wg[STAGES][64 * 64];
  } smem;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = FFN_DIM / 64;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mTile = firstM + (inGrp % gm), nTile = inGrp / gm;
  const int mBase = mTile * BM, nBase = nTile * 64;
  const int8_t* W_up = W_ug + (size_t)nTile * 128 * C_DIM;
  const int8_t* W_gt = W_up + (size_t)64 * C_DIM;

  auto ld = [&](int st, int ks) {
    const int kOff = ks * 64;
    if constexpr (A_VEC == 512 && NTH == 256 && W_VEC == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      int r1 = (tid + 256) >> 2, sw1 = (r1 << 6) | ((c0 ^ (r1 & 3)) << 4);
      cp_async16(&smem.a[st][sw0],  A    + (size_t)(mBase + r0) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wu[st][sw0], W_up + (size_t)r0           * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.a[st][sw1],  A    + (size_t)(mBase + r1) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wg[st][sw0], W_gt + (size_t)r0           * C_DIM + kOff + (c0 << 4));
    } else if constexpr (A_VEC == 384 && NTH == 192 && W_VEC == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      int r1 = (tid + 192) >> 2, sw1 = (r1 << 6) | ((c0 ^ (r1 & 3)) << 4);
      cp_async16(&smem.a[st][sw0],  A    + (size_t)(mBase + r0) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wu[st][sw0], W_up + (size_t)r0           * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.a[st][sw1],  A    + (size_t)(mBase + r1) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wg[st][sw0], W_gt + (size_t)r0           * C_DIM + kOff + (c0 << 4));
      if (tid < 64) {
        cp_async16(&smem.wu[st][sw1], W_up + (size_t)r1 * C_DIM + kOff + (c0 << 4));
        cp_async16(&smem.wg[st][sw1], W_gt + (size_t)r1 * C_DIM + kOff + (c0 << 4));
      }
    } else if constexpr (A_VEC == 256 && NTH == 128 && W_VEC == 256) {
      int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
      int r1 = (tid + 128) >> 2, sw1 = (r1 << 6) | ((c0 ^ (r1 & 3)) << 4);
      cp_async16(&smem.a[st][sw0],  A    + (size_t)(mBase + r0) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wu[st][sw0], W_up + (size_t)r0           * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wg[st][sw0], W_gt + (size_t)r0           * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.a[st][sw1],  A    + (size_t)(mBase + r1) * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wu[st][sw1], W_up + (size_t)r1           * C_DIM + kOff + (c0 << 4));
      cp_async16(&smem.wg[st][sw1], W_gt + (size_t)r1           * C_DIM + kOff + (c0 << 4));
    } else {
      #pragma unroll
      for (int idx = tid; idx < A_VEC; idx += NTH) {
        int r = idx >> 2, c = idx & 3;
        cp_async16(&smem.a[st][(r << 6) | ((c ^ (r & 3)) << 4)], A + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
      }
      #pragma unroll
      for (int idx = tid; idx < W_VEC; idx += NTH) {
        int r = idx >> 2, c = idx & 3, sw = (r << 6) | ((c ^ (r & 3)) << 4);
        cp_async16(&smem.wu[st][sw], W_up + (size_t)r * C_DIM + kOff + (c << 4));
        cp_async16(&smem.wg[st][sw], W_gt + (size_t)r * C_DIM + kOff + (c << 4));
      }
    }
    asm volatile("cp.async.commit_group;\n");
  };

  int32_t accU[MR][4][4], accG[MR][4][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) { accU[mr][nt][k] = 0; accG[mr][nt][k] = 0; }

  auto comp = [&](int cur) {
    uint32_t aF[2][4], bu0[2], bu1[2], bg0[2], bg1[2];
    #pragma unroll
    for (int mr = 0; mr < 2; mr++) {
      int ar = wm*WM + mr*16 + ((lane>>3)&1)*8 + (lane&7), ac = (lane>>4);
      ldmatrix_x4(aF[mr][0], aF[mr][1], aF[mr][2], aF[mr][3], &smem.a[cur][(ar<<6)|((ac^(ar&3))<<4)]);
    }
    {
      int br = wn*32 + (lane>>4)*8 + (lane&7), bc = ((lane>>3)&1), sw = (br<<6)|((bc^(br&3))<<4);
      ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][sw]);
      ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][sw]);
    }
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      mma_s8_16832(accU[0][0], aF[0], bu0); mma_s8_16832(accU[0][1], aF[0], bu1);
      mma_s8_16832(accU[1][0], aF[1], bu0); mma_s8_16832(accU[1][1], aF[1], bu1);
      {
        int br = wn*32 + (2 + (lane>>4))*8 + (lane&7), bc = kk*2 + ((lane>>3)&1);
        ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br<<6)|((bc^(br&3))<<4)]);
      }
      mma_s8_16832(accG[0][0], aF[0], bg0); mma_s8_16832(accG[0][1], aF[0], bg1);
      mma_s8_16832(accG[1][0], aF[1], bg0); mma_s8_16832(accG[1][1], aF[1], bg1);
      {
        int br = wn*32 + (2 + (lane>>4))*8 + (lane&7), bc = kk*2 + ((lane>>3)&1);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br<<6)|((bc^(br&3))<<4)]);
      }
      mma_s8_16832(accU[0][2], aF[0], bu0); mma_s8_16832(accU[0][3], aF[0], bu1);
      mma_s8_16832(accU[1][2], aF[1], bu0); mma_s8_16832(accU[1][3], aF[1], bu1);
      if (kk == 0) {
        int br = wn*32 + (lane>>4)*8 + (lane&7), bc = 2 + ((lane>>3)&1);
        ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br<<6)|((bc^(br&3))<<4)]);
      }
      mma_s8_16832(accG[0][2], aF[0], bg0); mma_s8_16832(accG[0][3], aF[0], bg1);
      if (kk == 0) {
        int ar = wm*WM + ((lane>>3)&1)*8 + (lane&7), ac = 2 + (lane>>4);
        ldmatrix_x4(aF[0][0], aF[0][1], aF[0][2], aF[0][3], &smem.a[cur][(ar<<6)|((ac^(ar&3))<<4)]);
      }
      mma_s8_16832(accG[1][2], aF[1], bg0); mma_s8_16832(accG[1][3], aF[1], bg1);
      if (kk == 0) {
        int ar = wm*WM + 16 + ((lane>>3)&1)*8 + (lane&7), ac = 2 + (lane>>4);
        ldmatrix_x4(aF[1][0], aF[1][1], aF[1][2], aF[1][3], &smem.a[cur][(ar<<6)|((ac^(ar&3))<<4)]);
        int br = wn*32 + (lane>>4)*8 + (lane&7), bc = 2 + ((lane>>3)&1);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br<<6)|((bc^(br&3))<<4)]);
      }
    }
  };

  constexpr int KS = C_DIM / 64;
  if constexpr (STAGES == 3) {
    ld(0, 0); ld(1, 1);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      if (ks + 1 < KS) asm volatile("cp.async.wait_group 1;\n");
      else             asm volatile("cp.async.wait_group 0;\n");
      __syncthreads();
      if (ks + 2 < KS) ld((ks + 2) % 3, ks + 2);
      comp(ks % 3);
    }
  } else {
    ld(0, 0);
    #pragma unroll
    for (int ks = 0; ks < KS; ks++) {
      int cur = ks & 1;
      if (ks + 1 < KS) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
      else             { asm volatile("cp.async.wait_group 0;\n"); }
      __syncthreads();
      comp(cur);
      if (ks + 1 < KS) __syncthreads();
    }
  }

  // ZERO-SMEM, ZERO-BARRIER 4-SHFL Direct MXFP8 / NVFP4 Epilogue!
  float2 swu[4], swg[4];
  #pragma unroll
  for (int nt = 0; nt < 4; nt++) {
    int c0 = nTile * 128 + wn * 32 + nt * 8 + q4 * 2;
    swu[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0));
    swg[nt] = __ldg(reinterpret_cast<const float2*>(sW_ug + c0 + 64));
    swu[nt].x *= 0.5f; swu[nt].y *= 0.5f;
  }
  constexpr int K_SB = OUT_NV4 ? (FFN_DIM / 64) : (FFN_DIM / 128);

  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int global_r = mBase + wm * WM + mr * 16 + hr * 8 + gr;
      const bool live = (global_r < M);
      const float sa = live ? sA[global_r] : 0.0f;
      float p[8];
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        float h0 = (float)accU[mr][nt][hr*2]   * sa * swu[nt].x;
        float h1 = (float)accU[mr][nt][hr*2+1] * sa * swu[nt].y;
        float g0 = (float)accG[mr][nt][hr*2]   * sa * swg[nt].x;
        float g1 = (float)accG[mr][nt][hr*2+1] * sa * swg[nt].y;
        float su0 = fmaf(h0, fast_tanh(h0), h0), su1 = fmaf(h1, fast_tanh(h1), h1);
        if constexpr (HAS_CLIP) {
          su0 = fminf(fmaxf(su0, -clip), clip); g0 = fminf(fmaxf(g0, -clip), clip);
          su1 = fminf(fmaxf(su1, -clip), clip); g1 = fminf(fmaxf(g1, -clip), clip);
        }
        p[2*nt]   = live ? (su0 * g0) : 0.0f;
        p[2*nt+1] = live ? (su1 * g1) : 0.0f;
      }

      if constexpr (!OUT_NV4) {
        float amax = fmaxf(fmaxf(fmaxf(fabsf(p[0]), fabsf(p[1])), fmaxf(fabsf(p[2]), fabsf(p[3]))),
                           fmaxf(fmaxf(fabsf(p[4]), fabsf(p[5])), fmaxf(fabsf(p[6]), fabsf(p[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        float inv_s = 0.0f;
        uint8_t e8 = live ? amax_to_e8m0(amax, inv_s) : 0;
        uint32_t b0 = live ? float2_to_fp8x2(p[0]*inv_s, p[1]*inv_s) : 0u;
        uint32_t b1 = live ? float2_to_fp8x2(p[2]*inv_s, p[3]*inv_s) : 0u;
        uint32_t b2 = live ? float2_to_fp8x2(p[4]*inv_s, p[5]*inv_s) : 0u;
        uint32_t b3 = live ? float2_to_fp8x2(p[6]*inv_s, p[7]*inv_s) : 0u;
        transpose4x4_q4(b0, b1, b2, b3, q4);
        uint2 out8;
        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.x) : "r"(b0), "r"(b1));
        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.y) : "r"(b2), "r"(b3));
        if (global_r < Mp) {
          *reinterpret_cast<uint2*>(P_q + (size_t)global_r * FFN_DIM + nBase + wn * 32 + q4 * 8) = out8;
          if (q4 == 0) P_swz[swz_scale_off(global_r, (nBase + wn * 32) >> 5, K_SB)] = e8;
        }
      } else {
        float amax0 = fmaxf(fmaxf(fabsf(p[0]), fabsf(p[1])), fmaxf(fabsf(p[2]), fabsf(p[3])));
        float amax1 = fmaxf(fmaxf(fabsf(p[4]), fabsf(p[5])), fmaxf(fabsf(p[6]), fabsf(p[7])));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffff, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffff, amax0, 2));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffff, amax1, 1));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffff, amax1, 2));
        uint8_t s0 = live ? float_to_fp8_e4m3(fmaxf(amax0 * inv_gA_div6, 1e-12f)) : 0;
        uint8_t s1 = live ? float_to_fp8_e4m3(fmaxf(amax1 * inv_gA_div6, 1e-12f)) : 0;
        float sf0 = fp8_e4m3_to_float(s0);
        float sf1 = fp8_e4m3_to_float(s1);
        float is0 = (live && sf0 > 0.0f) ? (inv_gA * fast_rcp(sf0)) : 0.0f;
        float is1 = (live && sf1 > 0.0f) ? (inv_gA * fast_rcp(sf1)) : 0.0f;
        uint32_t b0 = live ? float2_to_fp4x2(p[0]*is0, p[1]*is0) : 0u;
        uint32_t b1 = live ? float2_to_fp4x2(p[2]*is0, p[3]*is0) : 0u;
        uint32_t b2 = live ? float2_to_fp4x2(p[4]*is1, p[5]*is1) : 0u;
        uint32_t b3 = live ? float2_to_fp4x2(p[6]*is1, p[7]*is1) : 0u;
        transpose4x4_q4(b0, b1, b2, b3, q4);
        uint32_t lo, hi, out4;
        asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(lo) : "r"(b0), "r"(b1));
        asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(hi) : "r"(b2), "r"(b3));
        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out4) : "r"(lo), "r"(hi));
        if (global_r < Mp) {
          *reinterpret_cast<uint32_t*>(P_q + (size_t)global_r * (FFN_DIM / 2) + (nBase + wn * 32) / 2 + q4 * 4) = out4;
          if (q4 == 0) {
            int kb0 = (nBase + wn * 32) >> 4;
            P_swz[swz_scale_off(global_r, kb0,     K_SB)] = s0;
            P_swz[swz_scale_off(global_r, kb0 + 1, K_SB)] = s1;
          }
        }
      }
    }
  }
}

// ============================================================================
// Trunk Kernel 3C (v6.4): SM 12.0 FUSED DUAL-FFN NVFP4 V2 (C=384 & C=256!)
// ldmatrix_x4 + GROUP_M=8 + MUFU.TANH + ZERO-SMEM 4-SHFL + MB=2 (0 spills, 128 regs)!
// 1.6x-1.7x faster than Dual-FFN INT8 on RTX 5090 (25.6 us vs 40.4 us on b36 B=64)!
// ============================================================================
template<int C_DIM, int FFN_DIM, bool HAS_CLIP, bool OUT_NV4>
__global__ void __launch_bounds__(256, 2)
dualFfnNvfp4V2Kernel(
  const uint8_t* __restrict__ A,
  const uint8_t* __restrict__ SA,
  const uint8_t* __restrict__ W_ug,
  const uint8_t* __restrict__ SW_ug,
  uint8_t* __restrict__ P_q,
  uint8_t* __restrict__ P_s,
  int M, int Mp, float alpha_ug, float clip, float inv_gA_div6, float inv_gA
) {
  constexpr int K_BYTES = C_DIM / 2;   // 192 (384) or 128 (256)
  constexpr int KS_TOT  = C_DIM / 128; // 3 (384) or 2 (256)
  constexpr int K_SB_IN = C_DIM / 64;  // 6 (384) or 4 (256)
  __shared__ __align__(16) struct {
    uint8_t  a[2][128 * 64];
    uint8_t  wu[2][64 * 64];
    uint8_t  wg[2][64 * 64];
    uint32_t sA[2][2][128];
    uint32_t sU[2][2][128];
    uint32_t sG[2][2][128];
  } smem;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gr = lane >> 2, q4 = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;

  constexpr int GROUP_M = 8;
  const int numM = gridDim.x, numN = FFN_DIM / 64;
  const int lin = blockIdx.y * numM + blockIdx.x;
  const int grpSz = GROUP_M * numN, grpId = lin / grpSz, firstM = grpId * GROUP_M;
  const int gm = min(GROUP_M, numM - firstM), inGrp = lin - grpId * grpSz;
  const int mTile = firstM + (inGrp % gm), nTile = inGrp / gm;
  const int mBase = mTile * 128, nBase = nTile * 64;
  const int w_rtile_u = nTile >> 1, w_rtile_g = (FFN_DIM >> 7) + (nTile >> 1), w_half = (nTile & 1) * 64;
  // v6.6: 64-col tile-interleaved W_ug [FFN/64, 2, 64, K_BYTES] keeps W_up & W_gt L2-adjacent!
  const uint8_t* W_up = W_ug + (size_t)nTile * 128 * K_BYTES;
  const uint8_t* W_gt = W_up + (size_t)64 * K_BYTES;

  const int rA0 = wm * 32 + gr + (q4 & 1) * 8, rA1 = rA0 + 16;
  const int sa_idx0 = (rA0 & 31) * 4 + (rA0 >> 5), sa_idx1 = (rA1 & 31) * 4 + (rA1 >> 5);
  const int cW0 = w_half + wn * 32 + gr;
  const int sw_idx[4] = {
    ((cW0)      & 31) * 4 + ((cW0)      >> 5),
    ((cW0 + 8)  & 31) * 4 + ((cW0 + 8)  >> 5),
    ((cW0 + 16) & 31) * 4 + ((cW0 + 16) >> 5),
    ((cW0 + 24) & 31) * 4 + ((cW0 + 24) >> 5),
  };

  auto ld = [&](int st, int kStage) {
    const int kByteOff = kStage * 64;
    int r0 = tid >> 2, c0 = tid & 3, sw0 = (r0 << 6) | ((c0 ^ (r0 & 3)) << 4);
    int r1 = (tid + 256) >> 2, sw1 = (r1 << 6) | ((c0 ^ (r1 & 3)) << 4);
    cp_async16(&smem.a[st][sw0],  A    + (size_t)(mBase + r0) * K_BYTES + kByteOff + (c0 << 4));
    cp_async16(&smem.wu[st][sw0], W_up + (size_t)r0           * K_BYTES + kByteOff + (c0 << 4));
    cp_async16(&smem.a[st][sw1],  A    + (size_t)(mBase + r1) * K_BYTES + kByteOff + (c0 << 4));
    cp_async16(&smem.wg[st][sw0], W_gt + (size_t)r0           * K_BYTES + kByteOff + (c0 << 4));
    if (tid < 64) {
      int ks = tid >> 5, j = tid & 31;
      cp_async16(&smem.sA[st][ks][j * 4], SA + ((size_t)mTile * K_SB_IN + kStage * 2 + ks) * 512 + j * 16);
    } else if (tid < 128) {
      int u = tid - 64, ks = u >> 5, j = u & 31;
      cp_async16(&smem.sU[st][ks][j * 4], SW_ug + ((size_t)w_rtile_u * K_SB_IN + kStage * 2 + ks) * 512 + j * 16);
    } else if (tid < 192) {
      int u = tid - 128, ks = u >> 5, j = u & 31;
      cp_async16(&smem.sG[st][ks][j * 4], SW_ug + ((size_t)w_rtile_g * K_SB_IN + kStage * 2 + ks) * 512 + j * 16);
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float accU[2][4][4], accG[2][4][4];
  #pragma unroll
  for (int mr = 0; mr < 2; mr++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) { accU[mr][nt][k] = 0.0f; accG[mr][nt][k] = 0.0f; }

  auto comp = [&](int cur) {
    uint32_t aF[2][4], bu0[2], bu1[2], bg0[2], bg1[2];
    #pragma unroll
    for (int mr = 0; mr < 2; mr++) {
      int ar = wm*32 + mr*16 + ((lane>>3)&1)*8 + (lane&7), ac = (lane>>4);
      ldmatrix_x4(aF[mr][0], aF[mr][1], aF[mr][2], aF[mr][3], &smem.a[cur][(ar<<6)|((ac^(ar&3))<<4)]);
    }
    {
      int br = wn*32 + (lane>>4)*8 + (lane&7), bc = ((lane>>3)&1), sw = (br<<6)|((bc^(br&3))<<4);
      ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][sw]);
      ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][sw]);
    }
    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      uint32_t sa0 = smem.sA[cur][ks][sa_idx0], sa1 = smem.sA[cur][ks][sa_idx1];
      // v6.6: Split sU/sG SMEM loads into 4 pairs right before MMA -> 0 B stack / 0 register spills!
      {
        uint32_t su0 = smem.sU[cur][ks][sw_idx[0]], su1 = smem.sU[cur][ks][sw_idx[1]];
        mma_nvfp4_16864(accU[0][0], aF[0], bu0, sa0, su0); mma_nvfp4_16864(accU[0][1], aF[0], bu1, sa0, su1);
        mma_nvfp4_16864(accU[1][0], aF[1], bu0, sa1, su0); mma_nvfp4_16864(accU[1][1], aF[1], bu1, sa1, su1);
      }
      {
        int br = wn*32 + (2 + (lane>>4))*8 + (lane&7), bc = ks*2 + ((lane>>3)&1);
        ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br<<6)|((bc^(br&3))<<4)]);
      }
      {
        uint32_t sg0 = smem.sG[cur][ks][sw_idx[0]], sg1 = smem.sG[cur][ks][sw_idx[1]];
        mma_nvfp4_16864(accG[0][0], aF[0], bg0, sa0, sg0); mma_nvfp4_16864(accG[0][1], aF[0], bg1, sa0, sg1);
        mma_nvfp4_16864(accG[1][0], aF[1], bg0, sa1, sg0); mma_nvfp4_16864(accG[1][1], aF[1], bg1, sa1, sg1);
      }
      {
        int br = wn*32 + (2 + (lane>>4))*8 + (lane&7), bc = ks*2 + ((lane>>3)&1);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br<<6)|((bc^(br&3))<<4)]);
      }
      {
        uint32_t su2 = smem.sU[cur][ks][sw_idx[2]], su3 = smem.sU[cur][ks][sw_idx[3]];
        mma_nvfp4_16864(accU[0][2], aF[0], bu0, sa0, su2); mma_nvfp4_16864(accU[0][3], aF[0], bu1, sa0, su3);
        mma_nvfp4_16864(accU[1][2], aF[1], bu0, sa1, su2); mma_nvfp4_16864(accU[1][3], aF[1], bu1, sa1, su3);
      }
      if (ks == 0) {
        int br = wn*32 + (lane>>4)*8 + (lane&7), bc = 2 + ((lane>>3)&1);
        ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &smem.wu[cur][(br<<6)|((bc^(br&3))<<4)]);
      }
      {
        uint32_t sg2 = smem.sG[cur][ks][sw_idx[2]], sg3 = smem.sG[cur][ks][sw_idx[3]];
        mma_nvfp4_16864(accG[0][2], aF[0], bg0, sa0, sg2); mma_nvfp4_16864(accG[0][3], aF[0], bg1, sa0, sg3);
        if (ks == 0) {
          int ar = wm*32 + ((lane>>3)&1)*8 + (lane&7), ac = 2 + (lane>>4);
          ldmatrix_x4(aF[0][0], aF[0][1], aF[0][2], aF[0][3], &smem.a[cur][(ar<<6)|((ac^(ar&3))<<4)]);
        }
        mma_nvfp4_16864(accG[1][2], aF[1], bg0, sa1, sg2); mma_nvfp4_16864(accG[1][3], aF[1], bg1, sa1, sg3);
      }
      if (ks == 0) {
        int ar = wm*32 + 16 + ((lane>>3)&1)*8 + (lane&7), ac = 2 + (lane>>4);
        ldmatrix_x4(aF[1][0], aF[1][1], aF[1][2], aF[1][3], &smem.a[cur][(ar<<6)|((ac^(ar&3))<<4)]);
        int br = wn*32 + (lane>>4)*8 + (lane&7), bc = 2 + ((lane>>3)&1);
        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &smem.wg[cur][(br<<6)|((bc^(br&3))<<4)]);
      }
    }
  };

  ld(0, 0);
  #pragma unroll
  for (int ks = 0; ks < KS_TOT; ks++) {
    int cur = ks & 1;
    if (ks + 1 < KS_TOT) { ld(cur ^ 1, ks + 1); asm volatile("cp.async.wait_group 1;\n"); }
    else                 { asm volatile("cp.async.wait_group 0;\n"); }
    __syncthreads();
    comp(cur);
    if (ks + 1 < KS_TOT) __syncthreads();
  }

  constexpr int K_SB_OUT = OUT_NV4 ? (FFN_DIM / 64) : (FFN_DIM / 128);
  const float a05 = 0.5f * alpha_ug;
  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      const int global_r = mBase + wm*32 + mr*16 + hr*8 + gr;
      const bool live = (global_r < M);
      float p[8];
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        float h0 = accU[mr][nt][hr*2] * a05, h1 = accU[mr][nt][hr*2+1] * a05;
        float g0 = accG[mr][nt][hr*2] * alpha_ug, g1 = accG[mr][nt][hr*2+1] * alpha_ug;
        float su0 = fmaf(h0, fast_tanh(h0), h0), su1 = fmaf(h1, fast_tanh(h1), h1);
        if constexpr (HAS_CLIP) {
          su0 = fminf(fmaxf(su0, -clip), clip); g0 = fminf(fmaxf(g0, -clip), clip);
          su1 = fminf(fmaxf(su1, -clip), clip); g1 = fminf(fmaxf(g1, -clip), clip);
        }
        p[2*nt] = live ? (su0 * g0) : 0.0f; p[2*nt+1] = live ? (su1 * g1) : 0.0f;
      }
      if constexpr (OUT_NV4) {
        float amax0 = fmaxf(fmaxf(fabsf(p[0]), fabsf(p[1])), fmaxf(fabsf(p[2]), fabsf(p[3])));
        float amax1 = fmaxf(fmaxf(fabsf(p[4]), fabsf(p[5])), fmaxf(fabsf(p[6]), fabsf(p[7])));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffff, amax0, 1)); amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffff, amax0, 2));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffff, amax1, 1)); amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffff, amax1, 2));
        uint8_t s0 = live ? float_to_fp8_e4m3(fminf(fmaxf(amax0 * inv_gA_div6, 1.0f/512.0f), 448.0f)) : 0;
        uint8_t s1 = live ? float_to_fp8_e4m3(fminf(fmaxf(amax1 * inv_gA_div6, 1.0f/512.0f), 448.0f)) : 0;
        float is0 = live ? (inv_gA * fast_rcp(fp8_e4m3_to_float(s0))) : 0.0f;
        float is1 = live ? (inv_gA * fast_rcp(fp8_e4m3_to_float(s1))) : 0.0f;
        uint32_t b0 = live ? float2_to_fp4x2(p[0]*is0, p[1]*is0) : 0u;
        uint32_t b1 = live ? float2_to_fp4x2(p[2]*is0, p[3]*is0) : 0u;
        uint32_t b2 = live ? float2_to_fp4x2(p[4]*is1, p[5]*is1) : 0u;
        uint32_t b3 = live ? float2_to_fp4x2(p[6]*is1, p[7]*is1) : 0u;
        transpose4x4_q4(b0, b1, b2, b3, q4);
        uint32_t lo, hi, out4;
        asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(lo) : "r"(b0), "r"(b1));
        asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(hi) : "r"(b2), "r"(b3));
        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out4) : "r"(lo), "r"(hi));
        if (global_r < Mp) {
          *reinterpret_cast<uint32_t*>(P_q + (size_t)global_r * (FFN_DIM / 2) + (nBase + wn * 32) / 2 + q4 * 4) = out4;
          if (q4 == 0) {
            int kb0 = (nBase + wn * 32) >> 4;
            P_s[swz_scale_off(global_r, kb0, K_SB_OUT)] = s0;
            P_s[swz_scale_off(global_r, kb0 + 1, K_SB_OUT)] = s1;
          }
        }
      } else {
        float amax = fmaxf(fmaxf(fmaxf(fabsf(p[0]), fabsf(p[1])), fmaxf(fabsf(p[2]), fabsf(p[3]))),
                           fmaxf(fmaxf(fabsf(p[4]), fabsf(p[5])), fmaxf(fabsf(p[6]), fabsf(p[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1)); amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        float inv_s = 0.0f; uint8_t e8 = live ? amax_to_e8m0(amax, inv_s) : 0;
        uint32_t b0 = live ? float2_to_fp8x2(p[0]*inv_s, p[1]*inv_s) : 0u;
        uint32_t b1 = live ? float2_to_fp8x2(p[2]*inv_s, p[3]*inv_s) : 0u;
        uint32_t b2 = live ? float2_to_fp8x2(p[4]*inv_s, p[5]*inv_s) : 0u;
        uint32_t b3 = live ? float2_to_fp8x2(p[6]*inv_s, p[7]*inv_s) : 0u;
        transpose4x4_q4(b0, b1, b2, b3, q4);
        uint2 out8;
        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.x) : "r"(b0), "r"(b1));
        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(out8.y) : "r"(b2), "r"(b3));
        if (global_r < Mp) {
          *reinterpret_cast<uint2*>(P_q + (size_t)global_r * FFN_DIM + nBase + wn * 32 + q4 * 8) = out8;
          if (q4 == 0) P_s[swz_scale_off(global_r, (nBase + wn * 32) >> 5, K_SB_OUT)] = e8;
        }
      }
    }
  }
}

// ============================================================================
// Trunk Kernel 3D: Standalone SwiGLU + Quant (templated over FFN=768 or 1024)
// ============================================================================
template<int FFN_DIM, bool IS_NVFP4>
__global__ void __launch_bounds__(FFN_DIM / 4, 4)
swigluQuantKernel(
  const half* __restrict__ UG,
  uint8_t* __restrict__ P_q,
  uint8_t* __restrict__ S_swz,
  int M, int Mp, float clip, float inv_gA_div6, float inv_gA
) {
  constexpr int K_SB_MX8 = FFN_DIM / 128; // 6 or 8
  constexpr int K_SB_NV4 = FFN_DIM / 64;  // 12 or 16
  const int row = blockIdx.x;
  const int tid = threadIdx.x; // 0 .. FFN_DIM/4 - 1
  if (row >= Mp) return;

  if (row >= M) {
    if constexpr (IS_NVFP4) {
      *reinterpret_cast<uint16_t*>(P_q + (size_t)row * (FFN_DIM / 2) + tid * 2) = 0;
      if ((tid & 3) == 0) S_swz[swz_scale_off(row, tid >> 2, K_SB_NV4)] = 0;
    } else {
      *reinterpret_cast<uint32_t*>(P_q + (size_t)row * FFN_DIM + tid * 4) = 0;
      if ((tid & 7) == 0) S_swz[swz_scale_off(row, tid >> 3, K_SB_MX8)] = 0;
    }
    return;
  }

  const int c0 = tid * 4;
  const half* rowPtr = UG + (size_t)row * (FFN_DIM * 2);
  uint2 u_raw = *reinterpret_cast<const uint2*>(rowPtr + c0);
  uint2 g_raw = *reinterpret_cast<const uint2*>(rowPtr + FFN_DIM + c0);
  float2 u01 = __half22float2(*reinterpret_cast<half2*>(&u_raw.x));
  float2 u23 = __half22float2(*reinterpret_cast<half2*>(&u_raw.y));
  float2 g01 = __half22float2(*reinterpret_cast<half2*>(&g_raw.x));
  float2 g23 = __half22float2(*reinterpret_cast<half2*>(&g_raw.y));

  auto act = [&](float u, float g) -> float {
    float su = u / (1.0f + __expf(-u));
    if (clip > 0.0f) {
      su = fminf(fmaxf(su, -clip), clip);
      g  = fminf(fmaxf(g,  -clip), clip);
    }
    return su * g;
  };
  float p0 = act(u01.x, g01.x);
  float p1 = act(u01.y, g01.y);
  float p2 = act(u23.x, g23.x);
  float p3 = act(u23.y, g23.y);

  float amax = fmaxf(fmaxf(fabsf(p0), fabsf(p1)), fmaxf(fabsf(p2), fabsf(p3)));
  if constexpr (IS_NVFP4) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    float bs_f = fminf(fmaxf(amax * inv_gA_div6, 1.0f / 512.0f), 448.0f);
    uint8_t bs_u8 = float_to_fp8_e4m3(bs_f);
    float bs_q = fp8_e4m3_to_float(bs_u8);
    float inv_eff = inv_gA / fmaxf(bs_q, 1e-7f);
    uint8_t b0 = float2_to_fp4x2(p0 * inv_eff, p1 * inv_eff);
    uint8_t b1 = float2_to_fp4x2(p2 * inv_eff, p3 * inv_eff);
    *reinterpret_cast<uint16_t*>(P_q + (size_t)row * (FFN_DIM / 2) + tid * 2) = uint16_t(b0) | (uint16_t(b1) << 8);
    if ((tid & 3) == 0) S_swz[swz_scale_off(row, tid >> 2, K_SB_NV4)] = bs_u8;
  } else {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4));
    float inv_s;
    uint8_t e8 = amax_to_e8m0(amax, inv_s);
    uint16_t q01 = float2_to_fp8x2(p0 * inv_s, p1 * inv_s);
    uint16_t q23 = float2_to_fp8x2(p2 * inv_s, p3 * inv_s);
    *reinterpret_cast<uint32_t*>(P_q + (size_t)row * FFN_DIM + c0) = uint32_t(q01) | (uint32_t(q23) << 16);
    if ((tid & 7) == 0) S_swz[swz_scale_off(row, tid >> 3, K_SB_MX8)] = e8;
  }
}

// ============================================================================
// Head Kernels (v4.0): Vectorized Warp-Per-Row TrunkTip BN+Act &
// Fused Parallel Policy+Value Head (dim3(microB, 2), SMEM union, 3-5x faster!)
// ============================================================================

template<int C_DIM, bool HAS_MASK>
__global__ void __launch_bounds__(256, 4)
trunkTipBnActKernel(
  const half* __restrict__ hIn,
  const uint8_t* __restrict__ maskU8,
  half* __restrict__ tipOut,
  const float* __restrict__ mergedScale,
  const float* __restrict__ mergedBias,
  int M, int Mp, int act
) {
  constexpr int VECS = C_DIM / 128; // 2 (256), 3 (384)
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 8 + warp;
  if (row >= Mp) return;

  half* dst = tipOut + (size_t)row * C_DIM;
  if (row >= M) {
    #pragma unroll
    for (int v = 0; v < VECS; v++) {
      int c = (v * 32 + lane) * 4;
      *reinterpret_cast<uint2*>(dst + c) = make_uint2(0u, 0u);
    }
    return;
  }
  if constexpr (HAS_MASK) {
    if (maskU8[row] == 0) {
      #pragma unroll
      for (int v = 0; v < VECS; v++) {
        int c = (v * 32 + lane) * 4;
        *reinterpret_cast<uint2*>(dst + c) = make_uint2(0u, 0u);
      }
      return;
    }
  }

  const half* src = hIn + (size_t)row * C_DIM;
  #pragma unroll
  for (int v = 0; v < VECS; v++) {
    int c = (v * 32 + lane) * 4;
    uint2 hraw = *reinterpret_cast<const uint2*>(src + c);
    float4 sv = __ldg(reinterpret_cast<const float4*>(mergedScale + c));
    float4 bv = __ldg(reinterpret_cast<const float4*>(mergedBias + c));
    float2 a = __half22float2(*reinterpret_cast<const half2*>(&hraw.x));
    float2 b = __half22float2(*reinterpret_cast<const half2*>(&hraw.y));
    float o0 = apply_activation(a.x * sv.x + bv.x, act);
    float o1 = apply_activation(a.y * sv.y + bv.y, act);
    float o2 = apply_activation(b.x * sv.z + bv.z, act);
    float o3 = apply_activation(b.y * sv.w + bv.w, act);
    *reinterpret_cast<uint2*>(dst + c) = make_uint2(pack_h2(o0, o1), pack_h2(o2, o3));
  }
}

template<typename PGV_T, bool HAS_MASK, int BOARD_LEN, int NWARPS, int MAX_PASS>
__global__ void __launch_bounds__(NWARPS * 32, 1)
fusedPolicyValueHeadKernel(
  const PGV_T* __restrict__ pgv,
  const uint8_t* __restrict__ maskU8,
  const float* __restrict__ maskSum,
  const float* __restrict__ g1Scale,
  const float* __restrict__ g1BiasBn,
  const float* __restrict__ wGpoolToBias,
  const float* __restrict__ p1Scale,
  const float* __restrict__ p1BiasBn,
  const float* __restrict__ wP2,
  const float* __restrict__ wGpoolToPass,
  const float* __restrict__ v1Scale,
  const float* __restrict__ v1BiasBn,
  const float* __restrict__ wOwn,
  const float* __restrict__ wV2,
  const float* __restrict__ bV2,
  const float* __restrict__ wV3,
  const float* __restrict__ bV3,
  const float* __restrict__ wSV3,
  const float* __restrict__ bSV3,
  float* __restrict__ outPolicy,
  float* __restrict__ outValue,
  float* __restrict__ outScoreValue,
  float* __restrict__ outOwnership,
  int bOff, int p1, int g1, int v1, int v2, int numVal, int numScoreVal, int PGV,
  int g1Act, int p1Act, int v1Act, int v2Act
) {
  constexpr int S = BOARD_LEN * BOARD_LEN;
  constexpr int POLICY_DIM = S + 1;
  const int bLoc = blockIdx.x;
  const int bGlobal = bOff + bLoc;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint8_t* m_b = HAS_MASK ? (maskU8 + (size_t)bLoc * S) : nullptr;
  const float div = HAS_MASK ? maskSum[bLoc] : (float)S;
  const float sqrtdiv = HAS_MASK ? sqrtf(div) : (float)BOARD_LEN;

  auto rd_pgv = [](const PGV_T* ptr) -> float {
    if constexpr (sizeof(PGV_T) == 2) return __half2float(__ldg(ptr));
    else return __ldg(ptr);
  };

  // Shared memory union overlaps Policy and Value SMEM (36.5 KB for W32 -> fits 48 KB static, STACK: 0!)
  __shared__ union {
    struct {
      float gSc[128], gBi[128], pSc[128], pBi[128], wP2[128];
      float gSum[NWARPS][128], gMx[NWARPS][128];
      float gpool[3 * 128], g1Bias[128];
    } pol;
    struct {
      float sc[128], bi[128], wo[128];
      float vSum[NWARPS][128];
      float vp[3 * 128], v2[256];
    } val;
  } sh;

  if (blockIdx.y == 0) {
    // ---- FAST PARALLEL ZERO-SPILL POLICY HEAD (v6.1) ----
    const PGV_T* pgv_b = pgv + (size_t)bLoc * S * PGV;
    if (tid < g1) { sh.pol.gSc[tid] = g1Scale[tid]; sh.pol.gBi[tid] = g1BiasBn[tid]; }
    if (tid < p1) { sh.pol.pSc[tid] = p1Scale[tid]; sh.pol.pBi[tid] = p1BiasBn[tid]; sh.pol.wP2[tid] = wP2[tid]; }
    __syncthreads();

    float rGSc[MAX_PASS], rGBi[MAX_PASS], gSum[MAX_PASS], gMx[MAX_PASS];
    #pragma unroll
    for (int p = 0; p < MAX_PASS; p++) {
      int c = p * 32 + lane;
      rGSc[p] = (c < g1) ? sh.pol.gSc[c] : 0.f;
      rGBi[p] = (c < g1) ? sh.pol.gBi[c] : 0.f;
      gSum[p] = 0.f;
      gMx[p]  = -1.f;
    }
    for (int xy = warp; xy < S; xy += NWARPS) {
      if constexpr (HAS_MASK) {
        if (m_b[xy] == 0) continue;
      }
      const PGV_T* row = pgv_b + (size_t)xy * PGV + p1;
      #pragma unroll
      for (int p = 0; p < MAX_PASS; p++) {
        int c = p * 32 + lane;
        if (c < g1) {
          float v = apply_activation(fmaf(rd_pgv(row + c), rGSc[p], rGBi[p]), g1Act);
          gSum[p] += v;
          gMx[p] = fmaxf(gMx[p], v);
        }
      }
    }
    #pragma unroll
    for (int p = 0; p < MAX_PASS; p++) {
      int c = p * 32 + lane;
      if (c < g1) { sh.pol.gSum[warp][c] = gSum[p]; sh.pol.gMx[warp][c] = gMx[p]; }
    }
    __syncthreads();

    if (tid < g1) {
      float sum = 0.f, mx = -1.f;
      #pragma unroll
      for (int w = 0; w < NWARPS; w++) { sum += sh.pol.gSum[w][tid]; mx = fmaxf(mx, sh.pol.gMx[w][tid]); }
      float mean = sum / div;
      sh.pol.gpool[tid]          = mean;
      sh.pol.gpool[g1 + tid]     = mean * (sqrtdiv - 14.0f) * 0.1f;
      sh.pol.gpool[2 * g1 + tid] = mx;
    }
    __syncthreads();

    const int gdim = 3 * g1;
    const int nSplitP = max(1, min(4, (NWARPS * 32 - 1) / p1));
    const int kChunk = (gdim + nSplitP - 1) / nSplitP;
    const int kSplit = tid / p1;
    const int cOut = tid - kSplit * p1;
    if (kSplit < nSplitP) {
      float acc = 0.f;
      int k0 = kSplit * kChunk, k1 = min(gdim, k0 + kChunk);
      for (int k = k0; k < k1; k++) acc += sh.pol.gpool[k] * __ldg(wGpoolToBias + (size_t)k * p1 + cOut);
      sh.pol.gSum[kSplit][cOut] = acc;
    } else if (tid == nSplitP * p1) {
      float pass = 0.f;
      for (int k = 0; k < gdim; k++) pass += sh.pol.gpool[k] * __ldg(wGpoolToPass + k);
      outPolicy[(size_t)bGlobal * POLICY_DIM + S] = pass;
    }
    __syncthreads();
    if (tid < p1) {
      float acc = 0.f;
      for (int sp = 0; sp < nSplitP; sp++) acc += sh.pol.gSum[sp][tid];
      sh.pol.g1Bias[tid] = acc;
    }
    __syncthreads();

    float rPSc[MAX_PASS], rPBi[MAX_PASS], rWP2[MAX_PASS], rGB[MAX_PASS];
    #pragma unroll
    for (int p = 0; p < MAX_PASS; p++) {
      int c = p * 32 + lane;
      bool ok = (c < p1);
      rPSc[p] = ok ? sh.pol.pSc[c] : 0.f;
      rPBi[p] = ok ? sh.pol.pBi[c] : 0.f;
      rWP2[p] = ok ? sh.pol.wP2[c] : 0.f;
      rGB[p]  = ok ? sh.pol.g1Bias[c] : 0.f;
    }
    for (int xy = warp; xy < S; xy += NWARPS) {
      if constexpr (HAS_MASK) {
        if (m_b[xy] == 0) {
          if (lane == 0) outPolicy[(size_t)bGlobal * POLICY_DIM + xy] = 0.0f;
          continue;
        }
      }
      const PGV_T* row = pgv_b + (size_t)xy * PGV;
      float acc = 0.f;
      #pragma unroll
      for (int p = 0; p < MAX_PASS; p++) {
        int c = p * 32 + lane;
        if (c < p1) acc = fmaf(apply_activation(fmaf(rd_pgv(row + c) + rGB[p], rPSc[p], rPBi[p]), p1Act), rWP2[p], acc);
      }
      acc += __shfl_xor_sync(0xffffffff, acc, 16);
      acc += __shfl_xor_sync(0xffffffff, acc, 8);
      acc += __shfl_xor_sync(0xffffffff, acc, 4);
      acc += __shfl_xor_sync(0xffffffff, acc, 2);
      acc += __shfl_xor_sync(0xffffffff, acc, 1);
      if (lane == 0) outPolicy[(size_t)bGlobal * POLICY_DIM + xy] = acc;
    }
  } else {
    // ---- FAST PARALLEL ZERO-SPILL VALUE HEAD (v6.1) ----
    const PGV_T* base = pgv + (size_t)bLoc * S * PGV + (p1 + g1);
    const float s1 = (sqrtdiv - 14.0f) * 0.1f;
    const float s2 = (sqrtdiv - 14.0f) * (sqrtdiv - 14.0f) * 0.01f - 0.1f;
    if (tid < v1) { sh.val.sc[tid] = v1Scale[tid]; sh.val.bi[tid] = v1BiasBn[tid]; sh.val.wo[tid] = wOwn[tid]; }
    __syncthreads();

    float rSc[MAX_PASS], rBi[MAX_PASS], rWo[MAX_PASS], cSum[MAX_PASS];
    #pragma unroll
    for (int p = 0; p < MAX_PASS; p++) {
      int c = p * 32 + lane;
      bool ok = (c < v1);
      rSc[p] = ok ? sh.val.sc[c] : 0.f;
      rBi[p] = ok ? sh.val.bi[c] : 0.f;
      rWo[p] = ok ? sh.val.wo[c] : 0.f;
      cSum[p] = 0.f;
    }
    for (int xy = warp; xy < S; xy += NWARPS) {
      if constexpr (HAS_MASK) {
        if (m_b[xy] == 0) {
          if (lane == 0) outOwnership[(size_t)bGlobal * S + xy] = 0.0f;
          continue;
        }
      }
      const PGV_T* row = base + (size_t)xy * PGV;
      float own = 0.f;
      #pragma unroll
      for (int p = 0; p < MAX_PASS; p++) {
        int c = p * 32 + lane;
        if (c < v1) {
          float v = apply_activation(fmaf(rd_pgv(row + c), rSc[p], rBi[p]), v1Act);
          cSum[p] += v;
          own = fmaf(v, rWo[p], own);
        }
      }
      own += __shfl_xor_sync(0xffffffff, own, 16);
      own += __shfl_xor_sync(0xffffffff, own, 8);
      own += __shfl_xor_sync(0xffffffff, own, 4);
      own += __shfl_xor_sync(0xffffffff, own, 2);
      own += __shfl_xor_sync(0xffffffff, own, 1);
      if (lane == 0) outOwnership[(size_t)bGlobal * S + xy] = own;
    }
    #pragma unroll
    for (int p = 0; p < MAX_PASS; p++) {
      int c = p * 32 + lane;
      if (c < v1) sh.val.vSum[warp][c] = cSum[p];
    }
    __syncthreads();

    if (tid < v1) {
      float tot = 0.f;
      #pragma unroll
      for (int w = 0; w < NWARPS; w++) tot += sh.val.vSum[w][tid];
      float mean = tot / div;
      sh.val.vp[tid]          = mean;
      sh.val.vp[v1 + tid]     = mean * s1;
      sh.val.vp[2 * v1 + tid] = mean * s2;
    }
    __syncthreads();

    float* vSplitBuf = &sh.val.vSum[0][0];
    const int vdim = 3 * v1;
    const int nSplit = max(1, min((NWARPS * 128) / v2, (NWARPS * 32) / v2));
    const int kChunk = (vdim + nSplit - 1) / nSplit;
    const int kSplit = tid / v2;
    const int cOut = tid - kSplit * v2;
    if (kSplit < nSplit) {
      float acc = (kSplit == 0) ? bV2[cOut] : 0.f;
      int k0 = kSplit * kChunk, k1 = min(vdim, k0 + kChunk);
      for (int k = k0; k < k1; k++) acc += sh.val.vp[k] * __ldg(wV2 + (size_t)k * v2 + cOut);
      vSplitBuf[kSplit * v2 + cOut] = acc;
    }
    __syncthreads();
    if (tid < v2) {
      float acc = 0.f;
      for (int sp = 0; sp < nSplit; sp++) acc += vSplitBuf[sp * v2 + tid];
      sh.val.v2[tid] = apply_activation(acc, v2Act);
    }
    __syncthreads();

    if (tid < numVal) {
      float acc = bV3[tid];
      for (int k = 0; k < v2; k++) acc += sh.val.v2[k] * __ldg(wV3 + (size_t)k * numVal + tid);
      outValue[(size_t)bGlobal * numVal + tid] = acc;
    } else if (tid < numVal + numScoreVal) {
      int sv = tid - numVal;
      float acc = bSV3[sv];
      for (int k = 0; k < v2; k++) acc += sh.val.v2[k] * __ldg(wSV3 + (size_t)k * numScoreVal + sv);
      outScoreValue[(size_t)bGlobal * numScoreVal + sv] = acc;
    }
  }
}

// ============================================================================
// cuBLASLt Plans
// ============================================================================

// Only the board kernels of identical GPU types share a scheduling lock.
// Lt descriptors and all per-ordinal plan objects stay on the owning GPU.
struct BoardPlans {
  std::mutex ltMutex;
  std::mutex legacyMutex;
  std::mutex hybridMutex;
  std::map<std::tuple<int, int, int, int, int, int, int>, cublasLtMatmulAlgo_t> blkAlgoCache;
  std::map<std::tuple<int, int, int, int, int, int, int, int>, cublasLtMatmulAlgo_t> denseAlgoCache;
  std::map<std::tuple<int, int, int, int, int, int, int, int, int>, int> attnVariantCache;
  std::map<std::tuple<int, int, int, int, int, int>, int> i8GemmVariantCache;
  std::map<std::tuple<int, int, int, int, int>, int> i8DualVariantCache;
  std::map<std::tuple<int, int, int, int>, int> i8OutGrpVariantCache;
  std::map<std::tuple<int, int, int, int, int>, int> i8DualGrpVariantCache;
  std::map<std::tuple<int, int, int, int, int>, int> i8DnGrpVariantCache;
  std::map<std::tuple<int, int, int, int, int>, int> i8DnGrp128VariantCache;
  std::map<std::tuple<int, int, int, int, int, int>, int> i8DualBlkVariantCache;
  std::map<std::tuple<int, int, int, int, int, int, int>, bool> useAttnGrp32Cache;
  std::map<std::tuple<int, int, int, int, int, int>, int> ffnInt8ModeCache;
  std::map<std::tuple<int, int, int, int>, std::pair<bool, int>> fusedOutRmsCache;
  std::map<std::tuple<int, int, int, int>, std::pair<bool, int>> fusedDnRmsCache;
};

struct BlkGemmPlan {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool initialized = false;
  bool isNvfp4 = false;
  float beta = 0.0f;

  void init(int gpuIdx, cublasLtHandle_t lt, void* ws, size_t wsSize,
            int Mp, int N, int K, bool nv4, float betaVal,
            void* dummyA, void* dummyB, void* dummySA, void* dummySB, void* dummyC, TuneMode policy, const TimingCache& disk) {
    const std::string tag = "block-" + std::to_string(Mp) + "-" + std::to_string(N) + "-" +
      std::to_string(K) + "-" + std::to_string(nv4) + "-" + std::to_string(betaVal > 0.5f);
    isNvfp4 = nv4;
    beta = betaVal;
    FC_CHECK_LT(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    cublasLtMatmulMatrixScale_t sm = nv4 ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)));
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)));
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummySB, sizeof(dummySB)));
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummySA, sizeof(dummySA)));

    cudaDataType_t et = nv4 ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
    FC_CHECK_LT(cublasLtMatrixLayoutCreate(&layA, et, K, N, K));
    FC_CHECK_LT(cublasLtMatrixLayoutCreate(&layB, et, K, Mp, K));
    FC_CHECK_LT(cublasLtMatrixLayoutCreate(&layC, CUDA_R_16F, N, Mp, N));

    auto& plans = disk.group<BoardPlans>();
    std::lock_guard<std::mutex> lock(plans.ltMutex);
    auto cacheKey = std::make_tuple(gpuIdx, Mp, N, K, (int)nv4, (int)(betaVal > 0.5f), (int)policy);
    auto it = plans.blkAlgoCache.find(cacheKey);
    if (it != plans.blkAlgoCache.end()) {
      algo = it->second;
      initialized = true;
      return;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    FC_CHECK_LT(cublasLtMatmulPreferenceCreate(&pref));
    FC_CHECK_LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsSize, sizeof(wsSize)));
    const int kMax = 64;
    cublasLtMatmulHeuristicResult_t res[kMax];
    int nRes = 0;
    FC_CHECK_LT(cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layC, layC, pref, kMax, res, &nRes));

    float alpha = 1.0f;
    float bestMs = 1e9f;
    int bestIdx = -1;
    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    FC_CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    FC_CHECK_CUDA(cudaEventCreate(&e0));
    FC_CHECK_CUDA(cudaEventCreate(&e1));

    const auto saved = disk.read(tag, {nRes});
    bool hit = false;
    for (int pass = saved.empty() ? 0 : -1; pass < nRes; pass++) {
      const int i = pass < 0 ? saved[0] : pass;
      if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
      int32_t splitK = 1;
      size_t attrSz = 0;
      if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitK, sizeof(splitK), &attrSz) == CUBLAS_STATUS_SUCCESS && splitK > 1)
        continue;
      if (cublasLtMatmul(lt, desc, &alpha, dummyB, layA, dummyA, layB, &beta, dummyC, layC, dummyC, layC, &res[i].algo, ws, wsSize, st) != CUBLAS_STATUS_SUCCESS)
        continue;
      FC_CHECK_CUDA(cudaStreamSynchronize(st));
      if (pass < 0 || policy == TuneMode::Preset) { bestIdx = i; hit = pass < 0; break; }
      if (!disk.useCudaGraphs) {
        const float ms = timeDirect(st, e0, e1, 4, [&]() {
          for (int r = 0; r < 10; r++)
            FC_CHECK_LT(cublasLtMatmul(lt, desc, &alpha, dummyB, layA, dummyA, layB, &beta, dummyC, layC, dummyC, layC, &res[i].algo, ws, wsSize, st));
        });
        if (ms < bestMs) { bestMs = ms; bestIdx = i; }
        continue;
      }
      cudaGraph_t g = nullptr;
      cudaGraphExec_t inst = nullptr;
      FC_CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
      for (int r = 0; r < 10; r++)
        FC_CHECK_LT(cublasLtMatmul(lt, desc, &alpha, dummyB, layA, dummyA, layB, &beta, dummyC, layC, dummyC, layC, &res[i].algo, ws, wsSize, st));
      FC_CHECK_CUDA(cudaStreamEndCapture(st, &g));
      FC_CHECK_CUDA(cudaGraphInstantiate(&inst, g, nullptr, nullptr, 0));
      FC_CHECK_CUDA(cudaGraphLaunch(inst, st));
      FC_CHECK_CUDA(cudaStreamSynchronize(st));
      FC_CHECK_CUDA(cudaEventRecord(e0, st));
      for (int r = 0; r < 4; r++) FC_CHECK_CUDA(cudaGraphLaunch(inst, st));
      FC_CHECK_CUDA(cudaEventRecord(e1, st));
      FC_CHECK_CUDA(cudaEventSynchronize(e1));
      float ms = 0.0f;
      FC_CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
      if (ms < bestMs) { bestMs = ms; bestIdx = i; }
      FC_CHECK_CUDA(cudaGraphExecDestroy(inst));
      FC_CHECK_CUDA(cudaGraphDestroy(g));
    }

    FC_CHECK_CUDA(cudaEventDestroy(e0));
    FC_CHECK_CUDA(cudaEventDestroy(e1));
    FC_CHECK_CUDA(cudaStreamDestroy(st));
    cublasLtMatmulPreferenceDestroy(pref);

    if (bestIdx < 0) {
      throw std::runtime_error("FastCUDA BlkGemmPlan: no valid cuBLASLt heuristic found");
    }
    algo = res[bestIdx].algo;
    if (!hit) disk.save(tag, {bestIdx});
    plans.blkAlgoCache[cacheKey] = algo;
    initialized = true;
  }

  void run(cublasLtHandle_t lt, void* ws, size_t wsSize,
           const void* A, const void* sA, const void* W, const void* sW,
           const void* C, void* D, float alpha, cudaStream_t stream) const {
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sW, sizeof(sW)));
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sA, sizeof(sA)));
    FC_CHECK_LT(cublasLtMatmul(lt, desc, &alpha, W, layA, A, layB, &beta, C, layC, D, layC, &algo, ws, wsSize, stream));
  }

  void destroy() noexcept {
    if (desc) cublasLtMatmulDescDestroy(desc);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layC) cublasLtMatrixLayoutDestroy(layC);
    desc = nullptr; layA = layB = layC = nullptr;
    initialized = false;
  }
};

struct DenseGemmPlan {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool initialized = false;
  bool scaleFp16 = false;

  void init(int gpuIdx, cublasLtHandle_t lt, void* ws, size_t wsSize,
            int M, int N, int K, cudaDataType_t dtypeAB, cudaDataType_t dtypeC,
            void* dummyA, void* dummyB, void* dummyC,
            cublasComputeType_t computeType, TuneMode policy, const TimingCache& disk) {
    const std::string tag = "dense-" + std::to_string(M) + "-" + std::to_string(N) + "-" +
      std::to_string(K) + "-" + std::to_string((int)computeType);
    scaleFp16 = (computeType == CUBLAS_COMPUTE_16F);
    FC_CHECK_LT(cublasLtMatmulDescCreate(&desc, computeType, scaleFp16 ? CUDA_R_16F : CUDA_R_32F));
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    FC_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

    FC_CHECK_LT(cublasLtMatrixLayoutCreate(&layA, dtypeAB, K, N, K));
    FC_CHECK_LT(cublasLtMatrixLayoutCreate(&layB, dtypeAB, K, M, K));
    FC_CHECK_LT(cublasLtMatrixLayoutCreate(&layC, dtypeC,  N, M, N));

    auto& plans = disk.group<BoardPlans>();
    std::lock_guard<std::mutex> lock(plans.ltMutex);
    auto cacheKey = std::make_tuple(gpuIdx, M, N, K, (int)dtypeAB, (int)dtypeC, (int)computeType, (int)policy);
    auto it = plans.denseAlgoCache.find(cacheKey);
    if (it != plans.denseAlgoCache.end()) {
      algo = it->second;
      initialized = true;
      return;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    FC_CHECK_LT(cublasLtMatmulPreferenceCreate(&pref));
    FC_CHECK_LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsSize, sizeof(wsSize)));
    const int kMax = 16;
    cublasLtMatmulHeuristicResult_t res[kMax];
    float alphaF = 1.0f, betaF = 0.0f;
    __half alphaH = __float2half(1.0f), betaH = __float2half(0.0f);
    const void* aPtr = scaleFp16 ? (const void*)&alphaH : (const void*)&alphaF;
    const void* bPtr = scaleFp16 ? (const void*)&betaH  : (const void*)&betaF;
    float bestMs = 1e9f;
    int bestIdx = -1;
    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    FC_CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    FC_CHECK_CUDA(cudaEventCreate(&e0));
    FC_CHECK_CUDA(cudaEventCreate(&e1));

    bool hit = false;
    auto tryCandidates = [&]() {
      int nRes = 0;
      FC_CHECK_LT(cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layC, layC, pref, kMax, res, &nRes));
      const auto saved = disk.read(tag, {nRes});
      for (int pass = saved.empty() ? 0 : -1; pass < nRes; pass++) {
        const int i = pass < 0 ? saved[0] : pass;
        if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > wsSize) continue;
        int32_t splitK = 1;
        size_t attrSz = 0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitK, sizeof(splitK), &attrSz) == CUBLAS_STATUS_SUCCESS && splitK > 1)
          continue;
        if (cublasLtMatmul(lt, desc, aPtr, dummyB, layA, dummyA, layB, bPtr, dummyC, layC, dummyC, layC, &res[i].algo, ws, wsSize, st) != CUBLAS_STATUS_SUCCESS)
          continue;
        FC_CHECK_CUDA(cudaStreamSynchronize(st));
        if (pass < 0 || policy == TuneMode::Preset) { bestIdx = i; hit = pass < 0; break; }
        FC_CHECK_CUDA(cudaEventRecord(e0, st));
        for (int r = 0; r < 10; r++)
          FC_CHECK_LT(cublasLtMatmul(lt, desc, aPtr, dummyB, layA, dummyA, layB, bPtr, dummyC, layC, dummyC, layC, &res[i].algo, ws, wsSize, st));
        FC_CHECK_CUDA(cudaEventRecord(e1, st));
        FC_CHECK_CUDA(cudaEventSynchronize(e1));
        float ms = 0.0f;
        FC_CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
        if (ms < bestMs) { bestMs = ms; bestIdx = i; }
      }
    };
    tryCandidates();
    if (bestIdx < 0) {
      // Some small stem matrices get exclusively split-K suggestions
      // (e.g. M=1408, N=K=256 on SM89). Preserve deterministic reductions
      // and the selected compute type. Asking for more results alone may
      // still return only split-K algorithms.
      const uint32_t noReduction = CUBLASLT_REDUCTION_SCHEME_NONE;
      FC_CHECK_LT(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &noReduction, sizeof(noReduction)
      ));
      tryCandidates();
    }

    FC_CHECK_CUDA(cudaEventDestroy(e0));
    FC_CHECK_CUDA(cudaEventDestroy(e1));
    FC_CHECK_CUDA(cudaStreamDestroy(st));
    cublasLtMatmulPreferenceDestroy(pref);

    if (bestIdx < 0) {
      throw std::runtime_error("FastCUDA DenseGemmPlan: no valid cuBLASLt heuristic found (M=" +
        std::to_string(M) + " N=" + std::to_string(N) + " K=" + std::to_string(K) + ")");
    }
    algo = res[bestIdx].algo;
    if (!hit) disk.save(tag, {bestIdx});
    plans.denseAlgoCache[cacheKey] = algo;
    initialized = true;
  }

  void run(cublasLtHandle_t lt, void* ws, size_t wsSize,
           const void* A, const void* W, void* D, cudaStream_t stream) const {
    float alphaF = 1.0f, betaF = 0.0f;
    __half alphaH = __float2half(1.0f), betaH = __float2half(0.0f);
    const void* aPtr = scaleFp16 ? (const void*)&alphaH : (const void*)&alphaF;
    const void* bPtr = scaleFp16 ? (const void*)&betaH  : (const void*)&betaF;
    FC_CHECK_LT(cublasLtMatmul(lt, desc, aPtr, W, layA, A, layB, bPtr, D, layC, D, layC, &algo, ws, wsSize, stream));
  }

  void destroy() noexcept {
    if (desc) cublasLtMatmulDescDestroy(desc);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layC) cublasLtMatrixLayoutDestroy(layC);
    desc = nullptr; layA = layB = layC = nullptr;
    initialized = false;
  }
};

// Projection quantization kind per weight matrix
enum class ProjQuant : uint8_t { MXFP8 = 0, NVFP4 = 1, INT8 = 2 };

struct DeviceLayerWeights {
  half* norm1_gamma = nullptr;
  float norm1_eps = 1e-6f;
  half* q_gamma = nullptr;
  float q_eps = 1e-6f;
  half* k_gamma = nullptr;
  float k_eps = 1e-6f;
  half2* rope_cos_sin = nullptr;
  half* norm2_gamma = nullptr;
  float norm2_eps = 1e-6f;

  // Weight & scale pointers (s_* is SWIZZLE_32_4_4 uint8* for MXFP8/NVFP4, or float* per-channel scale for INT8!)
  uint8_t* w_qkv  = nullptr; void* s_qkv  = nullptr; float alpha_qkv  = 1.0f; ProjQuant qkv_q  = ProjQuant::MXFP8;
  uint8_t* w_out  = nullptr; void* s_out  = nullptr; float alpha_out  = 1.0f; ProjQuant out_q  = ProjQuant::MXFP8;
  uint8_t* w_ug   = nullptr; void* s_ug   = nullptr; float alpha_ug   = 1.0f; ProjQuant ug_q   = ProjQuant::MXFP8;
  uint8_t* w_down = nullptr; void* s_down = nullptr; float alpha_down = 1.0f; ProjQuant down_q = ProjQuant::MXFP8;
  float clip = 0.0f;
};

template<typename T>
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

void packMatrixMxfp8OnGpu(
  const std::vector<float>& wHost, int N, int K,
  uint8_t*& d_q, void*& d_s, std::vector<void*>& owned, cudaStream_t stream
) {
  float* d_tmp = nullptr;
  FC_CHECK_CUDA(cudaMalloc(&d_tmp, (size_t)N * K * sizeof(float)));
  FC_CHECK_CUDA(cudaMemcpyAsync(d_tmp, wHost.data(), (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice, stream));

  FC_CHECK_CUDA(cudaMalloc(&d_q, (size_t)N * K));
  owned.push_back(d_q);
  uint8_t* d_su8 = nullptr;
  const size_t sBytes = (size_t)(N / 128) * (K / 128) * 512;
  FC_CHECK_CUDA(cudaMalloc(&d_su8, sBytes));
  owned.push_back(d_su8);
  FC_CHECK_CUDA(cudaMemsetAsync(d_su8, 0, sBytes, stream));
  d_s = d_su8;

  const int totalWarps = N * (K / 32);
  const int blocks = (totalWarps + 7) / 8;
  packWeightMxfp8Kernel<<<blocks, 256, 0, stream>>>(d_tmp, d_q, d_su8, N, K);
  FC_CHECK_CUDA(cudaPeekAtLastError());
  FC_CHECK_CUDA(cudaStreamSynchronize(stream));
  FC_CHECK_CUDA(cudaFree(d_tmp));
}

void packMatrixInt8OnGpu(
  const std::vector<float>& wHost, int N, int K,
  uint8_t*& d_q, void*& d_s, std::vector<void*>& owned, cudaStream_t stream
) {
  float* d_tmp = nullptr;
  FC_CHECK_CUDA(cudaMalloc(&d_tmp, (size_t)N * K * sizeof(float)));
  FC_CHECK_CUDA(cudaMemcpyAsync(d_tmp, wHost.data(), (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice, stream));

  FC_CHECK_CUDA(cudaMalloc(&d_q, (size_t)N * K));
  owned.push_back(d_q);
  float* d_sf = nullptr;
  FC_CHECK_CUDA(cudaMalloc(&d_sf, (size_t)N * sizeof(float)));
  owned.push_back(d_sf);
  d_s = d_sf;

  packWeightInt8Kernel<<<N, 256, 0, stream>>>(d_tmp, reinterpret_cast<int8_t*>(d_q), d_sf, N, K);
  FC_CHECK_CUDA(cudaPeekAtLastError());
  FC_CHECK_CUDA(cudaStreamSynchronize(stream));
  FC_CHECK_CUDA(cudaFree(d_tmp));
}

// v5.1: Pack Dual-FFN W_ug [2*FFN, C] into 64-col tile-interleaved [FFN/64, 2, 64, C] (and s_ug [FFN/64, 2, 64])
// for All-INT8 mode so W_up & W_gt sit adjacent per 64-col tile in DRAM/L2 (zero SM120 change, 100% bit-exact!).
void packUgInterleavedInt8OnGpu(
  const std::vector<float>& wHost, int FFN, int C,
  uint8_t*& d_q, void*& d_s, std::vector<void*>& owned, cudaStream_t stream
) {
  std::vector<float> wIl((size_t)2 * FFN * C);
  const int nTiles = FFN / 64;
  const size_t tileBytes = (size_t)64 * C * sizeof(float);
  for (int t = 0; t < nTiles; t++) {
    std::memcpy(wIl.data() + (size_t)(t * 128     ) * C, wHost.data() + (size_t)(t * 64      ) * C, tileBytes);
    std::memcpy(wIl.data() + (size_t)(t * 128 + 64) * C, wHost.data() + (size_t)(FFN + t * 64) * C, tileBytes);
  }
  packMatrixInt8OnGpu(wIl, 2 * FFN, C, d_q, d_s, owned, stream);
}

float packMatrixNvfp4RtnOnGpu(
  const std::vector<float>& wHost, int N, int K,
  uint8_t*& d_q, void*& d_s, std::vector<void*>& owned, cudaStream_t stream,
  bool useRht16 = false, bool interleaveUg64 = false
) {
  std::vector<float> wRot;
  const float* srcPtr = wHost.data();
  if (useRht16) {
    wRot.resize((size_t)N * K);
    const size_t nGrps = (size_t)N * (K / 16);
    for (size_t g = 0; g < nGrps; g++) {
      const float* in = wHost.data() + g * 16;
      float* out = wRot.data() + g * 16;
      float a[16];
      for (int i = 0; i < 16; i += 2) { a[i] = in[i] + in[i + 1]; a[i + 1] = in[i] - in[i + 1]; }
      float b[16];
      for (int i = 0; i < 16; i += 4) {
        b[i] = a[i] + a[i + 2]; b[i + 1] = a[i + 1] + a[i + 3];
        b[i + 2] = a[i] - a[i + 2]; b[i + 3] = a[i + 1] - a[i + 3];
      }
      float c[16];
      for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; j++) { c[i + j] = b[i + j] + b[i + j + 4]; c[i + j + 4] = b[i + j] - b[i + j + 4]; }
      }
      for (int j = 0; j < 8; j++) { out[j] = 0.25f * (c[j] + c[j + 8]); out[j + 8] = 0.25f * (c[j] - c[j + 8]); }
    }
    srcPtr = wRot.data();
  }
  float amax = 1e-12f;
  const size_t totalElts = (size_t)N * K;
  for (size_t idx = 0; idx < totalElts; idx++) { float a = std::fabs(srcPtr[idx]); if (a > amax) amax = a; }
  const float gW = amax / (6.0f * 448.0f);
  const float inv_gW = 1.0f / gW;

  float* d_tmp = nullptr;
  FC_CHECK_CUDA(cudaMalloc(&d_tmp, totalElts * sizeof(float)));
  FC_CHECK_CUDA(cudaMemcpyAsync(d_tmp, srcPtr, totalElts * sizeof(float), cudaMemcpyHostToDevice, stream));

  const size_t qBytes = (size_t)N * (K / 2);
  FC_CHECK_CUDA(cudaMalloc(&d_q, qBytes));
  owned.push_back(d_q);
  uint8_t* d_su8 = nullptr;
  const size_t sBytes = (size_t)(N / 128) * (K / 64) * 512;
  FC_CHECK_CUDA(cudaMalloc(&d_su8, sBytes));
  owned.push_back(d_su8);
  FC_CHECK_CUDA(cudaMemsetAsync(d_su8, 0, sBytes, stream));
  d_s = d_su8;

  const int totalGrps = N * (K / 16);
  const int blocks = (totalGrps + 31) / 32;
  if (interleaveUg64) {
    uint8_t* d_raw = nullptr;
    FC_CHECK_CUDA(cudaMalloc(&d_raw, qBytes));
    packWeightNvfp4RtnKernel<<<blocks, 256, 0, stream>>>(d_tmp, d_raw, d_su8, N, K, inv_gW / 6.0f, inv_gW);
    FC_CHECK_CUDA(cudaPeekAtLastError());
    const int nTiles = (N / 2) / 64;
    const size_t tileBytes = (size_t)64 * (K / 2);
    for (int t = 0; t < nTiles; t++) {
      FC_CHECK_CUDA(cudaMemcpyAsync(d_q + (size_t)(2 * t)     * tileBytes, d_raw + (size_t)t            * tileBytes, tileBytes, cudaMemcpyDeviceToDevice, stream));
      FC_CHECK_CUDA(cudaMemcpyAsync(d_q + (size_t)(2 * t + 1) * tileBytes, d_raw + (size_t)(nTiles + t) * tileBytes, tileBytes, cudaMemcpyDeviceToDevice, stream));
    }
    FC_CHECK_CUDA(cudaStreamSynchronize(stream));
    FC_CHECK_CUDA(cudaFree(d_raw));
  } else {
    packWeightNvfp4RtnKernel<<<blocks, 256, 0, stream>>>(d_tmp, d_q, d_su8, N, K, inv_gW / 6.0f, inv_gW);
    FC_CHECK_CUDA(cudaPeekAtLastError());
    FC_CHECK_CUDA(cudaStreamSynchronize(stream));
  }
  FC_CHECK_CUDA(cudaFree(d_tmp));
  return gW;
}

} // namespace

// ============================================================================
// Mode Parsing & BWQ1 Sidecar Loader
// ============================================================================

const char* modeToString(FastCudaMode mode) {
  if (mode == FastCudaMode::B24) return "b24";
  if (mode == FastCudaMode::B36) return "b36";
  switch (mode) {
    case FastCudaMode::AUTO:               return "auto";
    case FastCudaMode::MXFP8:              return "mxfp8";
    case FastCudaMode::PERF_DN_NVFP4:      return "perf_dn_nvfp4";
    case FastCudaMode::PERF_HYB16_NVFP4:   return "perf_hyb16_nvfp4";
    case FastCudaMode::PERF_HYB20_NVFP4:   return "perf_hyb20_nvfp4";
    case FastCudaMode::HYB_FFN_NVFP4:      return "hyb_ffn_nvfp4";
    case FastCudaMode::HYB_FFN_NVFP4_FP8A: return "hyb_ffn_nvfp4_fp8a";
    case FastCudaMode::INT8:               return "int8";
    case FastCudaMode::PERF_INT8_MX8:      return "perf_int8_mx8";
    case FastCudaMode::PERF_INT8_MX8_FP8A: return "perf_int8_mx8_fp8a";
    case FastCudaMode::MXFP8_FP8A:         return "mxfp8_fp8a";
    case FastCudaMode::PERF_INT8_DN4:      return "perf_int8_dn4";
    case FastCudaMode::PERF_INT8_NV4:      return "perf_int8_nv4";
    case FastCudaMode::PERF_NV4_ALL:       return "perf_nv4_all";
    default:                                return "unknown";
  }
}

FastCudaMode parseModeString(const std::string& s, bool& ok) {
  ok = true;
  if (s == "auto") return FastCudaMode::AUTO;
  if (s == "mxfp8") return FastCudaMode::MXFP8;
  if (s == "perf_dn_nvfp4") return FastCudaMode::PERF_DN_NVFP4;
  if (s == "perf_hyb16_nvfp4") return FastCudaMode::PERF_HYB16_NVFP4;
  if (s == "perf_hyb20_nvfp4") return FastCudaMode::PERF_HYB20_NVFP4;
  if (s == "hyb_ffn_nvfp4") return FastCudaMode::HYB_FFN_NVFP4;
  if (s == "hyb_ffn_nvfp4_fp8a") return FastCudaMode::HYB_FFN_NVFP4_FP8A;
  if (s == "int8") return FastCudaMode::INT8;
  if (s == "perf_int8_mx8") return FastCudaMode::PERF_INT8_MX8;
  if (s == "perf_int8_mx8_fp8a") return FastCudaMode::PERF_INT8_MX8_FP8A;
  if (s == "mxfp8_fp8a") return FastCudaMode::MXFP8_FP8A;
  if (s == "perf_int8_dn4") return FastCudaMode::PERF_INT8_DN4;
  if (s == "perf_int8_nv4") return FastCudaMode::PERF_INT8_NV4;
  if (s == "perf_nv4_all") return FastCudaMode::PERF_NV4_ALL;
  ok = false;
  return FastCudaMode::AUTO;
}

bool loadQuantSidecar(const std::string& path, QuantSidecarData& out, std::string& errMsg) {
  out = QuantSidecarData();
  std::ifstream in(path, std::ios::binary);
  if (!in) { errMsg = "could not open BWQ file: " + path; return false; }
  char magic[4] = {};
  in.read(magic, 4);
  if (!in || std::memcmp(magic, "BWQ1", 4) != 0) { errMsg = "invalid BWQ1 magic in: " + path; return false; }
  uint32_t hdr[7] = {};
  in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
  if (!in) { errMsg = "truncated BWQ1 header in: " + path; return false; }
  const uint32_t version = hdr[0], numLayers = hdr[1], C = hdr[2], FFN = hdr[3];
  if (version != 1 || (C != 384 && C != 256) || (FFN != 1024 && FFN != 768) || numLayers == 0 || numLayers > 256) {
    errMsg = "unsupported BWQ1 header shape in: " + path;
    return false;
  }

  out.numLayers = numLayers;
  out.trunkChannels = C;
  out.ffnChannels = FFN;
  out.layers.resize(numLayers);
  const size_t wUgBytes = (size_t)(2 * FFN) * (C / 2);
  const size_t sUgBytes = (size_t)(2 * FFN / 128) * (C / 64) * 512;
  const size_t wDnBytes = (size_t)C * (FFN / 2);
  const size_t sDnBytes = (size_t)(C / 128) * (FFN / 64) * 512;
  for (uint32_t i = 0; i < numLayers; i++) {
    QuantSidecarLayer& L = out.layers[i];
    in.read(reinterpret_cast<char*>(&L.g_ug), sizeof(float));
    in.read(reinterpret_cast<char*>(&L.g_dn), sizeof(float));
    L.w_ug.resize(wUgBytes); L.s_ug.resize(sUgBytes);
    L.w_dn.resize(wDnBytes); L.s_dn.resize(sDnBytes);
    in.read(reinterpret_cast<char*>(L.w_ug.data()), (std::streamsize)L.w_ug.size());
    in.read(reinterpret_cast<char*>(L.s_ug.data()), (std::streamsize)L.s_ug.size());
    in.read(reinterpret_cast<char*>(L.w_dn.data()), (std::streamsize)L.w_dn.size());
    in.read(reinterpret_cast<char*>(L.s_dn.data()), (std::streamsize)L.s_dn.size());
    if (!in) { errMsg = "truncated BWQ1 layer payload at layer " + std::to_string(i); return false; }
  }
  out.loaded = true;
  out.path = path;
  return true;
}

// ============================================================================
// FastCudaFullEngineImpl
// ============================================================================

// All shape-dependent descriptors live on the owning GPU. Only one
// CPU worker uses a handle, and a captured graph stores its own arguments.
struct ChunkPlan {
  int microB = 0;
  int M = 0;
  int Mp = 0;
  int Mp_alloc = 0;
  DenseGemmPlan plan_stem_fp16;
  DenseGemmPlan plan_head_fp32;
  BlkGemmPlan plan_qkv_mx8, plan_qkv_nv4, plan_out_mx8, plan_ug_mx8, plan_dn_mx8, plan_dn_nv4;

  void setSize(int batch, int area) {
    microB = batch;
    M = batch * area;
    Mp = ((M + 127) / 128) * 128;
    Mp_alloc = ((M + 383) / 384) * 384;
  }

  void release() noexcept {
    plan_stem_fp16.destroy();
    plan_head_fp32.destroy();
    plan_qkv_mx8.destroy();
    plan_qkv_nv4.destroy();
    plan_out_mx8.destroy();
    plan_ug_mx8.destroy();
    plan_dn_mx8.destroy();
    plan_dn_nv4.destroy();
  }
};

struct FastCudaFullEngineImpl : ChunkPlan {
  std::vector<ChunkPlan> tails;
  struct PartialGraph {
    int batch = 0;
    cudaGraphExec_t exec = nullptr;
  };
  std::vector<PartialGraph> partialGraphs;
  std::shared_ptr<PackedTrunk> packedTrunk;

  int gpuIdx = 0;
  BoardPlans* plans = nullptr;
  int boardLen = 15;
  int S = 225;
  int maskWords = 8;
  int totalB = 0;
  int nChunks = 0;

  int C_DIM = 384;
  int H_DIM = 12;
  int FFN_DIM = 1024;
  int nLayers = 36;
  bool useQKNorm = true;
  bool inputsUseNHWC = true;
  bool hasMask = false;
  FastCudaMode mode = FastCudaMode::MXFP8;
  bool useFp8Attn = false;
  bool usedSidecar = false;
  bool isSm120Dev = true;
  bool multiStream = false;
  int attnVariant = 0;
  int attnGrpVariant = 0;
  int i8QkvVar = 0;
  int i8OutVar = 0;
  int i8DnVar  = 0;
  int i8DualVar = 0;
  int i8OutGrpVar = 0;
  int i8DualGrpVar = 0;
  int i8DnGrpVar = 0;
  int i8DnGrp128Var = 0;
  int i8DualBlkVar = 0;
  int i8OutRmsVar = 0;
  int i8DnRmsVar = 0;
  bool sm120UseInt8Out = false;
  bool sm120UseInt8Ffn = false;
  bool useAttnOutGrp32 = false;
  int ffnInt8Mode = 0; // 0=TokFfn, 1=Grp64, 2=Grp128
  bool useFusedOutRms = false;
  bool useFusedDnRms = false;
  bool headFp16 = false;

  float inv_gA_norm = 256.0f;
  float inv_gA_prod = 160.0f;

  int p1 = 48, g1 = 48, v1 = 96, v2 = 128, PGV = 192;
  int numVal = 3, numScoreVal = 6;
  int tipAct = 3, g1Act = 3, p1Act = 3, v1Act = 3, v2Act = 3;

  cublasLtHandle_t lt = nullptr;
  cudaStream_t stream = nullptr;
  cudaStream_t h2dStream = nullptr;
  cudaStream_t d2hStream = nullptr;
  bool useCudaGraphs = false;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graphExec = nullptr;
  std::vector<cudaGraph_t> chunkGraphs;
  std::vector<cudaGraphExec_t> chunkGraphExecs;
  std::vector<cudaEvent_t> h2dChunkEvents;
  std::vector<cudaEvent_t> chunkComputeDoneEvents;
  std::vector<cudaEvent_t> chunkD2hDoneEvents;

  void* ws = nullptr;
  size_t wsSize = 64 * 1024 * 1024;

  // Persistent I/O device buffers [totalB, ...] (contiguous d_out_blob enables 1-shot D2H!)
  float* d_in_spatial = nullptr;
  float* d_in_global = nullptr;
  float* d_out_blob = nullptr;
  size_t outBlobBytes = 0;
  float* d_out_policy = nullptr;
  float* d_out_value = nullptr;
  float* d_out_scoreValue = nullptr;
  float* d_out_ownership = nullptr;

  // Mask buffers (when hasMask == true)
  uint8_t*  d_mask_u8 = nullptr;   // [Mp]
  uint32_t* d_mask_bits = nullptr; // [microB, ceil(S / 32)]
  float*    d_mask_sum = nullptr;  // [microB]

  // L2-resident chunk activation buffers
  half*    d_h_chunk    = nullptr; // [Mp_alloc, C]
  half*    d_scratch    = nullptr; // [Mp_alloc, 2048] FP16
  uint8_t* d_qbuf       = nullptr; // [Mp_alloc, max(C*2, FFN)]
  uint8_t* d_sbuf       = nullptr; // [Mp/128, 16, 512]
  float*   d_row_scale  = nullptr; // [Mp_alloc] for INT8 dynamic per-token scale
  float*   d_grp_scale  = nullptr; // [max(H_DIM, FFN_DIM/64) * Mp_alloc] column-major Grp32/Grp64 scales

  // Stem & Head device weights
  half*  d_w_stem = nullptr;
  float* d_tip_scale = nullptr;
  float* d_tip_bias = nullptr;
  half*  d_w_pgv = nullptr;
  float* d_g1_scale = nullptr;
  float* d_g1_bias = nullptr;
  float* d_w_gpool_bias = nullptr;
  float* d_p1_scale = nullptr;
  float* d_p1_bias = nullptr;
  float* d_w_p2 = nullptr;
  float* d_w_gpool_pass = nullptr;
  float* d_v1_scale = nullptr;
  float* d_v1_bias = nullptr;
  float* d_w_own = nullptr;
  float* d_w_v2 = nullptr;
  float* d_b_v2 = nullptr;
  float* d_w_v3 = nullptr;
  float* d_b_v3 = nullptr;
  float* d_w_sv3 = nullptr;
  float* d_b_sv3 = nullptr;

  std::vector<DeviceLayerWeights> layers;
  std::vector<void*> ownedDevicePtrs;

  template<int H, bool QKN, bool MSK, int OUT_MODE>
  void prepareAttn15SmemAttr() const {
    auto setCarve = [](auto fn) {
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    setCarve(megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 1,  5, 3,  64>);
    setCarve(megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 1,  8, 3,  64>);
    setCarve(megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 1, 15, 2,  64>);
    setCarve(megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 2,  8, 3,  64>);
    setCarve(megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 2,  4, 3,  64>);
    setCarve(megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 1,  5, 3, 128>);
    setCarve(megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 1,  8, 2, 128>);
    setCarve(megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 2,  8, 3, 128>);
    setCarve(megaFusedAttnV3Fp16_2QKernel<15, H, QKN, MSK, OUT_MODE, 1, 8, 2, 64>);
    setCarve(megaFusedAttnV3Fp16_2QKernel<15, H, QKN, MSK, OUT_MODE, 2, 4, 3, 64>);
    setCarve(megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 1,  8, 3, 128>);
    setCarve(megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 1, 12, 3,  64>);
    setCarve(megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 1, 10, 3,  64>);
    setCarve(megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 1, 15, 2, 128>);
  }

  template<int H, bool QKN, bool MSK, int OUT_MODE>
  void prepareAttn19SmemAttr() const {
    constexpr size_t smem19 = (size_t)2 * 384 * 32 * sizeof(half) + (MSK ? (size_t)12 * sizeof(uint32_t) : 0);
    auto setAttr = [&](auto fn) {
      if constexpr (MSK) {
        FC_CHECK_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem19));
      }
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    setAttr(megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 1,  8, 2,  64>);
    setAttr(megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 1, 12, 2,  64>);
    setAttr(megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 2,  6, 2,  64>);
    setAttr(megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 2,  4, 2,  64>);
    setAttr(megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 1,  8, 2, 128>);
    setAttr(megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 1, 12, 2, 128>);
    setAttr(megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 2,  6, 2, 128>);
    setAttr(megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 2,  8, 2, 128>);
    setAttr(megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 3,  8, 2,  64>);
    setAttr(megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 3,  8, 2, 128>);
    setAttr(megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 2, 12, 2,  64, 0>);
    setAttr(megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 2, 12, 2,  96, 1>);
    setAttr(megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 1, 12, 2,  96, 0>);
    setAttr(megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 1, 23, 1,  64, 0>);
    setAttr(megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 1, 23, 1,  96, 0>);
  }

  template<int BOARD_LEN, int H, bool QKN, bool MSK, int OUT_MODE>
  void dispatchAttnFp16(int variant, const DeviceLayerWeights& L, cudaStream_t s) const {
    half* oFp16 = (OUT_MODE == 1) ? reinterpret_cast<half*>(d_qbuf) : nullptr;
    float* oGrpS = (OUT_MODE == 2) ? d_grp_scale : nullptr;
    if constexpr (BOARD_LEN == 15) {
      // Static SMEM (32 KB / 32.03 KB) -> 0 dynamic SMEM bytes!
      if      (variant == 0) megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 1,  5, 3,  64><<<dim3(1, H, microB), 160, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 1) megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 1,  8, 3,  64><<<dim3(1, H, microB), 256, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 2) megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 1, 15, 2,  64><<<dim3(1, H, microB), 480, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 3) megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 2,  8, 3,  64><<<dim3(2, H, microB), 256, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 4) megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 2,  4, 3,  64><<<dim3(2, H, microB), 128, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 5) megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 1,  5, 3, 128><<<dim3(1, H, microB), 160, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 6) megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 1,  8, 2, 128><<<dim3(1, H, microB), 256, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 7) megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 2,  8, 3, 128><<<dim3(2, H, microB), 256, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 8)  megaFusedAttnV3Fp16_2QKernel<15, H, QKN, MSK, OUT_MODE, 1, 8, 2, 64><<<dim3(1, H, microB), 256, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 9)  megaFusedAttnV3Fp16_2QKernel<15, H, QKN, MSK, OUT_MODE, 2, 4, 3, 64><<<dim3(2, H, microB), 128, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 10) megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 1,  8, 3, 128><<<dim3(1, H, microB), 256, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 11) megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 1, 12, 3,  64><<<dim3(1, H, microB), 384, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 12) megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 1, 10, 3,  64><<<dim3(1, H, microB), 320, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else                    megaFusedAttnV3Fp16Kernel<15, H, QKN, MSK, OUT_MODE, 1, 15, 2, 128><<<dim3(1, H, microB), 480, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
    } else {
      constexpr size_t smem19 = MSK ? ((size_t)2 * 384 * 32 * sizeof(half) + (size_t)12 * sizeof(uint32_t)) : 0; // Static 48 KB when !MSK!
      if      (variant == 0)  megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 1,  8, 2,  64><<<dim3(1, H, microB), 256, smem19, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 1)  megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 1, 12, 2,  64><<<dim3(1, H, microB), 384, smem19, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 2)  megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 2,  6, 2,  64><<<dim3(2, H, microB), 192, smem19, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 3)  megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 2,  4, 2,  64><<<dim3(2, H, microB), 128, smem19, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 4)  megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 1,  8, 2, 128><<<dim3(1, H, microB), 256, smem19, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 5)  megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 1, 12, 2, 128><<<dim3(1, H, microB), 384, smem19, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 6)  megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 2,  6, 2, 128><<<dim3(2, H, microB), 192, smem19, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 7)  megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 2,  8, 2, 128><<<dim3(2, H, microB), 256, smem19, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 8)  megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 3,  8, 2,  64><<<dim3(3, H, microB), 256, smem19, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 9)  megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 3,  8, 2, 128><<<dim3(3, H, microB), 256, smem19, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 10) megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 2, 12, 2,  64, 0><<<dim3(2, H, microB), 384, smem19, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 11) megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 2, 12, 2,  96, 1><<<dim3(2, H, microB), 384, smem19, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 12) megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 1, 12, 2,  96, 0><<<dim3(1, H, microB), 384, smem19, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else if (variant == 13) megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 1, 23, 1,  64, 0><<<dim3(1, H, microB), 736, smem19, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
      else                    megaFusedAttnV3Fp16Kernel<19, H, QKN, MSK, OUT_MODE, 1, 23, 1,  96, 0><<<dim3(1, H, microB), 736, smem19, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, oGrpS, Mp_alloc, L.q_eps, L.k_eps);
    }
  }

  template<int H, bool QKN, bool MSK>
  void dispatchAttnFp8(int variant, const DeviceLayerWeights& L, cudaStream_t s) const {
    if      (variant == 0) megaFusedAttnV3Fp8Kernel<H, QKN, MSK, 1, 5, 4><<<dim3(1, H, microB), 160, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, L.q_eps, L.k_eps);
    else if (variant == 1) megaFusedAttnV3Fp8Kernel<H, QKN, MSK, 1, 8, 4><<<dim3(1, H, microB), 256, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, L.q_eps, L.k_eps);
    else if (variant == 2) megaFusedAttnV3Fp8Kernel<H, QKN, MSK, 2, 8, 4><<<dim3(2, H, microB), 256, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, L.q_eps, L.k_eps);
    else                   megaFusedAttnV3Fp8Kernel<H, QKN, MSK, 2, 4, 4><<<dim3(2, H, microB), 128, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, L.q_eps, L.k_eps);
  }

  void prepareAttnAttrs(int outMode) const {
    auto prep = [&](auto hTag, auto qknTag, auto mskTag) {
      constexpr int H = decltype(hTag)::value;
      constexpr bool QKN = decltype(qknTag)::value;
      constexpr bool MSK = decltype(mskTag)::value;
      if (boardLen == 15) {
        if      (outMode == 0) prepareAttn15SmemAttr<H, QKN, MSK, 0>();
        else if (outMode == 1) prepareAttn15SmemAttr<H, QKN, MSK, 1>();
        else                   prepareAttn15SmemAttr<H, QKN, MSK, 2>();
      } else {
        if      (outMode == 0) prepareAttn19SmemAttr<H, QKN, MSK, 0>();
        else if (outMode == 1) prepareAttn19SmemAttr<H, QKN, MSK, 1>();
        else                   prepareAttn19SmemAttr<H, QKN, MSK, 2>();
      }
    };
    auto prep_h = [&](auto hTag) {
      if (useQKNorm) {
        if (hasMask) prep(hTag, std::true_type{},  std::true_type{});
        else         prep(hTag, std::true_type{},  std::false_type{});
      } else {
        if (hasMask) prep(hTag, std::false_type{}, std::true_type{});
        else         prep(hTag, std::false_type{}, std::false_type{});
      }
    };
    if (H_DIM == 8) prep_h(std::integral_constant<int, 8>{});
    else            prep_h(std::integral_constant<int, 12>{});
  }

  // ---- Autotuned INT8 GEMM / Dual-FFN Launchers (v3.1: Static N_DIM + S3-1bar + 4-SHFL Zero-SMEM!) ----
  template<int K_DIM, int N_DIM, bool ADD_RES>
  void launchInt8Gemm(
    int variant, const int8_t* A, const float* sA, const int8_t* W, const float* sW,
    half* D, cudaStream_t s
  ) const {
    auto gridOf = [&](int bm, int bn) { return dim3(((M + bm - 1) / bm), N_DIM / bn); };
    if constexpr ((N_DIM % 128) == 0) {
      if      (variant == 0)  fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, false, 2, 2, false, false><<<gridOf(128, 128), 256, 0, s>>>(A, sA, W, sW, D, M);
      else if (variant == 1)  fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, true,  2, 2, true,  false><<<gridOf(128, 128), 256, 0, s>>>(A, sA, W, sW, D, M);
      else if (variant == 2)  fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, true,  2, 3, true,  false><<<gridOf(128, 128), 256, 0, s>>>(A, sA, W, sW, D, M);
      else if (variant == 3)  fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 2, 4, true,  2, 2, false, false><<<gridOf(128, 128), 256, 0, s>>>(A, sA, W, sW, D, M);
      else if (variant == 7)  fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES,  64, 128, 2, 2, true,  3, 2, false, false><<<gridOf( 64, 128), 128, 0, s>>>(A, sA, W, sW, D, M);
      else if (variant == 9)  fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES,  96, 128, 3, 2, true,  2, 3, true,  true ><<<gridOf( 96, 128), 192, 0, s>>>(A, sA, W, sW, D, M);
      else if (variant == 10) fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, true,  2, 2, true,  true ><<<gridOf(128, 128), 256, 0, s>>>(A, sA, W, sW, D, M);
      else if (variant == 11) fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, true,  2, 3, true,  true ><<<gridOf(128, 128), 256, 0, s>>>(A, sA, W, sW, D, M);
    }
    if constexpr ((N_DIM % 96) == 0) {
      if      (variant == 4) fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128,  96, 4, 2, true,  2, 2, false, false><<<gridOf(128,  96), 256, 0, s>>>(A, sA, W, sW, D, M);
      else if (variant == 5) fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES,  64,  96, 2, 3, true,  3, 2, false, false><<<gridOf( 64,  96), 192, 0, s>>>(A, sA, W, sW, D, M);
    }
    if      (variant == 6) fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128,  64, 2, 2, true,  3, 2, false, false><<<gridOf(128,  64), 128, 0, s>>>(A, sA, W, sW, D, M);
    else if (variant == 8) fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES,  64,  64, 2, 2, true,  4, 2, false, false><<<gridOf( 64,  64), 128, 0, s>>>(A, sA, W, sW, D, M);
  }

  template<int K_DIM, int N_DIM, bool ADD_RES>
  void prepareInt8GemmAttrs() const {
    if constexpr ((N_DIM % 128) == 0) {
      (void)cudaFuncSetAttribute(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, false, 2, 2, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, true,  2, 2, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, true,  2, 3, true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 2, 4, true,  2, 2, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES,  64, 128, 2, 2, true,  3, 2, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES,  96, 128, 3, 2, true,  2, 3, true,  true >, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, true,  2, 2, true,  true >, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128, 128, 4, 2, true,  2, 3, true,  true >, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
    if constexpr ((N_DIM % 96) == 0) {
      (void)cudaFuncSetAttribute(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128,  96, 4, 2, true,  2, 2, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES,  64,  96, 2, 3, true,  3, 2, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
    (void)cudaFuncSetAttribute(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES, 128,  64, 2, 2, true,  3, 2, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(fusedInt8GemmTileKernel<K_DIM, N_DIM, ADD_RES,  64,  64, 2, 2, true,  4, 2, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  }

  template<int C, int FFN, bool HAS_CLIP>
  void launchDualFfnInt8Fp16Clip(
    int variant, const int8_t* A, const float* sA, const int8_t* W_ug, const float* sW_ug,
    half* P_fp16, float clip, cudaStream_t s
  ) const {
    constexpr bool U64 = (C == 256);
    auto gridOf = [&](int bm) { return dim3(((M + bm - 1) / bm), FFN / 64); };
    if      (variant == 0) fusedDualFfnInt8Fp16TileKernel<C, FFN, 128, 4, 2, 2, 3, HAS_CLIP, true><<<gridOf(128), 256, 0, s>>>(A, sA, W_ug, sW_ug, P_fp16, M, clip);
    else if (variant == 1) fusedDualFfnInt8Fp16TileKernel<C, FFN,  96, 3, 2, 2, 3, HAS_CLIP, true><<<gridOf( 96), 192, 0, s>>>(A, sA, W_ug, sW_ug, P_fp16, M, clip);
    else if (variant == 2) fusedDualFfnInt8Fp16TileKernel<C, FFN,  64, 2, 2, 4, 2, HAS_CLIP, U64 ><<<gridOf( 64), 128, 0, s>>>(A, sA, W_ug, sW_ug, P_fp16, M, clip);
    else                   fusedDualFfnInt8Fp16TileKernel<C, FFN,  64, 4, 2, 4, 2, HAS_CLIP, true><<<gridOf( 64), 256, 0, s>>>(A, sA, W_ug, sW_ug, P_fp16, M, clip);
  }

  template<int C, int FFN>
  void launchDualFfnInt8Fp16(
    int variant, const int8_t* A, const float* sA, const int8_t* W_ug, const float* sW_ug,
    half* P_fp16, float clip, cudaStream_t s
  ) const {
    if (clip > 0.0f) launchDualFfnInt8Fp16Clip<C, FFN, true >(variant, A, sA, W_ug, sW_ug, P_fp16, clip, s);
    else             launchDualFfnInt8Fp16Clip<C, FFN, false>(variant, A, sA, W_ug, sW_ug, P_fp16, clip, s);
  }

  template<int C, int FFN>
  void prepareDualFfnFp16Attrs(bool hasClip) const {
    constexpr bool U64 = (C == 256);
    if (hasClip) {
      (void)cudaFuncSetAttribute(fusedDualFfnInt8Fp16TileKernel<C, FFN, 128, 4, 2, 2, 3, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(fusedDualFfnInt8Fp16TileKernel<C, FFN,  96, 3, 2, 2, 3, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(fusedDualFfnInt8Fp16TileKernel<C, FFN,  64, 2, 2, 4, 2, true, U64 >, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(fusedDualFfnInt8Fp16TileKernel<C, FFN,  64, 4, 2, 4, 2, true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    } else {
      (void)cudaFuncSetAttribute(fusedDualFfnInt8Fp16TileKernel<C, FFN, 128, 4, 2, 2, 3, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(fusedDualFfnInt8Fp16TileKernel<C, FFN,  96, 3, 2, 2, 3, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(fusedDualFfnInt8Fp16TileKernel<C, FFN,  64, 2, 2, 4, 2, false, U64 >, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(fusedDualFfnInt8Fp16TileKernel<C, FFN,  64, 4, 2, 4, 2, false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
  }

  // v6.0: Fast, zero-thermal-drift multi-layer autotune (12 distinct layers x 4 launches = 48 kernels:
  // streams ~36 MB weights realistically while cutting autotune burn/startup 4.5x!)
  template<typename Fn>
  float timeKernelGraphLayers(Fn&& fn, cudaEvent_t e0, cudaEvent_t e1) {
    const int nTuneL = std::min(nLayers, 12);
    for (int l = 0; l < std::min(nTuneL, 4); l++) fn(layers[(size_t)l]);
    FC_CHECK_CUDA(cudaStreamSynchronize(stream));
    cudaGraph_t g = nullptr;
    cudaGraphExec_t inst = nullptr;
    if (!useCudaGraphs)
      return timeDirect(stream, e0, e1, 4, [&]() {
        for (int l = 0; l < nTuneL; l++) fn(layers[(size_t)l]);
      });
    FC_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int l = 0; l < nTuneL; l++) fn(layers[(size_t)l]);
    FC_CHECK_CUDA(cudaStreamEndCapture(stream, &g));
    FC_CHECK_CUDA(cudaGraphInstantiate(&inst, g, nullptr, nullptr, 0));
    FC_CHECK_CUDA(cudaGraphLaunch(inst, stream));
    FC_CHECK_CUDA(cudaStreamSynchronize(stream));
    FC_CHECK_CUDA(cudaEventRecord(e0, stream));
    for (int r = 0; r < 4; r++) FC_CHECK_CUDA(cudaGraphLaunch(inst, stream));
    FC_CHECK_CUDA(cudaEventRecord(e1, stream));
    FC_CHECK_CUDA(cudaEventSynchronize(e1));
    float ms = 0.0f;
    FC_CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    FC_CHECK_CUDA(cudaGraphExecDestroy(inst));
    FC_CHECK_CUDA(cudaGraphDestroy(g));
    return ms;
  }

  template<int K_DIM, int N_DIM, bool ADD_RES, typename LaunchFn>
  int autotuneInt8GemmOne(LaunchFn&& launchForLayer, cudaEvent_t e0, cudaEvent_t e1) {
    prepareInt8GemmAttrs<K_DIM, N_DIM, ADD_RES>();
    auto key = std::make_tuple(gpuIdx, M, N_DIM, K_DIM, (int)ADD_RES, (int)multiStream);
    auto it = plans->i8GemmVariantCache.find(key);
    if (it != plans->i8GemmVariantCache.end()) return it->second;
    constexpr bool div96  = (N_DIM % 96)  == 0;
    constexpr bool div128 = (N_DIM % 128) == 0;
    float bestMs = 1e9f, secondMs = 1e9f;
    int bestV = 0, secondV = -1;
    for (int v = 0; v < 12; v++) {
      if ((v == 0 || v == 1 || v == 2 || v == 3 || v == 7 || v == 9 || v == 10 || v == 11) && !div128) continue;
      if ((v == 4 || v == 5) && !div96) continue;
      if (multiStream && M >= 5000 && (v == 4 || v == 5 || v == 6 || v == 8)) continue;
      float ms = timeKernelGraphLayers([&](const DeviceLayerWeights& Li) {
        launchForLayer(v, Li);
      }, e0, e1);
      if (ms < bestMs) { secondMs = bestMs; secondV = bestV; bestMs = ms; bestV = v; }
      else if (ms < secondMs) { secondMs = ms; secondV = v; }
    }
    if (secondV >= 0 && secondV != bestV) {
      auto runA = [&](const DeviceLayerWeights& Li) { launchForLayer(bestV,   Li); };
      auto runB = [&](const DeviceLayerWeights& Li) { launchForLayer(secondV, Li); };
      float tA1 = timeKernelGraphLayers(runA, e0, e1);
      float tB1 = timeKernelGraphLayers(runB, e0, e1);
      float tB2 = timeKernelGraphLayers(runB, e0, e1);
      float tA2 = timeKernelGraphLayers(runA, e0, e1);
      if ((tB1 + tB2) < (tA1 + tA2)) bestV = secondV;
    }
    plans->i8GemmVariantCache[key] = bestV;
    return bestV;
  }

  template<int C>
  void prepareOutGrp32Attrs() const {
    (void)cudaFuncSetAttribute(gemmOutGrp32Kernel<C, C, 128, 128, 4, 2, 2, 2, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(gemmOutGrp32Kernel<C, C, 128,  64, 4, 2, 3, 2, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(gemmOutGrp32Kernel<C, C,  64, 128, 2, 4, 3, 2, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(gemmOutGrp32Kernel<C, C,  64,  64, 2, 2, 3, 2, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(gemmOutGrp32W16Kernel<C>,                          cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if constexpr (C == 384) {
      (void)cudaFuncSetAttribute(gemmOutGrp32Kernel<384, 384,  64,  96, 2, 3, 3, 2, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(gemmOutGrp32Kernel<384, 384,  96,  64, 3, 2, 3, 2, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(gemmOutGrp32Kernel<384, 384, 128, 128, 4, 2, 3, 2, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    } else {
      (void)cudaFuncSetAttribute(gemmOutGrp32Kernel<256, 256,  64,  64, 2, 2, 2, 4, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(gemmOutGrp32Kernel<256, 256,  96,  64, 3, 2, 2, 3, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(gemmOutGrp32Kernel<256, 256, 128, 128, 4, 2, 3, 2, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
  }

  template<int C>
  void launchOutGrp32(
    int variant, const int8_t* A, const float* sA_col, const int8_t* W, const float* sW,
    half* D, cudaStream_t s
  ) const {
    auto gridOf = [&](int bm, int bn) { return dim3(((M + bm - 1) / bm), C / bn); };
    if      (variant == 0) gemmOutGrp32Kernel<C, C, 128, 128, 4, 2, 2, 2, 1><<<gridOf(128, 128), 256, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
    else if (variant == 1) gemmOutGrp32Kernel<C, C, 128,  64, 4, 2, 3, 2, 4><<<gridOf(128,  64), 256, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
    else if (variant == 2) gemmOutGrp32Kernel<C, C,  64, 128, 2, 4, 3, 2, 4><<<gridOf( 64, 128), 256, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
    else if (variant == 3) gemmOutGrp32Kernel<C, C,  64,  64, 2, 2, 3, 2, 4><<<gridOf( 64,  64), 128, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
    else if (variant == 4) gemmOutGrp32W16Kernel<C>                         <<<gridOf(128, 128), 512, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
    else if constexpr (C == 384) {
      if      (variant == 5) gemmOutGrp32Kernel<384, 384,  64,  96, 2, 3, 3, 2, 4><<<gridOf( 64,  96), 192, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
      else if (variant == 6) gemmOutGrp32Kernel<384, 384,  96,  64, 3, 2, 3, 2, 4><<<gridOf( 96,  64), 192, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
      else                   gemmOutGrp32Kernel<384, 384, 128, 128, 4, 2, 3, 2, 4><<<gridOf(128, 128), 256, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
    } else {
      if      (variant == 5) gemmOutGrp32Kernel<256, 256,  64,  64, 2, 2, 2, 4, 4><<<gridOf( 64,  64), 128, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
      else if (variant == 6) gemmOutGrp32Kernel<256, 256,  96,  64, 3, 2, 2, 3, 4><<<gridOf( 96,  64), 192, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
      else                   gemmOutGrp32Kernel<256, 256, 128, 128, 4, 2, 3, 2, 4><<<gridOf(128, 128), 256, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
    }
  }

  template<int K_DIM, int C_DIM, bool IS_GRP32>
  void prepareGrpResRmsAttrs() const {
    auto setSm = [](auto fn, size_t sm) {
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    if constexpr (C_DIM == 256) {
      setSm(gemmGrpResRmsKernel<K_DIM, 256, IS_GRP32, 64, 2, 8, 3, 1>, 3 * (64 + 256) * 64);
      setSm(gemmGrpResRmsKernel<K_DIM, 256, IS_GRP32, 32, 1, 8, 2, 2>, 2 * (32 + 256) * 64);
      setSm(gemmGrpResRmsKernel<K_DIM, 256, IS_GRP32, 32, 1, 8, 3, 1>, 3 * (32 + 256) * 64);
    } else {
      setSm(gemmGrpResRmsKernel<K_DIM, 384, IS_GRP32, 64, 2, 6, 3, 1>, 3 * (64 + 384) * 64);
      setSm(gemmGrpResRmsKernel<K_DIM, 384, IS_GRP32, 64, 2, 6, 2, 1>, 2 * (64 + 384) * 64);
      setSm(gemmGrpResRmsKernel<K_DIM, 384, IS_GRP32, 32, 1, 12, 2, 1>, 2 * (32 + 384) * 64);
    }
  }

  template<int K_DIM, int C_DIM, bool IS_GRP32>
  void launchGrpResRms(
    int variant, const int8_t* A, const float* sA_col, const int8_t* W, const float* sW,
    half* D, const half* nextGamma, int8_t* Y_q, float* rowScale, float eps, cudaStream_t s
  ) const {
    if constexpr (C_DIM == 256) {
      if      (variant == 0) gemmGrpResRmsKernel<K_DIM, 256, IS_GRP32, 64, 2, 8, 3, 1><<<(M + 63) / 64, 512, 3 * (64 + 256) * 64, s>>>(A, sA_col, W, sW, D, nextGamma, Y_q, rowScale, M, Mp_alloc, eps);
      else if (variant == 1) gemmGrpResRmsKernel<K_DIM, 256, IS_GRP32, 32, 1, 8, 2, 2><<<(M + 31) / 32, 256, 2 * (32 + 256) * 64, s>>>(A, sA_col, W, sW, D, nextGamma, Y_q, rowScale, M, Mp_alloc, eps);
      else                   gemmGrpResRmsKernel<K_DIM, 256, IS_GRP32, 32, 1, 8, 3, 1><<<(M + 31) / 32, 256, 3 * (32 + 256) * 64, s>>>(A, sA_col, W, sW, D, nextGamma, Y_q, rowScale, M, Mp_alloc, eps);
    } else {
      if      (variant == 0) gemmGrpResRmsKernel<K_DIM, 384, IS_GRP32, 64, 2, 6, 3, 1><<<(M + 63) / 64, 384, 3 * (64 + 384) * 64, s>>>(A, sA_col, W, sW, D, nextGamma, Y_q, rowScale, M, Mp_alloc, eps);
      else if (variant == 1) gemmGrpResRmsKernel<K_DIM, 384, IS_GRP32, 64, 2, 6, 2, 1><<<(M + 63) / 64, 384, 2 * (64 + 384) * 64, s>>>(A, sA_col, W, sW, D, nextGamma, Y_q, rowScale, M, Mp_alloc, eps);
      else                   gemmGrpResRmsKernel<K_DIM, 384, IS_GRP32, 32, 1, 12, 2, 1><<<(M + 31) / 32, 384, 2 * (32 + 384) * 64, s>>>(A, sA_col, W, sW, D, nextGamma, Y_q, rowScale, M, Mp_alloc, eps);
    }
  }

  template<int C, int FFN, bool HAS_CLIP>
  void launchDualFfnGrp64Clip(
    int variant, const int8_t* A, const float* sA, const int8_t* W_ug, const float* sW_ug,
    int8_t* P_i8, float* sP_col, float clip, cudaStream_t s
  ) const {
    auto gridOf = [&](int bm) { return dim3(((M + bm - 1) / bm), FFN / 64); };
    if      (variant == 0) dualFfnWmGrp64Int8Kernel<C, FFN, 128, 4, 2, 3, HAS_CLIP><<<gridOf(128), 256, 0, s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, Mp_alloc, clip);
    else if (variant == 1) dualFfnWmGrp64Int8Kernel<C, FFN,  96, 3, 2, 3, HAS_CLIP><<<gridOf( 96), 192, 0, s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, Mp_alloc, clip);
    else if (variant == 2) dualFfnWmGrp64Int8Kernel<C, FFN,  64, 2, 4, 2, HAS_CLIP><<<gridOf( 64), 128, 0, s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, Mp_alloc, clip);
    else if (variant == 3) dualFfnGrp64Int8Kernel  <C, FFN, 128, 8, 2, 3, HAS_CLIP><<<gridOf(128), 256, 0, s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, Mp_alloc, clip);
    else if (variant == 4) dualFfnGrp64Int8Kernel  <C, FFN,  64, 4, 2, 3, HAS_CLIP><<<gridOf( 64), 128, 0, s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, Mp_alloc, clip);
    else                   dualFfnGrp64Int8Kernel  <C, FFN,  64, 4, 4, 2, HAS_CLIP><<<gridOf( 64), 128, 0, s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, Mp_alloc, clip);
  }

  template<int C, int FFN>
  void launchDualFfnGrp64(
    int variant, const int8_t* A, const float* sA, const int8_t* W_ug, const float* sW_ug,
    int8_t* P_i8, float* sP_col, float clip, cudaStream_t s
  ) const {
    if (clip > 0.0f) launchDualFfnGrp64Clip<C, FFN, true >(variant, A, sA, W_ug, sW_ug, P_i8, sP_col, clip, s);
    else             launchDualFfnGrp64Clip<C, FFN, false>(variant, A, sA, W_ug, sW_ug, P_i8, sP_col, clip, s);
  }

  template<int C, int FFN>
  void prepareDualFfnGrp64Attrs(bool hasClip) const {
    if (hasClip) {
      (void)cudaFuncSetAttribute(dualFfnWmGrp64Int8Kernel<C, FFN, 128, 4, 2, 3, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(dualFfnWmGrp64Int8Kernel<C, FFN,  96, 3, 2, 3, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(dualFfnWmGrp64Int8Kernel<C, FFN,  64, 2, 4, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(dualFfnGrp64Int8Kernel  <C, FFN, 128, 8, 2, 3, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(dualFfnGrp64Int8Kernel  <C, FFN,  64, 4, 2, 3, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(dualFfnGrp64Int8Kernel  <C, FFN,  64, 4, 4, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    } else {
      (void)cudaFuncSetAttribute(dualFfnWmGrp64Int8Kernel<C, FFN, 128, 4, 2, 3, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(dualFfnWmGrp64Int8Kernel<C, FFN,  96, 3, 2, 3, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(dualFfnWmGrp64Int8Kernel<C, FFN,  64, 2, 4, 2, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(dualFfnGrp64Int8Kernel  <C, FFN, 128, 8, 2, 3, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(dualFfnGrp64Int8Kernel  <C, FFN,  64, 4, 2, 3, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(dualFfnGrp64Int8Kernel  <C, FFN,  64, 4, 4, 2, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
  }

  template<int FFN, int C>
  void prepareDnGrp64Attrs() const {
    (void)cudaFuncSetAttribute(gemmDnGrp64Kernel<FFN, C, 128, 128, 4, 2, 2, 2, 1>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(gemmDnGrp64Kernel<FFN, C, 128, 128, 4, 2, 3, 2, 1>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(gemmDnGrp64Kernel<FFN, C,  64, 128, 2, 4, 3, 2, 16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(gemmDnGrp64Kernel<FFN, C, 128,  64, 4, 2, 3, 2, 16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(gemmDnGrp64W16Kernel<FFN, C>,                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if constexpr (C == 384) {
      (void)cudaFuncSetAttribute(gemmDnGrp64Kernel<FFN, 384,  64, 96, 2, 3, 3, 2, 16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(gemmDnGrp64Kernel<FFN, 384,  96, 64, 3, 2, 3, 2, 16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    } else {
      (void)cudaFuncSetAttribute(gemmDnGrp64Kernel<FFN, 256,  64, 64, 2, 2, 2, 4, 16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(gemmDnGrp64Kernel<FFN, 256,  96, 64, 3, 2, 2, 3, 16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(gemmDnGrp64Kernel<FFN, 256,  96, 64, 3, 2, 3, 2, 16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
  }

  template<int FFN, int C>
  void launchDnGrp64(
    int variant, const int8_t* A, const float* sA_col, const int8_t* W, const float* sW,
    half* D, cudaStream_t s
  ) const {
    auto gridOf = [&](int bm, int bn) { return dim3(((M + bm - 1) / bm), C / bn); };
    if      (variant == 0) gemmDnGrp64Kernel<FFN, C, 128, 128, 4, 2, 2, 2, 1> <<<gridOf(128, 128), 256, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
    else if (variant == 1) gemmDnGrp64Kernel<FFN, C, 128, 128, 4, 2, 3, 2, 1> <<<gridOf(128, 128), 256, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
    else if (variant == 2) gemmDnGrp64Kernel<FFN, C,  64, 128, 2, 4, 3, 2, 16><<<gridOf( 64, 128), 256, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
    else if (variant == 3) gemmDnGrp64Kernel<FFN, C, 128,  64, 4, 2, 3, 2, 16><<<gridOf(128,  64), 256, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
    else if (variant == 4) gemmDnGrp64W16Kernel<FFN, C>                      <<<gridOf(128, 128), 512, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
    else if constexpr (C == 384) {
      if (variant == 5)    gemmDnGrp64Kernel<FFN, 384,  64, 96, 2, 3, 3, 2, 16><<<gridOf( 64, 96), 192, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
      else                 gemmDnGrp64Kernel<FFN, 384,  96, 64, 3, 2, 3, 2, 16><<<gridOf( 96, 64), 192, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
    } else {
      if      (variant == 5) gemmDnGrp64Kernel<FFN, 256,  64, 64, 2, 2, 2, 4, 16><<<gridOf( 64, 64), 128, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
      else if (variant == 6) gemmDnGrp64Kernel<FFN, 256,  96, 64, 3, 2, 2, 3, 16><<<gridOf( 96, 64), 192, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
      else                   gemmDnGrp64Kernel<FFN, 256,  96, 64, 3, 2, 3, 2, 16><<<gridOf( 96, 64), 192, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
    }
  }

  template<int C, int FFN>
  void prepareDualFfnGrp128Attrs(bool hasClip) const {
    if (hasClip) (void)cudaFuncSetAttribute(dualFfnGrp128Int8Kernel<C, FFN, true >, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    else         (void)cudaFuncSetAttribute(dualFfnGrp128Int8Kernel<C, FFN, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  }

  template<int C, int FFN>
  void launchDualFfnGrp128(
    const int8_t* A, const float* sA, const int8_t* W_ug, const float* sW_ug,
    int8_t* P_i8, float* sP_col, float clip, cudaStream_t s
  ) const {
    dim3 g((M + 63) / 64, FFN / 128);
    if (clip > 0.0f) dualFfnGrp128Int8Kernel<C, FFN, true ><<<g, 256, 0, s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, Mp_alloc, clip);
    else             dualFfnGrp128Int8Kernel<C, FFN, false><<<g, 256, 0, s>>>(A, sA, W_ug, sW_ug, P_i8, sP_col, M, Mp_alloc, clip);
  }

  template<int FFN, int C>
  void prepareDnGrp128Attrs() const {
    (void)cudaFuncSetAttribute(gemmDnGrp128Kernel<FFN, C,  64, 128, 2, 4, 3, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(gemmDnGrp128Kernel<FFN, C, 128,  64, 4, 2, 3, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(gemmDnGrp128Kernel<FFN, C,  96,  64, 3, 2, 3, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if constexpr (C == 384)
      (void)cudaFuncSetAttribute(gemmDnGrp128Kernel<FFN, 384, 64, 96, 2, 3, 3, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  }

  template<int FFN, int C>
  void launchDnGrp128(
    int variant, const int8_t* A, const float* sA_col, const int8_t* W, const float* sW,
    half* D, cudaStream_t s
  ) const {
    auto gridOf = [&](int bm, int bn) { return dim3(((M + bm - 1) / bm), C / bn); };
    if      (variant == 0) gemmDnGrp128Kernel<FFN, C,  64, 128, 2, 4, 3, 2><<<gridOf( 64, 128), 256, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
    else if (variant == 1) gemmDnGrp128Kernel<FFN, C, 128,  64, 4, 2, 3, 2><<<gridOf(128,  64), 256, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
    else if (variant == 2) gemmDnGrp128Kernel<FFN, C,  96,  64, 3, 2, 3, 2><<<gridOf( 96,  64), 192, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
    else if constexpr (C == 384)
                           gemmDnGrp128Kernel<FFN, 384, 64,  96, 2, 3, 3, 2><<<gridOf( 64,  96), 192, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
    else                   gemmDnGrp128Kernel<FFN, 256, 64, 128, 2, 4, 3, 2><<<gridOf( 64, 128), 256, 0, s>>>(A, sA_col, W, sW, D, M, Mp_alloc);
  }

  template<int C, int FFN, bool HAS_CLIP, bool OUT_NV4>
  void launchDualFfnInt8BlkImpl(
    int variant, const int8_t* A, const float* sA, const int8_t* W_ug, const float* sW_ug,
    uint8_t* P_q, uint8_t* P_swz, float clip, cudaStream_t s
  ) const {
    auto gridOf = [&](int bm) { return dim3(((Mp + bm - 1) / bm), FFN / 64); };
    const float gDiv6 = OUT_NV4 ? (inv_gA_prod / 6.0f) : 0.0f;
    const float gFull = OUT_NV4 ? inv_gA_prod : 0.0f;
    if      (variant == 0) dualFfnInt8BlockScaleKernel<C, FFN, 128, 4, 2, 3, HAS_CLIP, OUT_NV4><<<gridOf(128), 256, 0, s>>>(A, sA, W_ug, sW_ug, P_q, P_swz, M, Mp, clip, gDiv6, gFull);
    else if (variant == 1) dualFfnInt8BlockScaleKernel<C, FFN,  96, 3, 2, 3, HAS_CLIP, OUT_NV4><<<gridOf( 96), 192, 0, s>>>(A, sA, W_ug, sW_ug, P_q, P_swz, M, Mp, clip, gDiv6, gFull);
    else                   dualFfnInt8BlockScaleKernel<C, FFN,  64, 2, 4, 2, HAS_CLIP, OUT_NV4><<<gridOf( 64), 128, 0, s>>>(A, sA, W_ug, sW_ug, P_q, P_swz, M, Mp, clip, gDiv6, gFull);
  }

  template<int C, int FFN>
  void launchDualFfnInt8Blk(
    int variant, bool outNv4, const int8_t* A, const float* sA, const int8_t* W_ug, const float* sW_ug,
    uint8_t* P_q, uint8_t* P_swz, float clip, cudaStream_t s
  ) const {
    if (outNv4) {
      if (clip > 0.0f) launchDualFfnInt8BlkImpl<C, FFN, true,  true >(variant, A, sA, W_ug, sW_ug, P_q, P_swz, clip, s);
      else             launchDualFfnInt8BlkImpl<C, FFN, false, true >(variant, A, sA, W_ug, sW_ug, P_q, P_swz, clip, s);
    } else {
      if (clip > 0.0f) launchDualFfnInt8BlkImpl<C, FFN, true,  false>(variant, A, sA, W_ug, sW_ug, P_q, P_swz, clip, s);
      else             launchDualFfnInt8BlkImpl<C, FFN, false, false>(variant, A, sA, W_ug, sW_ug, P_q, P_swz, clip, s);
    }
  }

  template<int C, int FFN>
  void prepareDualFfnInt8BlkAttrs(bool hasClip, bool outNv4) const {
    auto prep = [&](auto clipTag, auto nv4Tag) {
      constexpr bool CL = decltype(clipTag)::value;
      constexpr bool NV = decltype(nv4Tag)::value;
      (void)cudaFuncSetAttribute(dualFfnInt8BlockScaleKernel<C, FFN, 128, 4, 2, 3, CL, NV>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(dualFfnInt8BlockScaleKernel<C, FFN,  96, 3, 2, 3, CL, NV>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
      (void)cudaFuncSetAttribute(dualFfnInt8BlockScaleKernel<C, FFN,  64, 2, 4, 2, CL, NV>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    if (outNv4) {
      if (hasClip) prep(std::true_type{}, std::true_type{}); else prep(std::false_type{}, std::true_type{});
    } else {
      if (hasClip) prep(std::true_type{}, std::false_type{}); else prep(std::false_type{}, std::false_type{});
    }
  }

  template<int C, int FFN>
  void prepareDualFfnNvfp4V2Attrs(bool hasClip, bool outNv4) const {
    auto prep = [&](auto clipTag, auto nv4Tag) {
      constexpr bool CL = decltype(clipTag)::value;
      constexpr bool NV = decltype(nv4Tag)::value;
      (void)cudaFuncSetAttribute(dualFfnNvfp4V2Kernel<C, FFN, CL, NV>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    if (outNv4) {
      if (hasClip) prep(std::true_type{}, std::true_type{}); else prep(std::false_type{}, std::true_type{});
    } else {
      if (hasClip) prep(std::true_type{}, std::false_type{}); else prep(std::false_type{}, std::false_type{});
    }
  }

  // Opt-in shared memory is per device and must be configured even on a cache hit.
  template<int C, int F>
  void prepareLegacyAttrs(bool clip) {
    prepareInt8GemmAttrs<C,3*C,false>();
    prepareInt8GemmAttrs<C,C,true>();
    prepareInt8GemmAttrs<F,C,true>();
    if (useAttnOutGrp32) prepareOutGrp32Attrs<C>();
    if (useFusedOutRms) prepareGrpResRmsAttrs<C,C,true>();
    if (useFusedDnRms) prepareGrpResRmsAttrs<F,C,false>();
    if (ffnInt8Mode == 1) {
      prepareDualFfnGrp64Attrs<C,F>(clip);
      prepareDnGrp64Attrs<F,C>();
    } else if (ffnInt8Mode == 2) {
      prepareDualFfnGrp128Attrs<C,F>(clip);
      prepareDnGrp128Attrs<F,C>();
    } else prepareDualFfnFp16Attrs<C,F>(clip);
    for (const auto& l : layers) {
      if (l.ug_q == ProjQuant::INT8 && l.down_q != ProjQuant::INT8) {
        prepareDualFfnInt8BlkAttrs<C,F>(clip, l.down_q == ProjQuant::NVFP4);
        break;
      }
    }
  }

  void autotuneInt8Kernels() {
    bool hasI8Qkv = false, hasI8Out = false, hasI8Dual = false, hasI8DualBlk = false, hasI8Dn = false;
    bool hasOutToI8Ug = false, hasDnToI8Qkv = false;
    std::vector<int> i8QkvIdx, i8UgIdx;
    for (int i = 0; i < nLayers; i++) {
      const auto& Li = layers[(size_t)i];
      if (Li.qkv_q  == ProjQuant::INT8) { hasI8Qkv = true; i8QkvIdx.push_back(i); }
      if (Li.out_q  == ProjQuant::INT8) hasI8Out = true;
      if (Li.ug_q   == ProjQuant::INT8 && Li.down_q == ProjQuant::INT8) hasI8Dual = true;
      if (Li.ug_q   == ProjQuant::INT8 && Li.down_q != ProjQuant::INT8) { hasI8DualBlk = true; i8UgIdx.push_back(i); }
      if (Li.down_q == ProjQuant::INT8) hasI8Dn = true;
      if (Li.out_q  == ProjQuant::INT8 && Li.ug_q == ProjQuant::INT8) hasOutToI8Ug = true;
      if (i + 1 < nLayers && Li.down_q == ProjQuant::INT8 && layers[(size_t)(i + 1)].qkv_q == ProjQuant::INT8) hasDnToI8Qkv = true;
    }
    const auto& L = layers[0];
    useFusedOutRms = false;
    useFusedDnRms = false;
    if (!hasI8Qkv && !hasI8Out && !hasI8Dual && !hasI8DualBlk && !hasI8Dn) return;

    cudaEvent_t e0 = nullptr, e1 = nullptr;
    FC_CHECK_CUDA(cudaEventCreate(&e0));
    FC_CHECK_CUDA(cudaEventCreate(&e1));

    const int8_t* qBufI8  = reinterpret_cast<const int8_t*>(d_qbuf);
    const int8_t* scrI8   = reinterpret_cast<const int8_t*>(d_scratch);
    dim3 gridRmsWarp((Mp_alloc + 7) / 8);

    if (hasI8Qkv) {
      int qCnt = 0;
      if (C_DIM == 256) {
        i8QkvVar = autotuneInt8GemmOne<256, 768, false>([&](int v, const DeviceLayerWeights&) {
          const auto& Li = layers[(size_t)i8QkvIdx[(size_t)(qCnt++ % i8QkvIdx.size())]];
          launchInt8Gemm<256, 768, false>(v, qBufI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_qkv), reinterpret_cast<const float*>(Li.s_qkv), d_scratch, stream);
        }, e0, e1);
      } else {
        i8QkvVar = autotuneInt8GemmOne<384, 1152, false>([&](int v, const DeviceLayerWeights&) {
          const auto& Li = layers[(size_t)i8QkvIdx[(size_t)(qCnt++ % i8QkvIdx.size())]];
          launchInt8Gemm<384, 1152, false>(v, qBufI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_qkv), reinterpret_cast<const float*>(Li.s_qkv), d_scratch, stream);
        }, e0, e1);
      }
    }

    if (hasI8Out) {
      if (C_DIM == 256) {
        i8OutVar = autotuneInt8GemmOne<256, 256, true>([&](int v, const DeviceLayerWeights& Li) {
          launchInt8Gemm<256, 256, true>(v, scrI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_out), reinterpret_cast<const float*>(Li.s_out), d_h_chunk, stream);
        }, e0, e1);
      } else {
        i8OutVar = autotuneInt8GemmOne<384, 384, true>([&](int v, const DeviceLayerWeights& Li) {
          launchInt8Gemm<384, 384, true>(v, scrI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_out), reinterpret_cast<const float*>(Li.s_out), d_h_chunk, stream);
        }, e0, e1);
      }

      // Autotune Direct Grp32-INT8 OUT kernel (C=256 includes v=7 128s3 8B-stack; C=384 skips 128B-stack v=7!)
      if (C_DIM == 256) prepareOutGrp32Attrs<256>();
      else              prepareOutGrp32Attrs<384>();
      auto ogKey = std::make_tuple(gpuIdx, M, C_DIM, (int)multiStream);
      auto itOg = plans->i8OutGrpVariantCache.find(ogKey);
      if (itOg != plans->i8OutGrpVariantCache.end()) {
        i8OutGrpVar = itOg->second;
      } else {
        float bestMs = 1e9f; int bestV = 0;
        const int nOutGrpV = (C_DIM == 256) ? 8 : 7;
        for (int v = 0; v < nOutGrpV; v++) {
          if (multiStream && M >= 5000 && (v == 1 || v == 3 || v == 5 || v == 6)) continue;
          float ms = timeKernelGraphLayers([&](const DeviceLayerWeights& Li) {
            if (C_DIM == 256) launchOutGrp32<256>(v, qBufI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_out), reinterpret_cast<const float*>(Li.s_out), d_h_chunk, stream);
            else              launchOutGrp32<384>(v, qBufI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_out), reinterpret_cast<const float*>(Li.s_out), d_h_chunk, stream);
          }, e0, e1);
          if (ms < bestMs) { bestMs = ms; bestV = v; }
        }
        i8OutGrpVar = bestV;
        plans->i8OutGrpVariantCache[ogKey] = bestV;
      }

      // v6.5: Autotune Fused OutGrp32+Res+RMSNorm FIRST so Joint Chain Playoff credits saved RMSNorm!
      // Under S>=2 (multiStream), ONLY allow <=48KB MB=2 variants (C=256 v=1 36KB); never serialize S=2 with 60-84KB MB=1!
      const bool canFuseOutRms = hasOutToI8Ug && (!multiStream || C_DIM == 256);
      if (canFuseOutRms) {
        if (C_DIM == 256) prepareGrpResRmsAttrs<256, 256, true>();
        else              prepareGrpResRmsAttrs<384, 384, true>();
        auto orKey = std::make_tuple(gpuIdx, M, C_DIM, (int)multiStream);
        auto itOr = plans->fusedOutRmsCache.find(orKey);
        if (itOr != plans->fusedOutRmsCache.end()) {
          useFusedOutRms = itOr->second.first;
          i8OutRmsVar    = itOr->second.second;
        } else {
          float bestFusMs = 1e9f; int bestFusV = multiStream ? 1 : 0;
          const int vStart = multiStream ? 1 : 0;
          const int vEnd   = multiStream ? 2 : 3;
          for (int v = vStart; v < vEnd; v++) {
            float ms = timeKernelGraphLayers([&](const DeviceLayerWeights& Li) {
              if (C_DIM == 256) launchGrpResRms<256, 256, true>(v, qBufI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_out), reinterpret_cast<const float*>(Li.s_out), d_h_chunk, Li.norm2_gamma, reinterpret_cast<int8_t*>(d_scratch), d_row_scale, Li.norm2_eps, stream);
              else              launchGrpResRms<384, 384, true>(v, qBufI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_out), reinterpret_cast<const float*>(Li.s_out), d_h_chunk, Li.norm2_gamma, reinterpret_cast<int8_t*>(d_scratch), d_row_scale, Li.norm2_eps, stream);
            }, e0, e1);
            if (ms < bestFusMs) { bestFusMs = ms; bestFusV = v; }
          }
          auto runSep = [&](const DeviceLayerWeights& Li) {
            if (C_DIM == 256) {
              launchOutGrp32<256>(i8OutGrpVar, qBufI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_out), reinterpret_cast<const float*>(Li.s_out), d_h_chunk, stream);
              rmsnormInt8WarpKernel<256><<<gridRmsWarp, 256, 0, stream>>>(d_h_chunk, Li.norm2_gamma, reinterpret_cast<int8_t*>(d_scratch), d_row_scale, M, Mp_alloc, Li.norm2_eps);
            } else {
              launchOutGrp32<384>(i8OutGrpVar, qBufI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_out), reinterpret_cast<const float*>(Li.s_out), d_h_chunk, stream);
              rmsnormInt8WarpKernel<384><<<gridRmsWarp, 256, 0, stream>>>(d_h_chunk, Li.norm2_gamma, reinterpret_cast<int8_t*>(d_scratch), d_row_scale, M, Mp_alloc, Li.norm2_eps);
            }
          };
          auto runFus = [&](const DeviceLayerWeights& Li) {
            if (C_DIM == 256) launchGrpResRms<256, 256, true>(bestFusV, qBufI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_out), reinterpret_cast<const float*>(Li.s_out), d_h_chunk, Li.norm2_gamma, reinterpret_cast<int8_t*>(d_scratch), d_row_scale, Li.norm2_eps, stream);
            else              launchGrpResRms<384, 384, true>(bestFusV, qBufI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_out), reinterpret_cast<const float*>(Li.s_out), d_h_chunk, Li.norm2_gamma, reinterpret_cast<int8_t*>(d_scratch), d_row_scale, Li.norm2_eps, stream);
          };
          float tA1 = timeKernelGraphLayers(runSep, e0, e1);
          float tB1 = timeKernelGraphLayers(runFus, e0, e1);
          float tB2 = timeKernelGraphLayers(runFus, e0, e1);
          float tA2 = timeKernelGraphLayers(runSep, e0, e1);
          useFusedOutRms = ((tB1 + tB2) < (tA1 + tA2) * 0.99f);
          i8OutRmsVar = bestFusV;
          plans->fusedOutRmsCache[orKey] = {useFusedOutRms, i8OutRmsVar};
        }
      }

      int forceG32 = -1;
      if (const char* envG32 = std::getenv("KATAGO_FASTCUDA_FORCE_GRP32")) forceG32 = std::atoi(envG32);
      auto c32Key = std::make_tuple(gpuIdx, boardLen, microB, H_DIM, (int)useQKNorm, (int)hasMask, (int)multiStream);
      auto itC32 = plans->useAttnGrp32Cache.find(c32Key);
      if (forceG32 == 0 || forceG32 == 1) {
        useAttnOutGrp32 = (forceG32 == 1);
      } else if (isSm120Dev && sm120UseInt8Out) {
        // v6.7: When SM 12.0 Hybrid explicitly chose INT8 OUT because OutGrp32 beat cuBLASLt MXFP8, keep OutGrp32!
        useAttnOutGrp32 = true;
      } else if (itC32 != plans->useAttnGrp32Cache.end()) {
        useAttnOutGrp32 = itC32->second;
      } else {
        // v6.8 Joint Chain ABBA Playoff: quantize into upper disjoint slice of d_scratch (never aliases QKV!)
        const float grp32Credit = multiStream ? 1.05f : 1.00f;
        int8_t* scrOutI8 = reinterpret_cast<int8_t*>(d_scratch + (size_t)Mp_alloc * 1280);
        auto runTokOut = [&](const DeviceLayerWeights& Li) {
          launchAttn(attnVariant, false, 1, Li, stream);
          if (C_DIM == 256) {
            fp16ToInt8RowQuantKernel<256><<<gridRmsWarp, 256, 0, stream>>>(reinterpret_cast<const half*>(d_qbuf), scrOutI8, d_row_scale, M, Mp_alloc);
            launchInt8Gemm<256, 256, true>(i8OutVar, scrOutI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_out), reinterpret_cast<const float*>(Li.s_out), d_h_chunk, stream);
            if (useFusedOutRms) rmsnormInt8WarpKernel<256><<<gridRmsWarp, 256, 0, stream>>>(d_h_chunk, Li.norm2_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, M, Mp_alloc, Li.norm2_eps);
          } else {
            fp16ToInt8RowQuantKernel<384><<<gridRmsWarp, 256, 0, stream>>>(reinterpret_cast<const half*>(d_qbuf), scrOutI8, d_row_scale, M, Mp_alloc);
            launchInt8Gemm<384, 384, true>(i8OutVar, scrOutI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_out), reinterpret_cast<const float*>(Li.s_out), d_h_chunk, stream);
            if (useFusedOutRms) rmsnormInt8WarpKernel<384><<<gridRmsWarp, 256, 0, stream>>>(d_h_chunk, Li.norm2_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, M, Mp_alloc, Li.norm2_eps);
          }
        };
        auto runGrpOut = [&](const DeviceLayerWeights& Li) {
          launchAttn(attnGrpVariant, false, 2, Li, stream);
          if (useFusedOutRms) {
            if (C_DIM == 256) launchGrpResRms<256, 256, true>(i8OutRmsVar, qBufI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_out), reinterpret_cast<const float*>(Li.s_out), d_h_chunk, Li.norm2_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, Li.norm2_eps, stream);
            else              launchGrpResRms<384, 384, true>(i8OutRmsVar, qBufI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_out), reinterpret_cast<const float*>(Li.s_out), d_h_chunk, Li.norm2_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, Li.norm2_eps, stream);
          } else {
            if (C_DIM == 256) launchOutGrp32<256>(i8OutGrpVar, qBufI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_out), reinterpret_cast<const float*>(Li.s_out), d_h_chunk, stream);
            else              launchOutGrp32<384>(i8OutGrpVar, qBufI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_out), reinterpret_cast<const float*>(Li.s_out), d_h_chunk, stream);
          }
        };
        float tA1 = timeKernelGraphLayers(runTokOut, e0, e1);
        float tB1 = timeKernelGraphLayers(runGrpOut, e0, e1);
        float tB2 = timeKernelGraphLayers(runGrpOut, e0, e1);
        float tA2 = timeKernelGraphLayers(runTokOut, e0, e1);
        useAttnOutGrp32 = ((tB1 + tB2) < (tA1 + tA2) * grp32Credit);
        plans->useAttnGrp32Cache[c32Key] = useAttnOutGrp32;
      }
      if (useAttnOutGrp32) attnVariant = attnGrpVariant;
      else                 useFusedOutRms = false;
    }

    if (hasI8Dual) {
      const bool hasClip = (L.clip > 0.0f);
      if (C_DIM == 256) prepareDualFfnFp16Attrs<256,  768>(hasClip);
      else              prepareDualFfnFp16Attrs<384, 1024>(hasClip);
      auto dKey = std::make_tuple(gpuIdx, M, C_DIM, FFN_DIM, (int)hasClip);
      auto it = plans->i8DualVariantCache.find(dKey);
      if (it != plans->i8DualVariantCache.end()) {
        i8DualVar = it->second;
      } else {
        float bestMs = 1e9f;
        int bestV = 0;
        for (int v = 0; v < 4; v++) {
          float ms = timeKernelGraphLayers([&](const DeviceLayerWeights& Li) {
            if (C_DIM == 256) launchDualFfnInt8Fp16<256,  768>(v, qBufI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_ug), reinterpret_cast<const float*>(Li.s_ug), d_scratch, Li.clip, stream);
            else              launchDualFfnInt8Fp16<384, 1024>(v, qBufI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_ug), reinterpret_cast<const float*>(Li.s_ug), d_scratch, Li.clip, stream);
          }, e0, e1);
          if (ms < bestMs) { bestMs = ms; bestV = v; }
        }
        i8DualVar = bestV;
        plans->i8DualVariantCache[dKey] = bestV;
      }
    }

    if (hasI8Dn) {
      if (C_DIM == 256) {
        i8DnVar = autotuneInt8GemmOne<768, 256, true>([&](int v, const DeviceLayerWeights& Li) {
          launchInt8Gemm<768, 256, true>(v, qBufI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, stream);
        }, e0, e1);
      } else {
        i8DnVar = autotuneInt8GemmOne<1024, 384, true>([&](int v, const DeviceLayerWeights& Li) {
          launchInt8Gemm<1024, 384, true>(v, qBufI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, stream);
        }, e0, e1);
      }
    }

    if (hasI8Dual && hasI8Dn) {
      const bool hasClip = (L.clip > 0.0f);
      if (C_DIM == 256) {
        prepareDualFfnGrp64Attrs<256,  768>(hasClip);
        prepareDnGrp64Attrs<768,  256>();
      } else {
        prepareDualFfnGrp64Attrs<384, 1024>(hasClip);
        prepareDnGrp64Attrs<1024, 384>();
      }
      auto dgKey = std::make_tuple(gpuIdx, M, C_DIM, FFN_DIM, (int)hasClip);
      auto itDg = plans->i8DualGrpVariantCache.find(dgKey);
      if (itDg != plans->i8DualGrpVariantCache.end()) {
        i8DualGrpVar = itDg->second;
      } else {
        float bestMs = 1e9f; int bestV = 0;
        // At M >= 6000 (B>=28 15x15 / B>=20 19x19), WM 128/96/64 (v=0..2) beats WM8x1 (v=3..5); pruning prevents noisy flips!
        const int nDualV = (M >= 6000) ? 3 : 6;
        for (int v = 0; v < nDualV; v++) {
          float ms = timeKernelGraphLayers([&](const DeviceLayerWeights& Li) {
            if (C_DIM == 256) launchDualFfnGrp64<256,  768>(v, qBufI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_ug), reinterpret_cast<const float*>(Li.s_ug), reinterpret_cast<int8_t*>(d_scratch), d_grp_scale, Li.clip, stream);
            else              launchDualFfnGrp64<384, 1024>(v, qBufI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_ug), reinterpret_cast<const float*>(Li.s_ug), reinterpret_cast<int8_t*>(d_scratch), d_grp_scale, Li.clip, stream);
          }, e0, e1);
          if (ms < bestMs) { bestMs = ms; bestV = v; }
        }
        i8DualGrpVar = bestV;
        plans->i8DualGrpVariantCache[dgKey] = bestV;
      }

      auto dnKey = std::make_tuple(gpuIdx, M, FFN_DIM, C_DIM, (int)multiStream);
      auto itDn = plans->i8DnGrpVariantCache.find(dnKey);
      if (itDn != plans->i8DnGrpVariantCache.end()) {
        i8DnGrpVar = itDn->second;
      } else {
        float bestMs = 1e9f; int bestV = 0;
        const int nDnGrpV = (C_DIM == 384) ? 7 : 8;
        for (int v = 0; v < nDnGrpV; v++) {
          if (multiStream && M >= 5000 && (v == 3 || v == 5 || v == 6 || v == 7)) continue;
          float ms = timeKernelGraphLayers([&](const DeviceLayerWeights& Li) {
            if (C_DIM == 256) launchDnGrp64<768,  256>(v, scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, stream);
            else              launchDnGrp64<1024, 384>(v, scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, stream);
          }, e0, e1);
          if (ms < bestMs) { bestMs = ms; bestV = v; }
        }
        i8DnGrpVar = bestV;
        plans->i8DnGrpVariantCache[dnKey] = bestV;
      }

      // v6.5: Autotune Fused DnGrp64+Res+nextNorm1 FIRST so Joint Chain Playoff credits saved RMSNorm!
      const bool canFuseDnRms = hasDnToI8Qkv && (!multiStream || C_DIM == 256);
      if (canFuseDnRms) {
        if (C_DIM == 256) prepareGrpResRmsAttrs<768,  256, false>();
        else              prepareGrpResRmsAttrs<1024, 384, false>();
        auto drKey = std::make_tuple(gpuIdx, M, C_DIM, (int)multiStream);
        auto itDr = plans->fusedDnRmsCache.find(drKey);
        if (itDr != plans->fusedDnRmsCache.end()) {
          useFusedDnRms = itDr->second.first;
          i8DnRmsVar    = itDr->second.second;
        } else {
          float bestFusMs = 1e9f; int bestFusV = multiStream ? 1 : 0;
          const int vStart = multiStream ? 1 : 0;
          const int vEnd   = multiStream ? 2 : 3;
          for (int v = vStart; v < vEnd; v++) {
            float ms = timeKernelGraphLayers([&](const DeviceLayerWeights& Li) {
              if (C_DIM == 256) launchGrpResRms<768,  256, false>(v, scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, Li.norm1_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, Li.norm1_eps, stream);
              else              launchGrpResRms<1024, 384, false>(v, scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, Li.norm1_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, Li.norm1_eps, stream);
            }, e0, e1);
            if (ms < bestFusMs) { bestFusMs = ms; bestFusV = v; }
          }
          auto runSep = [&](const DeviceLayerWeights& Li) {
            if (C_DIM == 256) {
              launchDnGrp64<768,  256>(i8DnGrpVar, scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, stream);
              rmsnormInt8WarpKernel<256><<<gridRmsWarp, 256, 0, stream>>>(d_h_chunk, Li.norm1_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, M, Mp_alloc, Li.norm1_eps);
            } else {
              launchDnGrp64<1024, 384>(i8DnGrpVar, scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, stream);
              rmsnormInt8WarpKernel<384><<<gridRmsWarp, 256, 0, stream>>>(d_h_chunk, Li.norm1_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, M, Mp_alloc, Li.norm1_eps);
            }
          };
          auto runFus = [&](const DeviceLayerWeights& Li) {
            if (C_DIM == 256) launchGrpResRms<768,  256, false>(bestFusV, scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, Li.norm1_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, Li.norm1_eps, stream);
            else              launchGrpResRms<1024, 384, false>(bestFusV, scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, Li.norm1_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, Li.norm1_eps, stream);
          };
          float tA1 = timeKernelGraphLayers(runSep, e0, e1);
          float tB1 = timeKernelGraphLayers(runFus, e0, e1);
          float tB2 = timeKernelGraphLayers(runFus, e0, e1);
          float tA2 = timeKernelGraphLayers(runSep, e0, e1);
          useFusedDnRms = ((tB1 + tB2) < (tA1 + tA2) * 0.99f);
          i8DnRmsVar = bestFusV;
          plans->fusedDnRmsCache[drKey] = {useFusedDnRms, i8DnRmsVar};
        }
      }

      // v6.8: Prepare & autotune Grp128 FFN chain (DualFfnGrp128 + gemmDnGrp128 + Fused DnGrp128+Res+nextNorm1)
      if (C_DIM == 256) {
        prepareDualFfnGrp128Attrs<256,  768>(hasClip);
        prepareDnGrp128Attrs<768,  256>();
      } else {
        prepareDualFfnGrp128Attrs<384, 1024>(hasClip);
        prepareDnGrp128Attrs<1024, 384>();
      }
      auto dn128Key = std::make_tuple(gpuIdx, M, FFN_DIM, C_DIM, (int)multiStream);
      auto itDn128 = plans->i8DnGrp128VariantCache.find(dn128Key);
      if (itDn128 != plans->i8DnGrp128VariantCache.end()) {
        i8DnGrp128Var = itDn128->second;
      } else {
        float bestMs = 1e9f, secondMs = 1e9f; int bestV = 0, secondV = -1;
        const int nDn128V = (C_DIM == 384) ? 4 : 3;
        for (int v = 0; v < nDn128V; v++) {
          float ms = timeKernelGraphLayers([&](const DeviceLayerWeights& Li) {
            if (C_DIM == 256) launchDnGrp128<768,  256>(v, scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, stream);
            else              launchDnGrp128<1024, 384>(v, scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, stream);
          }, e0, e1);
          if (ms < bestMs) { secondMs = bestMs; secondV = bestV; bestMs = ms; bestV = v; }
          else if (ms < secondMs) { secondMs = ms; secondV = v; }
        }
        if (secondV >= 0 && secondV != bestV) {
          auto runA = [&](const DeviceLayerWeights& Li) {
            if (C_DIM == 256) launchDnGrp128<768,  256>(bestV,   scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, stream);
            else              launchDnGrp128<1024, 384>(bestV,   scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, stream);
          };
          auto runB = [&](const DeviceLayerWeights& Li) {
            if (C_DIM == 256) launchDnGrp128<768,  256>(secondV, scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, stream);
            else              launchDnGrp128<1024, 384>(secondV, scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, stream);
          };
          float tA1 = timeKernelGraphLayers(runA, e0, e1), tB1 = timeKernelGraphLayers(runB, e0, e1);
          float tB2 = timeKernelGraphLayers(runB, e0, e1), tA2 = timeKernelGraphLayers(runA, e0, e1);
          if ((tB1 + tB2) < (tA1 + tA2)) bestV = secondV;
        }
        i8DnGrp128Var = bestV;
        plans->i8DnGrp128VariantCache[dn128Key] = bestV;
      }

      int forceG64 = -1;
      if (const char* envG64 = std::getenv("KATAGO_FASTCUDA_FORCE_GRP64")) forceG64 = std::atoi(envG64);
      auto c64Key = std::make_tuple(gpuIdx, M, C_DIM, FFN_DIM, (int)hasClip, (int)multiStream);
      auto itC64 = plans->ffnInt8ModeCache.find(c64Key);
      if (forceG64 >= 0 && forceG64 <= 2) {
        ffnInt8Mode = forceG64;
      } else if (itC64 != plans->ffnInt8ModeCache.end()) {
        ffnInt8Mode = itC64->second;
      } else {
        auto runTokFfn = [&](const DeviceLayerWeights& Li) {
          if (C_DIM == 256) {
            launchDualFfnInt8Fp16<256, 768>(i8DualVar, qBufI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_ug), reinterpret_cast<const float*>(Li.s_ug), d_scratch, Li.clip, stream);
            fp16ToInt8RowQuantKernel<768><<<gridRmsWarp, 256, 0, stream>>>(d_scratch, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, M, Mp_alloc);
            launchInt8Gemm<768, 256, true>(i8DnVar, qBufI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, stream);
            if (useFusedDnRms) rmsnormInt8WarpKernel<256><<<gridRmsWarp, 256, 0, stream>>>(d_h_chunk, Li.norm1_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, M, Mp_alloc, Li.norm1_eps);
          } else {
            launchDualFfnInt8Fp16<384, 1024>(i8DualVar, qBufI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_ug), reinterpret_cast<const float*>(Li.s_ug), d_scratch, Li.clip, stream);
            fp16ToInt8RowQuantKernel<1024><<<gridRmsWarp, 256, 0, stream>>>(d_scratch, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, M, Mp_alloc);
            launchInt8Gemm<1024, 384, true>(i8DnVar, qBufI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, stream);
            if (useFusedDnRms) rmsnormInt8WarpKernel<384><<<gridRmsWarp, 256, 0, stream>>>(d_h_chunk, Li.norm1_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, M, Mp_alloc, Li.norm1_eps);
          }
        };
        auto runGrp64Ffn = [&](const DeviceLayerWeights& Li) {
          if (C_DIM == 256) {
            launchDualFfnGrp64<256, 768>(i8DualGrpVar, qBufI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_ug), reinterpret_cast<const float*>(Li.s_ug), reinterpret_cast<int8_t*>(d_scratch), d_grp_scale, Li.clip, stream);
            if (useFusedDnRms) launchGrpResRms<768, 256, false>(i8DnRmsVar, scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, Li.norm1_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, Li.norm1_eps, stream);
            else               launchDnGrp64<768, 256>(i8DnGrpVar, scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, stream);
          } else {
            launchDualFfnGrp64<384, 1024>(i8DualGrpVar, qBufI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_ug), reinterpret_cast<const float*>(Li.s_ug), reinterpret_cast<int8_t*>(d_scratch), d_grp_scale, Li.clip, stream);
            if (useFusedDnRms) launchGrpResRms<1024, 384, false>(i8DnRmsVar, scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, Li.norm1_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, Li.norm1_eps, stream);
            else               launchDnGrp64<1024, 384>(i8DnGrpVar, scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, stream);
          }
        };
        auto runGrp128Ffn = [&](const DeviceLayerWeights& Li) {
          if (C_DIM == 256) {
            launchDualFfnGrp128<256, 768>(qBufI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_ug), reinterpret_cast<const float*>(Li.s_ug), reinterpret_cast<int8_t*>(d_scratch), d_grp_scale, Li.clip, stream);
            launchDnGrp128<768, 256>(i8DnGrp128Var, scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, stream);
            if (useFusedDnRms) rmsnormInt8WarpKernel<256><<<gridRmsWarp, 256, 0, stream>>>(d_h_chunk, Li.norm1_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, M, Mp_alloc, Li.norm1_eps);
          } else {
            launchDualFfnGrp128<384, 1024>(qBufI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_ug), reinterpret_cast<const float*>(Li.s_ug), reinterpret_cast<int8_t*>(d_scratch), d_grp_scale, Li.clip, stream);
            launchDnGrp128<1024, 384>(i8DnGrp128Var, scrI8, d_grp_scale, reinterpret_cast<const int8_t*>(Li.w_down), reinterpret_cast<const float*>(Li.s_down), d_h_chunk, stream);
            if (useFusedDnRms) rmsnormInt8WarpKernel<384><<<gridRmsWarp, 256, 0, stream>>>(d_h_chunk, Li.norm1_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, M, Mp_alloc, Li.norm1_eps);
          }
        };
        // Step 1: Grp64 vs Grp128 ABBA playoff
        float g64_1 = timeKernelGraphLayers(runGrp64Ffn,  e0, e1);
        float g128_1= timeKernelGraphLayers(runGrp128Ffn, e0, e1);
        float g128_2= timeKernelGraphLayers(runGrp128Ffn, e0, e1);
        float g64_2 = timeKernelGraphLayers(runGrp64Ffn,  e0, e1);
        const int bestGrpMode = ((g128_1 + g128_2) < (g64_1 + g64_2)) ? 2 : 1;
        // Step 2: TokFfn vs bestGrp ABBA playoff
        const float ffnGrpCredit = multiStream ? 1.05f : 1.01f;
        auto runBestGrp = [&](const DeviceLayerWeights& Li) {
          if (bestGrpMode == 2) runGrp128Ffn(Li); else runGrp64Ffn(Li);
        };
        float tA1 = timeKernelGraphLayers(runTokFfn,  e0, e1);
        float tB1 = timeKernelGraphLayers(runBestGrp, e0, e1);
        float tB2 = timeKernelGraphLayers(runBestGrp, e0, e1);
        float tA2 = timeKernelGraphLayers(runTokFfn,  e0, e1);
        ffnInt8Mode = ((tB1 + tB2) < (tA1 + tA2) * ffnGrpCredit) ? bestGrpMode : 0;
        plans->ffnInt8ModeCache[c64Key] = ffnInt8Mode;
      }
      if (ffnInt8Mode != 1) useFusedDnRms = false;
    }

    if (hasI8DualBlk) {
      const auto& Lb0 = layers[(size_t)i8UgIdx[0]];
      const bool hasClip = (Lb0.clip > 0.0f);
      const bool outNv4  = (Lb0.down_q == ProjQuant::NVFP4);
      if (C_DIM == 256) prepareDualFfnInt8BlkAttrs<256,  768>(hasClip, outNv4);
      else              prepareDualFfnInt8BlkAttrs<384, 1024>(hasClip, outNv4);
      auto bKey = std::make_tuple(gpuIdx, M, C_DIM, FFN_DIM, (int)hasClip, (int)outNv4);
      auto itB = plans->i8DualBlkVariantCache.find(bKey);
      if (itB != plans->i8DualBlkVariantCache.end()) {
        i8DualBlkVar = itB->second;
      } else {
        uint8_t* p_q = reinterpret_cast<uint8_t*>(d_scratch);
        uint8_t* p_s = p_q + (size_t)Mp * FFN_DIM;
        float bestMs = 1e9f; int bestV = 0;
        for (int v = 0; v < 3; v++) {
          int idxCnt = 0;
          float ms = timeKernelGraphLayers([&](const DeviceLayerWeights&) {
            const auto& Li = layers[(size_t)i8UgIdx[(size_t)(idxCnt++ % i8UgIdx.size())]];
            if (C_DIM == 256) launchDualFfnInt8Blk<256,  768>(v, outNv4, qBufI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_ug), reinterpret_cast<const float*>(Li.s_ug), p_q, p_s, Li.clip, stream);
            else              launchDualFfnInt8Blk<384, 1024>(v, outNv4, qBufI8, d_row_scale, reinterpret_cast<const int8_t*>(Li.w_ug), reinterpret_cast<const float*>(Li.s_ug), p_q, p_s, Li.clip, stream);
          }, e0, e1);
          if (ms < bestMs) { bestMs = ms; bestV = v; }
        }
        i8DualBlkVar = bestV;
        plans->i8DualBlkVariantCache[bKey] = bestV;
      }
    }

    FC_CHECK_CUDA(cudaEventDestroy(e0));
    FC_CHECK_CUDA(cudaEventDestroy(e1));
  }

  void launchAttn(int variant, bool fp8, int outMode, const DeviceLayerWeights& L, cudaStream_t s) const {
    auto run_for_h_qkn_msk = [&](auto hTag, auto qknTag, auto mskTag) {
      constexpr int H = decltype(hTag)::value;
      constexpr bool QKN = decltype(qknTag)::value;
      constexpr bool MSK = decltype(mskTag)::value;
      if (!fp8) {
        if (boardLen == 15) {
          if      (outMode == 0) dispatchAttnFp16<15, H, QKN, MSK, 0>(variant, L, s);
          else if (outMode == 1) dispatchAttnFp16<15, H, QKN, MSK, 1>(variant, L, s);
          else                   dispatchAttnFp16<15, H, QKN, MSK, 2>(variant, L, s);
        } else {
          if      (outMode == 0) dispatchAttnFp16<19, H, QKN, MSK, 0>(variant, L, s);
          else if (outMode == 1) dispatchAttnFp16<19, H, QKN, MSK, 1>(variant, L, s);
          else                   dispatchAttnFp16<19, H, QKN, MSK, 2>(variant, L, s);
        }
      } else {
        dispatchAttnFp8<H, QKN, MSK>(variant, L, s);
      }
    };
    auto run_for_h = [&](auto hTag) {
      if (useQKNorm) {
        if (hasMask) run_for_h_qkn_msk(hTag, std::true_type{},  std::true_type{});
        else         run_for_h_qkn_msk(hTag, std::true_type{},  std::false_type{});
      } else {
        if (hasMask) run_for_h_qkn_msk(hTag, std::false_type{}, std::true_type{});
        else         run_for_h_qkn_msk(hTag, std::false_type{}, std::false_type{});
      }
    };
    if (H_DIM == 8) run_for_h(std::integral_constant<int, 8>{});
    else            run_for_h(std::integral_constant<int, 12>{});
  }

  int autotuneAttnMode(int outMode) {
    prepareAttnAttrs(outMode);

    auto cacheKey = std::make_tuple(gpuIdx, boardLen, microB, H_DIM, (int)useQKNorm, (int)hasMask, (int)useFp8Attn, outMode, (int)multiStream);
    auto it = plans->attnVariantCache.find(cacheKey);
    if (it != plans->attnVariantCache.end()) {
      return it->second;
    }

    const int numVariants = (boardLen == 19) ? 15 : (useFp8Attn ? 4 : 14);
    // Warm up GPU boost clocks before timing variant 0 so cold clocks never skew selection
    for (int w = 0; w < 4; w++)
      for (int l = 0; l < nLayers; l++) launchAttn(0, useFp8Attn, outMode, layers[(size_t)l], stream);
    FC_CHECK_CUDA(cudaStreamSynchronize(stream));

    cudaEvent_t e0 = nullptr, e1 = nullptr;
    FC_CHECK_CUDA(cudaEventCreate(&e0));
    FC_CHECK_CUDA(cudaEventCreate(&e1));
    float bestMs = 1e9f, secondMs = 1e9f;
    int bestV = 0, secondV = -1;
    for (int v = 0; v < numVariants; v++) {
      // v6.7: Skip 3x K/V traffic (QS3) on 19x19 under S>=2; skip 2x K/V (QS2) on 15x15/19x19 when S>=2 & microB>=32
      // (both SM 8.9 & SM 12.0 lose ~1% under S=2 with QS2); skip 15x15 v=13 (BKV=128) under S>=2 (reg pressure)!
      if (boardLen == 19 && multiStream && (v == 8 || v == 9)) continue;
      if (boardLen == 19 && multiStream && microB >= 32 && (v == 2 || v == 3 || v == 6 || v == 7 || v == 10 || v == 11)) continue;
      if (boardLen == 15 && !useFp8Attn && multiStream && (v == 13 || (microB >= 32 && (v == 3 || v == 4 || v == 7 || v == 9)))) continue;
      float ms = timeKernelGraphLayers([&](const DeviceLayerWeights& Li) {
        launchAttn(v, useFp8Attn, outMode, Li, stream);
      }, e0, e1);
      if (ms < bestMs) { secondMs = bestMs; secondV = bestV; bestMs = ms; bestV = v; }
      else if (ms < secondMs) { secondMs = ms; secondV = v; }
    }
    // v6.1 ABBA playoff between top-2 Attention variants cancels thermal drift!
    if (secondV >= 0 && secondV != bestV) {
      auto runA = [&](const DeviceLayerWeights& Li) { launchAttn(bestV,   useFp8Attn, outMode, Li, stream); };
      auto runB = [&](const DeviceLayerWeights& Li) { launchAttn(secondV, useFp8Attn, outMode, Li, stream); };
      float tA1 = timeKernelGraphLayers(runA, e0, e1);
      float tB1 = timeKernelGraphLayers(runB, e0, e1);
      float tB2 = timeKernelGraphLayers(runB, e0, e1);
      float tA2 = timeKernelGraphLayers(runA, e0, e1);
      if ((tB1 + tB2) < (tA1 + tA2)) bestV = secondV;
    }
    plans->attnVariantCache[cacheKey] = bestV;
    FC_CHECK_CUDA(cudaEventDestroy(e0));
    FC_CHECK_CUDA(cudaEventDestroy(e1));
    return bestV;
  }

  void autotuneAttn() {
    const auto& L = layers[0];
    if (L.out_q == ProjQuant::INT8) {
      attnVariant    = autotuneAttnMode(1); // FP16 fallback
      attnGrpVariant = autotuneAttnMode(2); // Direct Grp32-INT8 (v4.0)
    } else {
      attnVariant = autotuneAttnMode(0);    // SM 12.0 MXFP8
    }
  }

  void enqueueGenericTrunk(cudaStream_t s) {
    dim3 gridRms((Mp + 3) / 4);
    dim3 gridRmsWarp((Mp_alloc + 7) / 8);
    dim3 gridSwi(Mp);
    dim3 gridFfn(Mp / 128, FFN_DIM / 64);

    bool skipNextNorm1 = false;
    for (int i = 0; i < nLayers; i++) {
      const auto& L = layers[i];
      bool skipNorm2 = false;

      // --- Attention Block ---
      if (L.qkv_q == ProjQuant::INT8) {
        if (C_DIM == 256) {
          if (!skipNextNorm1) rmsnormInt8WarpKernel<256><<<gridRmsWarp, 256, 0, s>>>(d_h_chunk, L.norm1_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, M, Mp_alloc, L.norm1_eps);
          launchInt8Gemm<256, 768, false>(i8QkvVar, reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_qkv), reinterpret_cast<const float*>(L.s_qkv), d_scratch, s);
        } else {
          if (!skipNextNorm1) rmsnormInt8WarpKernel<384><<<gridRmsWarp, 256, 0, s>>>(d_h_chunk, L.norm1_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, M, Mp_alloc, L.norm1_eps);
          launchInt8Gemm<384, 1152, false>(i8QkvVar, reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_qkv), reinterpret_cast<const float*>(L.s_qkv), d_scratch, s);
        }
      } else if (L.qkv_q == ProjQuant::NVFP4) {
        if (C_DIM == 256) rmsnormBlkWarpKernel<256, 1, true><<<gridRmsWarp, 256, 0, s>>>(d_h_chunk, L.norm1_gamma, d_qbuf, d_sbuf, M, Mp, L.norm1_eps, inv_gA_norm / 6.0f, inv_gA_norm);
        else              rmsnormBlkWarpKernel<384, 1, true><<<gridRmsWarp, 256, 0, s>>>(d_h_chunk, L.norm1_gamma, d_qbuf, d_sbuf, M, Mp, L.norm1_eps, inv_gA_norm / 6.0f, inv_gA_norm);
        plan_qkv_nv4.run(lt, ws, wsSize, d_qbuf, d_sbuf, L.w_qkv, L.s_qkv, d_scratch, d_scratch, L.alpha_qkv, s);
      } else {
        if (C_DIM == 256) rmsnormBlkWarpKernel<256, 0><<<gridRmsWarp, 256, 0, s>>>(d_h_chunk, L.norm1_gamma, d_qbuf, d_sbuf, M, Mp, L.norm1_eps, 0.0f, 0.0f);
        else              rmsnormBlkWarpKernel<384, 0><<<gridRmsWarp, 256, 0, s>>>(d_h_chunk, L.norm1_gamma, d_qbuf, d_sbuf, M, Mp, L.norm1_eps, 0.0f, 0.0f);
        plan_qkv_mx8.run(lt, ws, wsSize, d_qbuf, d_sbuf, L.w_qkv, L.s_qkv, d_scratch, d_scratch, L.alpha_qkv, s);
      }
      skipNextNorm1 = false;

      if (L.out_q == ProjQuant::INT8) {
        if (useAttnOutGrp32) {
          // v4.0 Direct Grp32-INT8 Attn -> gemmOutGrp32Kernel (or v6.4 Fused OutGrp32+Res+RMSNorm!)
          launchAttn(attnGrpVariant, false, 2, L, s);
          if (useFusedOutRms && L.ug_q == ProjQuant::INT8) {
            if (C_DIM == 256) launchGrpResRms<256, 256, true>(i8OutRmsVar, reinterpret_cast<const int8_t*>(d_qbuf), d_grp_scale, reinterpret_cast<const int8_t*>(L.w_out), reinterpret_cast<const float*>(L.s_out), d_h_chunk, L.norm2_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, L.norm2_eps, s);
            else              launchGrpResRms<384, 384, true>(i8OutRmsVar, reinterpret_cast<const int8_t*>(d_qbuf), d_grp_scale, reinterpret_cast<const int8_t*>(L.w_out), reinterpret_cast<const float*>(L.s_out), d_h_chunk, L.norm2_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, L.norm2_eps, s);
            skipNorm2 = true;
          } else {
            if (C_DIM == 256) launchOutGrp32<256>(i8OutGrpVar, reinterpret_cast<const int8_t*>(d_qbuf), d_grp_scale, reinterpret_cast<const int8_t*>(L.w_out), reinterpret_cast<const float*>(L.s_out), d_h_chunk, s);
            else              launchOutGrp32<384>(i8OutGrpVar, reinterpret_cast<const int8_t*>(d_qbuf), d_grp_scale, reinterpret_cast<const int8_t*>(L.w_out), reinterpret_cast<const float*>(L.s_out), d_h_chunk, s);
          }
        } else {
          launchAttn(attnVariant, false, 1, L, s); // writes FP16 [Mp, C] into d_qbuf
          if (C_DIM == 256) {
            fp16ToInt8RowQuantKernel<256><<<gridRmsWarp, 256, 0, s>>>(reinterpret_cast<const half*>(d_qbuf), reinterpret_cast<int8_t*>(d_scratch), d_row_scale, M, Mp_alloc);
            launchInt8Gemm<256, 256, true>(i8OutVar, reinterpret_cast<const int8_t*>(d_scratch), d_row_scale, reinterpret_cast<const int8_t*>(L.w_out), reinterpret_cast<const float*>(L.s_out), d_h_chunk, s);
          } else {
            fp16ToInt8RowQuantKernel<384><<<gridRmsWarp, 256, 0, s>>>(reinterpret_cast<const half*>(d_qbuf), reinterpret_cast<int8_t*>(d_scratch), d_row_scale, M, Mp_alloc);
            launchInt8Gemm<384, 384, true>(i8OutVar, reinterpret_cast<const int8_t*>(d_scratch), d_row_scale, reinterpret_cast<const int8_t*>(L.w_out), reinterpret_cast<const float*>(L.s_out), d_h_chunk, s);
          }
        }
      } else {
        launchAttn(attnVariant, useFp8Attn, 0, L, s); // writes MXFP8 into d_qbuf, d_sbuf
        plan_out_mx8.run(lt, ws, wsSize, d_qbuf, d_sbuf, L.w_out, L.s_out, d_h_chunk, d_h_chunk, L.alpha_out, s);
      }

      // --- FFN Block ---
      if (L.ug_q == ProjQuant::INT8) {
        if (!skipNorm2) {
          if (C_DIM == 256) rmsnormInt8WarpKernel<256><<<gridRmsWarp, 256, 0, s>>>(d_h_chunk, L.norm2_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, M, Mp_alloc, L.norm2_eps);
          else              rmsnormInt8WarpKernel<384><<<gridRmsWarp, 256, 0, s>>>(d_h_chunk, L.norm2_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, M, Mp_alloc, L.norm2_eps);
        }

        if (L.down_q == ProjQuant::INT8) {
          if (ffnInt8Mode == 2) {
            // v6.8 Direct Grp128-INT8 Dual-FFN -> gemmDnGrp128Kernel (halves DOWN I2F+FFMA work!)
            if (C_DIM == 256) {
              launchDualFfnGrp128<256, 768>(reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_ug), reinterpret_cast<const float*>(L.s_ug), reinterpret_cast<int8_t*>(d_scratch), d_grp_scale, L.clip, s);
              launchDnGrp128<768, 256>(i8DnGrp128Var, reinterpret_cast<const int8_t*>(d_scratch), d_grp_scale, reinterpret_cast<const int8_t*>(L.w_down), reinterpret_cast<const float*>(L.s_down), d_h_chunk, s);
            } else {
              launchDualFfnGrp128<384, 1024>(reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_ug), reinterpret_cast<const float*>(L.s_ug), reinterpret_cast<int8_t*>(d_scratch), d_grp_scale, L.clip, s);
              launchDnGrp128<1024, 384>(i8DnGrp128Var, reinterpret_cast<const int8_t*>(d_scratch), d_grp_scale, reinterpret_cast<const int8_t*>(L.w_down), reinterpret_cast<const float*>(L.s_down), d_h_chunk, s);
            }
          } else if (ffnInt8Mode == 1) {
            // v4.0 Direct Grp64-INT8 Dual-FFN -> gemmDnGrp64Kernel (or v6.4 Fused DnGrp64+Res+nextNorm1!)
            const bool fuseDn = (useFusedDnRms && (i + 1 < nLayers) && layers[(size_t)(i + 1)].qkv_q == ProjQuant::INT8);
            if (C_DIM == 256) {
              launchDualFfnGrp64<256, 768>(i8DualGrpVar, reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_ug), reinterpret_cast<const float*>(L.s_ug), reinterpret_cast<int8_t*>(d_scratch), d_grp_scale, L.clip, s);
              if (fuseDn) {
                const auto& Ln = layers[(size_t)(i + 1)];
                launchGrpResRms<768, 256, false>(i8DnRmsVar, reinterpret_cast<const int8_t*>(d_scratch), d_grp_scale, reinterpret_cast<const int8_t*>(L.w_down), reinterpret_cast<const float*>(L.s_down), d_h_chunk, Ln.norm1_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, Ln.norm1_eps, s);
                skipNextNorm1 = true;
              } else {
                launchDnGrp64<768, 256>(i8DnGrpVar, reinterpret_cast<const int8_t*>(d_scratch), d_grp_scale, reinterpret_cast<const int8_t*>(L.w_down), reinterpret_cast<const float*>(L.s_down), d_h_chunk, s);
              }
            } else {
              launchDualFfnGrp64<384, 1024>(i8DualGrpVar, reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_ug), reinterpret_cast<const float*>(L.s_ug), reinterpret_cast<int8_t*>(d_scratch), d_grp_scale, L.clip, s);
              if (fuseDn) {
                const auto& Ln = layers[(size_t)(i + 1)];
                launchGrpResRms<1024, 384, false>(i8DnRmsVar, reinterpret_cast<const int8_t*>(d_scratch), d_grp_scale, reinterpret_cast<const int8_t*>(L.w_down), reinterpret_cast<const float*>(L.s_down), d_h_chunk, Ln.norm1_gamma, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, Ln.norm1_eps, s);
                skipNextNorm1 = true;
              } else {
                launchDnGrp64<1024, 384>(i8DnGrpVar, reinterpret_cast<const int8_t*>(d_scratch), d_grp_scale, reinterpret_cast<const int8_t*>(L.w_down), reinterpret_cast<const float*>(L.s_down), d_h_chunk, s);
              }
            }
          } else {
            if (C_DIM == 256) {
              launchDualFfnInt8Fp16<256, 768>(i8DualVar, reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_ug), reinterpret_cast<const float*>(L.s_ug), d_scratch, L.clip, s);
              fp16ToInt8RowQuantKernel<768><<<gridRmsWarp, 256, 0, s>>>(d_scratch, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, M, Mp_alloc);
              launchInt8Gemm<768, 256, true>(i8DnVar, reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_down), reinterpret_cast<const float*>(L.s_down), d_h_chunk, s);
            } else {
              launchDualFfnInt8Fp16<384, 1024>(i8DualVar, reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_ug), reinterpret_cast<const float*>(L.s_ug), d_scratch, L.clip, s);
              fp16ToInt8RowQuantKernel<1024><<<gridRmsWarp, 256, 0, s>>>(d_scratch, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, M, Mp_alloc);
              launchInt8Gemm<1024, 384, true>(i8DnVar, reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_down), reinterpret_cast<const float*>(L.s_down), d_h_chunk, s);
            }
          }
        } else {
          // v6.3 Fused Dual-FFN INT8 -> ZERO-SMEM direct MXFP8 or NVFP4 in d_scratch -> cuBLASLt DOWN+Res!
          uint8_t* p_q = reinterpret_cast<uint8_t*>(d_scratch);
          uint8_t* p_s = p_q + (size_t)Mp * FFN_DIM;
          const bool outNv4 = (L.down_q == ProjQuant::NVFP4);
          if (C_DIM == 256) launchDualFfnInt8Blk<256,  768>(i8DualBlkVar, outNv4, reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_ug), reinterpret_cast<const float*>(L.s_ug), p_q, p_s, L.clip, s);
          else              launchDualFfnInt8Blk<384, 1024>(i8DualBlkVar, outNv4, reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_ug), reinterpret_cast<const float*>(L.s_ug), p_q, p_s, L.clip, s);
          if (outNv4) plan_dn_nv4.run(lt, ws, wsSize, p_q, p_s, L.w_down, L.s_down, d_h_chunk, d_h_chunk, L.alpha_down, s);
          else        plan_dn_mx8.run(lt, ws, wsSize, p_q, p_s, L.w_down, L.s_down, d_h_chunk, d_h_chunk, L.alpha_down, s);
        }
      } else if (L.ug_q == ProjQuant::NVFP4) {
        // v6.4 SM 12.0 Warp RMSNorm->NVFP4 + Fused Dual-FFN NVFP4 V2 (C=256 & C=384, 1.6-1.7x faster than INT8!)
        uint8_t* p_q = reinterpret_cast<uint8_t*>(d_scratch);
        uint8_t* p_s = p_q + (size_t)Mp * FFN_DIM;
        const bool outNv4 = (L.down_q == ProjQuant::NVFP4);
        const bool hasClip = (L.clip > 0.0f);
        if (C_DIM == 256) {
          rmsnormBlkWarpKernel<256, 1><<<gridRmsWarp, 256, 0, s>>>(d_h_chunk, L.norm2_gamma, d_qbuf, d_sbuf, M, Mp, L.norm2_eps, inv_gA_norm / 6.0f, inv_gA_norm);
          if (outNv4) {
            if (hasClip) dualFfnNvfp4V2Kernel<256, 768, true,  true ><<<gridFfn, 256, 0, s>>>(d_qbuf, d_sbuf, L.w_ug, reinterpret_cast<const uint8_t*>(L.s_ug), p_q, p_s, M, Mp, L.alpha_ug, L.clip, inv_gA_prod / 6.0f, inv_gA_prod);
            else         dualFfnNvfp4V2Kernel<256, 768, false, true ><<<gridFfn, 256, 0, s>>>(d_qbuf, d_sbuf, L.w_ug, reinterpret_cast<const uint8_t*>(L.s_ug), p_q, p_s, M, Mp, L.alpha_ug, L.clip, inv_gA_prod / 6.0f, inv_gA_prod);
            plan_dn_nv4.run(lt, ws, wsSize, p_q, p_s, L.w_down, L.s_down, d_h_chunk, d_h_chunk, L.alpha_down, s);
          } else {
            if (hasClip) dualFfnNvfp4V2Kernel<256, 768, true,  false><<<gridFfn, 256, 0, s>>>(d_qbuf, d_sbuf, L.w_ug, reinterpret_cast<const uint8_t*>(L.s_ug), p_q, p_s, M, Mp, L.alpha_ug, L.clip, 0.0f, 0.0f);
            else         dualFfnNvfp4V2Kernel<256, 768, false, false><<<gridFfn, 256, 0, s>>>(d_qbuf, d_sbuf, L.w_ug, reinterpret_cast<const uint8_t*>(L.s_ug), p_q, p_s, M, Mp, L.alpha_ug, L.clip, 0.0f, 0.0f);
            plan_dn_mx8.run(lt, ws, wsSize, p_q, p_s, L.w_down, L.s_down, d_h_chunk, d_h_chunk, L.alpha_down, s);
          }
        } else {
          rmsnormBlkWarpKernel<384, 1><<<gridRmsWarp, 256, 0, s>>>(d_h_chunk, L.norm2_gamma, d_qbuf, d_sbuf, M, Mp, L.norm2_eps, inv_gA_norm / 6.0f, inv_gA_norm);
          if (outNv4) {
            if (hasClip) dualFfnNvfp4V2Kernel<384, 1024, true,  true ><<<gridFfn, 256, 0, s>>>(d_qbuf, d_sbuf, L.w_ug, reinterpret_cast<const uint8_t*>(L.s_ug), p_q, p_s, M, Mp, L.alpha_ug, L.clip, inv_gA_prod / 6.0f, inv_gA_prod);
            else         dualFfnNvfp4V2Kernel<384, 1024, false, true ><<<gridFfn, 256, 0, s>>>(d_qbuf, d_sbuf, L.w_ug, reinterpret_cast<const uint8_t*>(L.s_ug), p_q, p_s, M, Mp, L.alpha_ug, L.clip, inv_gA_prod / 6.0f, inv_gA_prod);
            plan_dn_nv4.run(lt, ws, wsSize, p_q, p_s, L.w_down, L.s_down, d_h_chunk, d_h_chunk, L.alpha_down, s);
          } else {
            if (hasClip) dualFfnNvfp4V2Kernel<384, 1024, true,  false><<<gridFfn, 256, 0, s>>>(d_qbuf, d_sbuf, L.w_ug, reinterpret_cast<const uint8_t*>(L.s_ug), p_q, p_s, M, Mp, L.alpha_ug, L.clip, 0.0f, 0.0f);
            else         dualFfnNvfp4V2Kernel<384, 1024, false, false><<<gridFfn, 256, 0, s>>>(d_qbuf, d_sbuf, L.w_ug, reinterpret_cast<const uint8_t*>(L.s_ug), p_q, p_s, M, Mp, L.alpha_ug, L.clip, 0.0f, 0.0f);
            plan_dn_mx8.run(lt, ws, wsSize, p_q, p_s, L.w_down, L.s_down, d_h_chunk, d_h_chunk, L.alpha_down, s);
          }
        }
      } else {
        // MXFP8 UP+GATE path
        if (C_DIM == 256) rmsnormBlkWarpKernel<256, 0><<<gridRmsWarp, 256, 0, s>>>(d_h_chunk, L.norm2_gamma, d_qbuf, d_sbuf, M, Mp, L.norm2_eps, 0.0f, 0.0f);
        else              rmsnormBlkWarpKernel<384, 0><<<gridRmsWarp, 256, 0, s>>>(d_h_chunk, L.norm2_gamma, d_qbuf, d_sbuf, M, Mp, L.norm2_eps, 0.0f, 0.0f);
        plan_ug_mx8.run(lt, ws, wsSize, d_qbuf, d_sbuf, L.w_ug, L.s_ug, d_scratch, d_scratch, L.alpha_ug, s);
        if (L.down_q == ProjQuant::NVFP4) {
          if (FFN_DIM == 768) swigluQuantKernel<768,  true><<<gridSwi, 768 / 4,  0, s>>>(d_scratch, d_qbuf, d_sbuf, M, Mp, L.clip, inv_gA_prod / 6.0f, inv_gA_prod);
          else                swigluQuantKernel<1024, true><<<gridSwi, 1024 / 4, 0, s>>>(d_scratch, d_qbuf, d_sbuf, M, Mp, L.clip, inv_gA_prod / 6.0f, inv_gA_prod);
          plan_dn_nv4.run(lt, ws, wsSize, d_qbuf, d_sbuf, L.w_down, L.s_down, d_h_chunk, d_h_chunk, L.alpha_down, s);
        } else {
          if (FFN_DIM == 768) swigluQuantKernel<768,  false><<<gridSwi, 768 / 4,  0, s>>>(d_scratch, d_qbuf, d_sbuf, M, Mp, L.clip, 0.0f, 0.0f);
          else                swigluQuantKernel<1024, false><<<gridSwi, 1024 / 4, 0, s>>>(d_scratch, d_qbuf, d_sbuf, M, Mp, L.clip, 0.0f, 0.0f);
          plan_dn_mx8.run(lt, ws, wsSize, d_qbuf, d_sbuf, L.w_down, L.s_down, d_h_chunk, d_h_chunk, L.alpha_down, s);
        }
      }
    }
  }

  void enqueueChunk(int bOff, cudaStream_t s) {

    // 0. Extract mask if HAS_MASK
    if (hasMask) {
      if (boardLen == 15) {
        if (inputsUseNHWC) extractMaskKernel<true,  15><<<microB, 256, 0, s>>>(d_in_spatial, d_mask_u8, d_mask_bits, d_mask_sum, bOff, microB);
        else               extractMaskKernel<false, 15><<<microB, 256, 0, s>>>(d_in_spatial, d_mask_u8, d_mask_bits, d_mask_sum, bOff, microB);
      } else {
        if (inputsUseNHWC) extractMaskKernel<true,  19><<<microB, 256, 0, s>>>(d_in_spatial, d_mask_u8, d_mask_bits, d_mask_sum, bOff, microB);
        else               extractMaskKernel<false, 19><<<microB, 256, 0, s>>>(d_in_spatial, d_mask_u8, d_mask_bits, d_mask_sum, bOff, microB);
      }
    }

    // 1. Stem: pack 3x3 spatial + global -> d_scratch [Mp, 256] FP16 -> FP16 GEMM -> d_h_chunk [Mp, C]
    if (boardLen == 15) {
      if (inputsUseNHWC) {
        if (hasMask) stemPackKernel<true, true, 15><<<Mp, 128, 0, s>>>(d_in_spatial, d_in_global, d_mask_u8, d_scratch, bOff, microB, Mp);
        else if (microB >= 48) stemPackSmemKernel<15, 1><<<dim3(microB + 1, 1), 256, 0, s>>>(d_in_spatial, d_in_global, d_scratch, bOff, microB, Mp);
        else if (microB >= 24) stemPackSmemKernel<15, 2><<<dim3(microB + 1, 2), 256, 0, s>>>(d_in_spatial, d_in_global, d_scratch, bOff, microB, Mp);
        else if (microB >= 12) stemPackSmemKernel<15, 6><<<dim3(microB + 1, 6), 256, 0, s>>>(d_in_spatial, d_in_global, d_scratch, bOff, microB, Mp);
        else                   stemPackKernel<true, false, 15><<<Mp, 128, 0, s>>>(d_in_spatial, d_in_global, nullptr, d_scratch, bOff, microB, Mp);
      } else {
        if (hasMask) stemPackKernel<false, true,  15><<<Mp, 128, 0, s>>>(d_in_spatial, d_in_global, d_mask_u8, d_scratch, bOff, microB, Mp);
        else         stemPackKernel<false, false, 15><<<Mp, 128, 0, s>>>(d_in_spatial, d_in_global, nullptr,   d_scratch, bOff, microB, Mp);
      }
    } else {
      if (inputsUseNHWC) {
        if (hasMask) stemPackKernel<true, true, 19><<<Mp, 128, 0, s>>>(d_in_spatial, d_in_global, d_mask_u8, d_scratch, bOff, microB, Mp);
        else if (microB >= 48) stemPackSmemKernel<19, 1><<<dim3(microB + 1, 1), 256, 0, s>>>(d_in_spatial, d_in_global, d_scratch, bOff, microB, Mp);
        else if (microB >= 24) stemPackSmemKernel<19, 2><<<dim3(microB + 1, 2), 256, 0, s>>>(d_in_spatial, d_in_global, d_scratch, bOff, microB, Mp);
        else if (microB >= 12) stemPackSmemKernel<19, 6><<<dim3(microB + 1, 6), 256, 0, s>>>(d_in_spatial, d_in_global, d_scratch, bOff, microB, Mp);
        else                   stemPackKernel<true, false, 19><<<Mp, 128, 0, s>>>(d_in_spatial, d_in_global, nullptr, d_scratch, bOff, microB, Mp);
      } else {
        if (hasMask) stemPackKernel<false, true,  19><<<Mp, 128, 0, s>>>(d_in_spatial, d_in_global, d_mask_u8, d_scratch, bOff, microB, Mp);
        else         stemPackKernel<false, false, 19><<<Mp, 128, 0, s>>>(d_in_spatial, d_in_global, nullptr,   d_scratch, bOff, microB, Mp);
      }
    }
    plan_stem_fp16.run(lt, ws, wsSize, d_scratch, d_w_stem, d_h_chunk, s);

    // 2. Trunk Layers
    if (packedTrunk) packedTrunk->enqueue(microB, s);
    else enqueueGenericTrunk(s);

    // 3. Final TrunkTip BN+Act -> Combined 1x1 Conv (FP16 on SM89, FP32 on SM120) -> Zero-Spill W32 Fused Policy+Value Head (v6.1)
    half*  d_tip = d_scratch;
    void*  d_pgv_raw = reinterpret_cast<uint8_t*>(d_scratch) + (size_t)Mp * 2048;
    {
      const int tipBlocks = (Mp + 7) / 8;
      if (C_DIM == 256) {
        if (hasMask) trunkTipBnActKernel<256, true ><<<tipBlocks, 256, 0, s>>>(d_h_chunk, d_mask_u8, d_tip, d_tip_scale, d_tip_bias, M, Mp, tipAct);
        else         trunkTipBnActKernel<256, false><<<tipBlocks, 256, 0, s>>>(d_h_chunk, nullptr,   d_tip, d_tip_scale, d_tip_bias, M, Mp, tipAct);
      } else {
        if (hasMask) trunkTipBnActKernel<384, true ><<<tipBlocks, 256, 0, s>>>(d_h_chunk, d_mask_u8, d_tip, d_tip_scale, d_tip_bias, M, Mp, tipAct);
        else         trunkTipBnActKernel<384, false><<<tipBlocks, 256, 0, s>>>(d_h_chunk, nullptr,   d_tip, d_tip_scale, d_tip_bias, M, Mp, tipAct);
      }
    }
    plan_head_fp32.run(lt, ws, wsSize, d_tip, d_w_pgv, d_pgv_raw, s);

    const bool usePass2 = (std::max({p1, g1, v1}) <= 64);
    auto launch_heads = [&](auto boardTag) {
      // Keep BL in the launching lambda so MSVC doesn't capture a local
      // constexpr as a runtime value in the host-side CUDA stub.
      auto run_fused = [&](auto maskTag, auto passTag) {
        constexpr int BL = decltype(boardTag)::value;
        constexpr bool MSK = decltype(maskTag)::value;
        constexpr int MP = decltype(passTag)::value;
        const uint8_t* mPtr = MSK ? d_mask_u8 : nullptr;
        const float* msPtr  = MSK ? d_mask_sum : nullptr;
        if (headFp16) {
          fusedPolicyValueHeadKernel<half, MSK, BL, 32, MP><<<dim3(microB, 2), 1024, 0, s>>>(
            reinterpret_cast<const half*>(d_pgv_raw), mPtr, msPtr,
            d_g1_scale, d_g1_bias, d_w_gpool_bias,
            d_p1_scale, d_p1_bias, d_w_p2, d_w_gpool_pass,
            d_v1_scale, d_v1_bias, d_w_own,
            d_w_v2, d_b_v2, d_w_v3, d_b_v3, d_w_sv3, d_b_sv3,
            d_out_policy, d_out_value, d_out_scoreValue, d_out_ownership,
            bOff, p1, g1, v1, v2, numVal, numScoreVal, PGV, g1Act, p1Act, v1Act, v2Act);
        } else {
          fusedPolicyValueHeadKernel<float, MSK, BL, 32, MP><<<dim3(microB, 2), 1024, 0, s>>>(
            reinterpret_cast<const float*>(d_pgv_raw), mPtr, msPtr,
            d_g1_scale, d_g1_bias, d_w_gpool_bias,
            d_p1_scale, d_p1_bias, d_w_p2, d_w_gpool_pass,
            d_v1_scale, d_v1_bias, d_w_own,
            d_w_v2, d_b_v2, d_w_v3, d_b_v3, d_w_sv3, d_b_sv3,
            d_out_policy, d_out_value, d_out_scoreValue, d_out_ownership,
            bOff, p1, g1, v1, v2, numVal, numScoreVal, PGV, g1Act, p1Act, v1Act, v2Act);
        }
      };
      if (usePass2) {
        if (hasMask) run_fused(std::true_type{},  std::integral_constant<int, 2>{});
        else         run_fused(std::false_type{}, std::integral_constant<int, 2>{});
      } else {
        if (hasMask) run_fused(std::true_type{},  std::integral_constant<int, 4>{});
        else         run_fused(std::false_type{}, std::integral_constant<int, 4>{});
      }
    };
    if (boardLen == 15) launch_heads(std::integral_constant<int, 15>{});
    else                launch_heads(std::integral_constant<int, 19>{});
  }

  void init(
    int gpuIdx_, int boardLen_, int batchSize, bool inputsUseNHWC_, bool hasMask_,
    FastCudaMode reqMode, const HostModelData& model,
    const std::vector<std::vector<float>>& ropeCosSinPerLayer,
    const QuantSidecarData* sidecar,
    int concurrentStreams = 1
  ) {
    gpuIdx = gpuIdx_;
    FC_CHECK_CUDA(cudaSetDevice(gpuIdx));

    if (boardLen_ != 15 && boardLen_ != 19) {
      throw std::runtime_error("FastCudaFullEngine: only boardLen=15 and boardLen=19 are supported");
    }
    boardLen = boardLen_;
    S = boardLen * boardLen;
    maskWords = ((S + 63) / 64) * 2; // 8 for 15x15, 12 for 19x19

    C_DIM = model.trunkChannels;
    H_DIM = model.numHeads;
    FFN_DIM = model.ffnChannels;
    nLayers = model.numLayers;
    useQKNorm = model.useQKNorm;
    totalB = batchSize;
    inputsUseNHWC = inputsUseNHWC_;
    hasMask = hasMask_;

    if (!((C_DIM == 384 && H_DIM == 12 && FFN_DIM == 1024) ||
          (C_DIM == 256 && H_DIM == 8  && FFN_DIM == 768))) {
      throw std::runtime_error("FastCudaFullEngine: only (C=384,H=12,FFN=1024) and (C=256,H=8,FFN=768) are supported");
    }
    if ((int)ropeCosSinPerLayer.size() != nLayers) {
      throw std::runtime_error("FastCudaFullEngine: ropeCosSinPerLayer size mismatch");
    }

    int ccMajor = 0, ccMinor = 0;
    FC_CHECK_CUDA(cudaDeviceGetAttribute(&ccMajor, cudaDevAttrComputeCapabilityMajor, gpuIdx));
    FC_CHECK_CUDA(cudaDeviceGetAttribute(&ccMinor, cudaDevAttrComputeCapabilityMinor, gpuIdx));
    if (ccMajor < 8) {
      throw std::runtime_error(
        "FastCudaFullEngine: requires SM 8.0+ (Ampere/Ada/Blackwell), got SM " +
        std::to_string(ccMajor) + "." + std::to_string(ccMinor));
    }
    const bool isSm120 = (ccMajor >= 10);
    isSm120Dev = isSm120;
    multiStream = (concurrentStreams >= 2);

    // Unified zero-calib PERFECT (<= 0.005) defaults:
    // - SM 12.0+ (Blackwell): perf_int8_mx8 across all models (both clipped b36 and unclipped b24; lossless Elo in 6,000-game 100po match)
    // - SM 8.9 (Ada / 4090 D): int8 (All-Fused INT8 + FP16 Attn, zero calibration)
    const bool hasModelClip = (!model.layers.empty() && model.layers[0].swigluClip > 0.0f);
    if (reqMode == FastCudaMode::AUTO) {
      mode = isSm120 ? FastCudaMode::PERF_INT8_MX8 : FastCudaMode::INT8;
    } else {
      mode = reqMode;
    }
    if (!isSm120 && mode != FastCudaMode::INT8) {
      throw std::runtime_error(
        "FastCudaFullEngine: SM " + std::to_string(ccMajor) + "." + std::to_string(ccMinor) +
        " does not support MXFP8/NVFP4 hardware modes; use auto or int8");
    }
    const bool isSidecarNvfp4Mode =
      mode == FastCudaMode::PERF_DN_NVFP4 || mode == FastCudaMode::PERF_HYB16_NVFP4 ||
      mode == FastCudaMode::PERF_HYB20_NVFP4 || mode == FastCudaMode::HYB_FFN_NVFP4 ||
      mode == FastCudaMode::HYB_FFN_NVFP4_FP8A;
    if (C_DIM == 256 && isSidecarNvfp4Mode) {
      throw std::runtime_error("FastCudaFullEngine: sidecar NVFP4 modes are only supported on C=384 clipped models; use perf_int8_mx8, perf_int8_dn4, perf_int8_nv4, perf_nv4_all, int8, or mxfp8 for C=256");
    }

    useFp8Attn = (mode == FastCudaMode::HYB_FFN_NVFP4_FP8A ||
                  mode == FastCudaMode::PERF_INT8_MX8_FP8A ||
                  mode == FastCudaMode::MXFP8_FP8A);
    if (boardLen == 19 && (useFp8Attn || isSidecarNvfp4Mode)) {
      throw std::runtime_error("FastCudaFullEngine: 19x19 supports only high-accuracy zero-calib modes (perf_int8_mx8, perf_int8_dn4, perf_int8_nv4, perf_nv4_all, int8, mxfp8)");
    }
    inv_gA_norm = hasModelClip ? 256.0f : 64.0f;
    inv_gA_prod = hasModelClip ? 160.0f : 6.0f;

    p1 = model.p1Channels;
    g1 = model.g1Channels;
    v1 = model.v1Channels;
    v2 = model.v2Channels;
    PGV = p1 + g1 + v1;
    numVal = model.numValueChannels;
    numScoreVal = model.numScoreValueChannels;
    tipAct = model.tipAct; g1Act = model.g1Act; p1Act = model.p1Act;
    v1Act = model.v1Act; v2Act = model.v2Act;

    if (p1 > 128 || g1 > 128 || v1 > 128 || v2 > 256 || PGV > 512) {
      throw std::runtime_error("FastCudaFullEngine: unsupported head channel dimensions");
    }

    int reqMicroB = 0;
    if (const char* envMb = std::getenv("KATAGO_FASTCUDA_MICROB")) {
      int v = std::atoi(envMb);
      if (v > 0 && (totalB % v) == 0) reqMicroB = v;
    }
    if (reqMicroB > 0) {
      microB = reqMicroB;
      nChunks = totalB / microB;
    } else if (!isSm120 && concurrentStreams >= 2 && boardLen == 19 && C_DIM == 384 && totalB >= 32 && (totalB % 16) == 0) {
      // SM 8.9 72 MB L2 residency for multi-stream 19x19 C=384 (+3.9% at B=32 S=2, +26% at B=64 S=2!)
      microB = 16;
      nChunks = totalB / 16;
    } else if (!isSm120 && concurrentStreams >= 2 && ((boardLen == 15 && C_DIM == 384) || (boardLen == 19 && C_DIM == 256)) && totalB >= 64 && (totalB % 32) == 0) {
      // SM 8.9 72 MB L2 residency for multi-stream B=64 S=2 on b36 15x15 & b24 19x19 (b24 15x15 fits L2 at microB=64 -> +4.6%!)
      microB = 32;
      nChunks = totalB / 32;
    } else if (isSm120 && concurrentStreams >= 2 && boardLen == 19 && totalB >= 64 && (totalB % 32) == 0) {
      // SM 12.0 96 MB L2 residency for multi-stream 19x19 B=64 S=2 (+2.7-3.1% on b36 & b24!)
      microB = 32;
      nChunks = totalB / 32;
    } else if (totalB > 64 && (totalB % 64) == 0) {
      microB = 64;
      nChunks = totalB / 64;
    } else {
      microB = totalB;
      nChunks = 1;
    }
    setSize(microB, S);

    FC_CHECK_LT(cublasLtCreate(&lt));
    FC_CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (nChunks >= 2) {
      FC_CHECK_CUDA(cudaStreamCreateWithFlags(&h2dStream, cudaStreamNonBlocking));
      FC_CHECK_CUDA(cudaStreamCreateWithFlags(&d2hStream, cudaStreamNonBlocking));
      h2dChunkEvents.resize((size_t)nChunks, nullptr);
      chunkComputeDoneEvents.resize((size_t)nChunks, nullptr);
      chunkD2hDoneEvents.resize((size_t)nChunks, nullptr);
      for (int c = 0; c < nChunks; c++) {
        FC_CHECK_CUDA(cudaEventCreateWithFlags(&h2dChunkEvents[(size_t)c], cudaEventDisableTiming));
        FC_CHECK_CUDA(cudaEventCreateWithFlags(&chunkComputeDoneEvents[(size_t)c], cudaEventDisableTiming));
        FC_CHECK_CUDA(cudaEventCreateWithFlags(&chunkD2hDoneEvents[(size_t)c], cudaEventDisableTiming));
      }
    }
    FC_CHECK_CUDA(cudaMalloc(&ws, wsSize));
    ownedDevicePtrs.push_back(ws);

    auto allocZero = [&](size_t bytes) -> void* {
      void* p = nullptr;
      FC_CHECK_CUDA(cudaMalloc(&p, bytes));
      ownedDevicePtrs.push_back(p);
      FC_CHECK_CUDA(cudaMemset(p, 0, bytes));
      return p;
    };

    d_in_spatial     = static_cast<float*>(allocZero((size_t)totalB * 22 * (size_t)S * sizeof(float)));
    d_in_global      = static_cast<float*>(allocZero((size_t)totalB * 39 * sizeof(float)));
    // Contiguous d_out_blob enables 1-shot D2H DMA when actualBatchSize == totalB!
    const size_t polElts = (size_t)totalB * (size_t)(S + 1);
    const size_t valElts = (size_t)totalB * (size_t)numVal;
    const size_t svElts  = (size_t)totalB * (size_t)numScoreVal;
    const size_t ownElts = (size_t)totalB * (size_t)S;
    outBlobBytes = (polElts + valElts + svElts + ownElts) * sizeof(float);
    d_out_blob       = static_cast<float*>(allocZero(outBlobBytes));
    d_out_policy     = d_out_blob;
    d_out_value      = d_out_policy + polElts;
    d_out_scoreValue = d_out_value + valElts;
    d_out_ownership  = d_out_scoreValue + svElts;

    if (hasMask) {
      d_mask_u8   = static_cast<uint8_t*>(allocZero((size_t)Mp_alloc));
      d_mask_bits = static_cast<uint32_t*>(allocZero((size_t)microB * (size_t)maskWords * sizeof(uint32_t)));
      d_mask_sum  = static_cast<float*>(allocZero((size_t)microB * sizeof(float)));
    }

    d_h_chunk    = static_cast<half*>(allocZero((size_t)Mp_alloc * (size_t)C_DIM * sizeof(half)));
    d_scratch    = static_cast<half*>(allocZero((size_t)Mp_alloc * 2048 * sizeof(half))); // Mp_alloc * 4096 B
    d_qbuf       = static_cast<uint8_t*>(allocZero((size_t)Mp_alloc * (size_t)std::max(C_DIM * 2, FFN_DIM)));
    d_sbuf       = static_cast<uint8_t*>(allocZero((size_t)(Mp / 128) * 16 * 512));
    d_row_scale  = static_cast<float*>(allocZero((size_t)Mp_alloc * sizeof(float)));
    const size_t grpScaleElts = (size_t)std::max(H_DIM, FFN_DIM / 64) * (size_t)Mp_alloc;
    d_grp_scale  = static_cast<float*>(allocZero(grpScaleElts * sizeof(float)));

    // Stem & Head weights
    d_w_stem    = allocAndUploadHalf(model.wStem, ownedDevicePtrs);
    d_tip_scale = allocAndUpload(model.tipScale, ownedDevicePtrs);
    d_tip_bias  = allocAndUpload(model.tipBias, ownedDevicePtrs);

    std::vector<float> wPgv((size_t)PGV * (size_t)C_DIM);
    std::memcpy(wPgv.data(), model.wP1.data(), (size_t)p1 * (size_t)C_DIM * sizeof(float));
    std::memcpy(wPgv.data() + (size_t)p1 * (size_t)C_DIM, model.wG1.data(), (size_t)g1 * (size_t)C_DIM * sizeof(float));
    std::memcpy(wPgv.data() + (size_t)(p1 + g1) * (size_t)C_DIM, model.wV1.data(), (size_t)v1 * (size_t)C_DIM * sizeof(float));
    d_w_pgv = allocAndUploadHalf(wPgv, ownedDevicePtrs);

    d_g1_scale     = allocAndUpload(model.g1Scale, ownedDevicePtrs);
    d_g1_bias      = allocAndUpload(model.g1Bias, ownedDevicePtrs);
    d_w_gpool_bias = allocAndUpload(model.wGpoolToBias, ownedDevicePtrs);
    d_p1_scale     = allocAndUpload(model.p1Scale, ownedDevicePtrs);
    d_p1_bias      = allocAndUpload(model.p1Bias, ownedDevicePtrs);
    d_w_p2         = allocAndUpload(model.wP2, ownedDevicePtrs);
    d_w_gpool_pass = allocAndUpload(model.wGpoolToPass, ownedDevicePtrs);

    d_v1_scale = allocAndUpload(model.v1Scale, ownedDevicePtrs);
    d_v1_bias  = allocAndUpload(model.v1Bias, ownedDevicePtrs);
    d_w_own    = allocAndUpload(model.wOwn, ownedDevicePtrs);
    d_w_v2     = allocAndUpload(model.wV2, ownedDevicePtrs);
    d_b_v2     = allocAndUpload(model.bV2, ownedDevicePtrs);
    d_w_v3     = allocAndUpload(model.wV3, ownedDevicePtrs);
    d_b_v3     = allocAndUpload(model.bV3, ownedDevicePtrs);
    d_w_sv3    = allocAndUpload(model.wSV3, ownedDevicePtrs);
    d_b_sv3    = allocAndUpload(model.bSV3, ownedDevicePtrs);

    // Seed non-zero finite synthetic data before all autotuning (cuBLASLt + SM120 Hybrid + Attn + INT8)
    // (defeats Ada/Blackwell hardware zero-compression so timings match real inference!)
    if (hasMask) {
      std::vector<uint32_t> ones((size_t)microB * (size_t)maskWords, 0xffffffffu);
      FC_CHECK_CUDA(cudaMemcpy(d_mask_bits, ones.data(), ones.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    {
      FC_CHECK_CUDA(cudaMemsetAsync(d_h_chunk, 0x30, (size_t)M * (size_t)C_DIM * sizeof(half), stream));
      FC_CHECK_CUDA(cudaMemsetAsync(d_scratch, 0x30, (size_t)M * 2048 * sizeof(half), stream));
      FC_CHECK_CUDA(cudaMemsetAsync(d_qbuf,    0x15, (size_t)M * (size_t)std::max(C_DIM * 2, FFN_DIM), stream));
      FC_CHECK_CUDA(cudaMemsetAsync(d_sbuf,     127, (size_t)(Mp / 128) * 16 * 512, stream));
      std::vector<float> seedSc((size_t)Mp_alloc, 0.0f);
      for (int r = 0; r < M; r++) seedSc[(size_t)r] = 0.001f;
      FC_CHECK_CUDA(cudaMemcpyAsync(d_row_scale, seedSc.data(), (size_t)Mp_alloc * sizeof(float), cudaMemcpyHostToDevice, stream));
      std::vector<float> seedGrp(grpScaleElts, 0.004f);
      FC_CHECK_CUDA(cudaMemcpyAsync(d_grp_scale, seedGrp.data(), grpScaleElts * sizeof(float), cudaMemcpyHostToDevice, stream));
      FC_CHECK_CUDA(cudaStreamSynchronize(stream));
    }

    // Only resolve AUTO after allocating the shared stem/head workspace.
    // Explicit precision modes and the original tuning overrides retain
    // the existing layouts. An unsupported layer falls back as a whole.
    const bool isB36 = boardLen == 15 && C_DIM == 384 && nLayers == 36 && useQKNorm && hasModelClip;
    const bool isB24 = (boardLen == 15 || boardLen == 19) && C_DIM == 256 && nLayers == 24 &&
                       !useQKNorm && !hasModelClip;
    if (reqMode == FastCudaMode::AUTO && (isB36 || isB24) &&
        !std::getenv("KATAGO_FASTCUDA_HYBRID") && !std::getenv("KATAGO_FASTCUDA_FORCE_I8OUT") &&
        !std::getenv("KATAGO_FASTCUDA_FORCE_GRP32") && !std::getenv("KATAGO_FASTCUDA_FORCE_GRP64")) {
      packedTrunk = makePackedTrunk(
        gpuIdx, ccMajor*10 + ccMinor, boardLen, microB, Mp_alloc, hasMask, multiStream,
        model, ropeCosSinPerLayer,
        {d_h_chunk, d_scratch, d_qbuf, d_row_scale, d_grp_scale, d_mask_bits}, stream
      );
      if (packedTrunk) {
        mode = isB36 ? FastCudaMode::B36 : FastCudaMode::B24;
        attnVariant = packedTrunk->attentionVariant();
      }
    }

    useCudaGraphs = model.tuning.useCudaGraphs;
    const TuneMode policy = model.tuning.mode;
    TimingCache disk(model.tuning, gpuIdx, "board", {
      boardLen, C_DIM, nLayers, microB, (int)mode, (int)hasMask, (int)multiStream,
      (int)hasModelClip, (int)useQKNorm, (int)(sidecar != nullptr)
    });

    plans = &disk.group<BoardPlans>();

    // v6.4 SM 12.0 Per-Shape Hybrid Autotune inside PERF_INT8_MX8 / PERF_INT8_DN4 / PERF_INT8_NV4:
    // Automatically picks Direct Grp32/Grp64 INT8 over cuBLASLt MXFP8 whenever cuBLASLt hits a
    // 170-SM wave cliff (e.g. b36 M=7200 B=32, b24 M=3600 B=16). Strictly higher accuracy, zero extra VRAM!
    sm120UseInt8Out = false;
    sm120UseInt8Ffn = false;
    int enableHybrid = 1;
    if (const char* envHyb = std::getenv("KATAGO_FASTCUDA_HYBRID")) enableHybrid = std::atoi(envHyb);
    int forceI8Out = 0;
    if (const char* envFio = std::getenv("KATAGO_FASTCUDA_FORCE_I8OUT")) forceI8Out = std::atoi(envFio);
    const bool wantHybOut = !packedTrunk && isSm120 && (mode == FastCudaMode::PERF_INT8_MX8 || mode == FastCudaMode::PERF_INT8_DN4 || mode == FastCudaMode::PERF_INT8_NV4 || mode == FastCudaMode::PERF_NV4_ALL);
    const bool wantHybFfn = !packedTrunk && isSm120 && (mode == FastCudaMode::PERF_INT8_MX8);
    if (wantHybOut && forceI8Out != 0) {
      sm120UseInt8Out = true;
    }
    if (model.tuning.enabled() && wantHybOut && enableHybrid != 0) {
      // Hybrid selection may construct Lt plans, hence a distinct mutex.
      const std::lock_guard<std::mutex> hybridGuard(plans->hybridMutex);
      const bool hasClip = hasModelClip;
      auto savedHybrid = disk.read("hybrid", {2,2});
      bool foundHyb = !savedHybrid.empty();
      if (foundHyb) {
        if (!forceI8Out) sm120UseInt8Out = savedHybrid[0];
        if (wantHybFfn) sm120UseInt8Ffn = savedHybrid[1];
      }
      if (!foundHyb) {
        const int nTuneL = std::min(nLayers, 12);
        const size_t wStride = (size_t)2 * (size_t)FFN_DIM * (size_t)C_DIM;
        const size_t sStride = 64 * 1024;
        uint8_t* dWPool = nullptr; uint8_t* dSWPool = nullptr; float* dSF = nullptr;
        FC_CHECK_CUDA(cudaMalloc(&dWPool, (size_t)nTuneL * wStride));
        FC_CHECK_CUDA(cudaMalloc(&dSWPool, (size_t)nTuneL * sStride));
        FC_CHECK_CUDA(cudaMalloc(&dSF, (size_t)2 * (size_t)FFN_DIM * sizeof(float)));
        FC_CHECK_CUDA(cudaMemsetAsync(dWPool, 0x22, (size_t)nTuneL * wStride, stream));
        FC_CHECK_CUDA(cudaMemsetAsync(dSWPool, 127, (size_t)nTuneL * sStride, stream));
        std::vector<float> hSf((size_t)2 * (size_t)FFN_DIM, 0.004f);
        FC_CHECK_CUDA(cudaMemcpyAsync(dSF, hSf.data(), hSf.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        FC_CHECK_CUDA(cudaStreamSynchronize(stream));

        plan_out_mx8.init(gpuIdx, lt, ws, wsSize, Mp, C_DIM, C_DIM,   false, 1.0f, d_qbuf, dWPool, d_sbuf, dSWPool, d_h_chunk, policy, disk);
        if (wantHybFfn) plan_dn_mx8.init(gpuIdx, lt, ws, wsSize, Mp, C_DIM, FFN_DIM, false, 1.0f, d_qbuf, dWPool, d_sbuf, dSWPool, d_h_chunk, policy, disk);

        cudaEvent_t e0 = nullptr, e1 = nullptr;
        FC_CHECK_CUDA(cudaEventCreate(&e0));
        FC_CHECK_CUDA(cudaEventCreate(&e1));
        auto timeDummy = [&](auto fn) -> float {
          for (int l = 0; l < std::min(nTuneL, 4); l++) fn(l);
          FC_CHECK_CUDA(cudaStreamSynchronize(stream));
          cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
          if (!useCudaGraphs)
            return timeDirect(stream, e0, e1, 4, [&]() {
              for (int l = 0; l < nTuneL; l++) fn(l);
            });
          FC_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
          for (int l = 0; l < nTuneL; l++) fn(l);
          FC_CHECK_CUDA(cudaStreamEndCapture(stream, &g));
          FC_CHECK_CUDA(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
          FC_CHECK_CUDA(cudaGraphLaunch(ge, stream));
          FC_CHECK_CUDA(cudaStreamSynchronize(stream));
          FC_CHECK_CUDA(cudaEventRecord(e0, stream));
          for (int r = 0; r < 4; r++) FC_CHECK_CUDA(cudaGraphLaunch(ge, stream));
          FC_CHECK_CUDA(cudaEventRecord(e1, stream));
          FC_CHECK_CUDA(cudaEventSynchronize(e1));
          float ms = 0.0f; FC_CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
          FC_CHECK_CUDA(cudaGraphExecDestroy(ge)); FC_CHECK_CUDA(cudaGraphDestroy(g));
          return ms;
        };

        if (C_DIM == 256) prepareOutGrp32Attrs<256>(); else prepareOutGrp32Attrs<384>();
        float tOutMx = timeDummy([&](int l) {
          plan_out_mx8.run(lt, ws, wsSize, d_qbuf, d_sbuf, dWPool + (size_t)l * wStride, dSWPool + (size_t)l * sStride, d_h_chunk, d_h_chunk, 1.0f, stream);
        });
        float tOutI8 = 1e9f;
        for (int v : {0, 2, 4, 5, 6, 7}) {
          if (C_DIM == 384 && v == 7) continue;
          float t = timeDummy([&](int l) {
            const int8_t* Wl = reinterpret_cast<const int8_t*>(dWPool + (size_t)l * wStride);
            if (C_DIM == 256) launchOutGrp32<256>(v, reinterpret_cast<const int8_t*>(d_qbuf), d_grp_scale, Wl, dSF, d_h_chunk, stream);
            else              launchOutGrp32<384>(v, reinterpret_cast<const int8_t*>(d_qbuf), d_grp_scale, Wl, dSF, d_h_chunk, stream);
          });
          if (t < tOutI8) tOutI8 = t;
        }
        const float hybOutThr = multiStream ? 0.90f : 0.96f;
        bool pickI8Out = (tOutI8 < tOutMx * hybOutThr);
        if (forceI8Out == 0) sm120UseInt8Out = pickI8Out;

        bool pickI8Ffn = false;
        if (wantHybFfn) {
          if (C_DIM == 256) {
            prepareDualFfnInt8BlkAttrs<256, 768>(hasClip, false);
            prepareDualFfnGrp64Attrs<256, 768>(hasClip);
            prepareDnGrp64Attrs<768, 256>();
          } else {
            prepareDualFfnInt8BlkAttrs<384, 1024>(hasClip, false);
            prepareDualFfnGrp64Attrs<384, 1024>(hasClip);
            prepareDnGrp64Attrs<1024, 384>();
          }
          uint8_t* p_q = reinterpret_cast<uint8_t*>(d_scratch);
          uint8_t* p_s = p_q + (size_t)Mp * FFN_DIM;
          const float clipVal = hasClip ? model.layers[0].swigluClip : 0.0f;
          float tFfnMx = timeDummy([&](int l) {
            const int8_t* Wl = reinterpret_cast<const int8_t*>(dWPool + (size_t)l * wStride);
            if (C_DIM == 256) launchDualFfnInt8Blk<256,  768>(0, false, reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, Wl, dSF, p_q, p_s, clipVal, stream);
            else              launchDualFfnInt8Blk<384, 1024>(0, false, reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, Wl, dSF, p_q, p_s, clipVal, stream);
            plan_dn_mx8.run(lt, ws, wsSize, p_q, p_s, dWPool + (size_t)l * wStride, dSWPool + (size_t)l * sStride, d_h_chunk, d_h_chunk, 1.0f, stream);
          });
          float tFfnI8 = 1e9f;
          for (int dv : {0, 2, 5, 6}) {
            float t = timeDummy([&](int l) {
              const int8_t* Wl = reinterpret_cast<const int8_t*>(dWPool + (size_t)l * wStride);
              if (C_DIM == 256) {
                launchDualFfnGrp64<256, 768>(0, reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, Wl, dSF, reinterpret_cast<int8_t*>(d_scratch), d_grp_scale, clipVal, stream);
                launchDnGrp64<768, 256>(dv, reinterpret_cast<const int8_t*>(d_scratch), d_grp_scale, Wl, dSF, d_h_chunk, stream);
              } else {
                launchDualFfnGrp64<384, 1024>(0, reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, Wl, dSF, reinterpret_cast<int8_t*>(d_scratch), d_grp_scale, clipVal, stream);
                launchDnGrp64<1024, 384>(dv, reinterpret_cast<const int8_t*>(d_scratch), d_grp_scale, Wl, dSF, d_h_chunk, stream);
              }
            });
            if (t < tFfnI8) tFfnI8 = t;
          }
          const float hybFfnThr = multiStream ? 0.92f : 0.97f;
          pickI8Ffn = (tFfnI8 < tFfnMx * hybFfnThr);
          sm120UseInt8Ffn = pickI8Ffn;
        }

        FC_CHECK_CUDA(cudaEventDestroy(e0));
        FC_CHECK_CUDA(cudaEventDestroy(e1));
        FC_CHECK_CUDA(cudaFree(dWPool));
        FC_CHECK_CUDA(cudaFree(dSWPool));
        FC_CHECK_CUDA(cudaFree(dSF));
        disk.save("hybrid", {pickI8Out, pickI8Ffn});
        if (sm120UseInt8Out) plan_out_mx8.destroy();
        if (wantHybFfn && sm120UseInt8Ffn) plan_dn_mx8.destroy();
      }
    }

    int nv4Edge = 0;
    if (const char* envEdg = std::getenv("KATAGO_FASTCUDA_NV4_EDGE")) nv4Edge = std::atoi(envEdg);
    int qkvEdge = 2;
    if (const char* envQEdg = std::getenv("KATAGO_FASTCUDA_QKV_EDGE")) qkvEdge = std::atoi(envQEdg);

    const bool hasValidSidecar = (sidecar != nullptr && sidecar->loaded &&
                              (int)sidecar->numLayers == nLayers &&
                              (int)sidecar->trunkChannels == C_DIM &&
                              (int)sidecar->ffnChannels == FFN_DIM);

    bool needQkvMx8 = false, needQkvNv4 = false, needOutMx8 = false, needUgMx8 = false, needDnMx8 = false, needDnNv4 = false;
    if (!packedTrunk) layers.resize((size_t)nLayers);

    for (int i = 0; !packedTrunk && i < nLayers; i++) {
      const HostLayerDesc& src = model.layers[(size_t)i];
      DeviceLayerWeights& dst = layers[(size_t)i];
      dst.norm1_gamma  = allocAndUploadHalf(src.norm1Gamma, ownedDevicePtrs);
      dst.norm1_eps    = src.norm1Eps;
      dst.q_gamma      = src.useQKNorm ? allocAndUploadHalf(src.qGamma, ownedDevicePtrs) : nullptr;
      dst.q_eps        = src.qEps;
      dst.k_gamma      = src.useQKNorm ? allocAndUploadHalf(src.kGamma, ownedDevicePtrs) : nullptr;
      dst.k_eps        = src.kEps;
      dst.rope_cos_sin = allocAndUploadHalf2(ropeCosSinPerLayer[(size_t)i], ownedDevicePtrs);
      dst.norm2_gamma  = allocAndUploadHalf(src.norm2Gamma, ownedDevicePtrs);
      dst.norm2_eps    = src.norm2Eps;
      dst.clip         = src.swigluClip;

      ProjQuant qQkv = ProjQuant::MXFP8, qOut = ProjQuant::MXFP8;
      ProjQuant qUg  = ProjQuant::MXFP8, qDn  = ProjQuant::MXFP8;

      if (mode == FastCudaMode::INT8) {
        qQkv = ProjQuant::INT8; qOut = ProjQuant::INT8; qUg = ProjQuant::INT8; qDn = ProjQuant::INT8;
      } else if (mode == FastCudaMode::PERF_INT8_MX8) {
        qQkv = ProjQuant::INT8;
        qOut = sm120UseInt8Out ? ProjQuant::INT8 : ProjQuant::MXFP8;
        qUg  = ProjQuant::INT8;
        qDn  = sm120UseInt8Ffn ? ProjQuant::INT8 : ProjQuant::MXFP8;
      } else if (mode == FastCudaMode::PERF_INT8_MX8_FP8A) {
        qQkv = ProjQuant::INT8; qOut = ProjQuant::MXFP8; qUg = ProjQuant::INT8; qDn = ProjQuant::MXFP8;
      } else if (mode == FastCudaMode::PERF_INT8_DN4) {
        qQkv = ProjQuant::INT8;
        qOut = sm120UseInt8Out ? ProjQuant::INT8 : ProjQuant::MXFP8;
        qUg  = ProjQuant::INT8;
        qDn  = ProjQuant::NVFP4;
      } else if (mode == FastCudaMode::PERF_INT8_NV4) {
        qQkv = ProjQuant::INT8;
        qOut = sm120UseInt8Out ? ProjQuant::INT8 : ProjQuant::MXFP8;
        qUg  = (nv4Edge > 0 && (i < nv4Edge || i >= nLayers - nv4Edge)) ? ProjQuant::INT8 : ProjQuant::NVFP4;
        qDn  = hasModelClip ? ProjQuant::NVFP4 : ProjQuant::MXFP8;
      } else if (mode == FastCudaMode::PERF_NV4_ALL) {
        qQkv = (qkvEdge > 0 && (i < qkvEdge || i >= nLayers - qkvEdge)) ? ProjQuant::INT8 : ProjQuant::NVFP4;
        qOut = sm120UseInt8Out ? ProjQuant::INT8 : ProjQuant::MXFP8;
        qUg  = (nv4Edge > 0 && (i < nv4Edge || i >= nLayers - nv4Edge)) ? ProjQuant::INT8 : ProjQuant::NVFP4;
        qDn  = hasModelClip ? ProjQuant::NVFP4 : ProjQuant::MXFP8;
      } else if (mode == FastCudaMode::MXFP8 || mode == FastCudaMode::MXFP8_FP8A) {
        // all MXFP8
      } else if (mode == FastCudaMode::PERF_DN_NVFP4) {
        qDn = ProjQuant::NVFP4;
      } else if (mode == FastCudaMode::PERF_HYB16_NVFP4) {
        if (i >= 8 && i < 24) qUg = ProjQuant::NVFP4;
        qDn = ProjQuant::NVFP4;
      } else if (mode == FastCudaMode::PERF_HYB20_NVFP4) {
        if (i >= 6 && i < 26) qUg = ProjQuant::NVFP4;
        qDn = ProjQuant::NVFP4;
      } else {
        qUg = ProjQuant::NVFP4; qDn = ProjQuant::NVFP4;
      }

      dst.qkv_q = qQkv; dst.out_q = qOut; dst.ug_q = qUg; dst.down_q = qDn;

      // Pack QKV
      if (qQkv == ProjQuant::INT8) {
        packMatrixInt8OnGpu(src.wQkv, 3 * C_DIM, C_DIM, dst.w_qkv, dst.s_qkv, ownedDevicePtrs, stream);
      } else if (qQkv == ProjQuant::NVFP4) {
        needQkvNv4 = true;
        float gW = packMatrixNvfp4RtnOnGpu(src.wQkv, 3 * C_DIM, C_DIM, dst.w_qkv, dst.s_qkv, ownedDevicePtrs, stream, /*useRht16=*/true);
        dst.alpha_qkv = gW / inv_gA_norm;
      } else {
        needQkvMx8 = true; dst.alpha_qkv = 1.0f;
        packMatrixMxfp8OnGpu(src.wQkv, 3 * C_DIM, C_DIM, dst.w_qkv, dst.s_qkv, ownedDevicePtrs, stream);
      }

      // Pack OUT
      if (qOut == ProjQuant::INT8) {
        packMatrixInt8OnGpu(src.wOut, C_DIM, C_DIM, dst.w_out, dst.s_out, ownedDevicePtrs, stream);
      } else {
        needOutMx8 = true; dst.alpha_out = 1.0f;
        packMatrixMxfp8OnGpu(src.wOut, C_DIM, C_DIM, dst.w_out, dst.s_out, ownedDevicePtrs, stream);
      }

      // Pack UG (v6.6: 64-col tile-interleaved for BOTH INT8 and NVFP4 Dual-FFN paths!)
      if (qUg == ProjQuant::INT8) {
        packUgInterleavedInt8OnGpu(src.wUg, FFN_DIM, C_DIM, dst.w_ug, dst.s_ug, ownedDevicePtrs, stream);
      } else if (qUg == ProjQuant::NVFP4) {
        if (hasValidSidecar) {
          const auto& srcUg = sidecar->layers[(size_t)i].w_ug;
          std::vector<uint8_t> wUgIl(srcUg.size());
          const int nTiles = FFN_DIM / 64;
          const size_t tileBytes = (size_t)64 * (C_DIM / 2);
          for (int t = 0; t < nTiles; t++) {
            std::memcpy(wUgIl.data() + (size_t)(2 * t)     * tileBytes, srcUg.data() + (size_t)t            * tileBytes, tileBytes);
            std::memcpy(wUgIl.data() + (size_t)(2 * t + 1) * tileBytes, srcUg.data() + (size_t)(nTiles + t) * tileBytes, tileBytes);
          }
          dst.w_ug = allocAndUpload(wUgIl, ownedDevicePtrs);
          dst.s_ug = allocAndUpload(sidecar->layers[(size_t)i].s_ug, ownedDevicePtrs);
          dst.alpha_ug = sidecar->layers[(size_t)i].g_ug / inv_gA_norm;
          usedSidecar = true;
        } else {
          float gW = packMatrixNvfp4RtnOnGpu(src.wUg, 2 * FFN_DIM, C_DIM, dst.w_ug, dst.s_ug, ownedDevicePtrs, stream, false, true);
          dst.alpha_ug = gW / inv_gA_norm;
        }
      } else {
        needUgMx8 = true; dst.alpha_ug = 1.0f;
        packMatrixMxfp8OnGpu(src.wUg, 2 * FFN_DIM, C_DIM, dst.w_ug, dst.s_ug, ownedDevicePtrs, stream);
      }

      // Pack DOWN
      if (qDn == ProjQuant::INT8) {
        packMatrixInt8OnGpu(src.wDown, C_DIM, FFN_DIM, dst.w_down, dst.s_down, ownedDevicePtrs, stream);
      } else if (qDn == ProjQuant::NVFP4) {
        needDnNv4 = true;
        if (hasValidSidecar) {
          dst.w_down = allocAndUpload(sidecar->layers[(size_t)i].w_dn, ownedDevicePtrs);
          dst.s_down = allocAndUpload(sidecar->layers[(size_t)i].s_dn, ownedDevicePtrs);
          dst.alpha_down = sidecar->layers[(size_t)i].g_dn / inv_gA_prod;
          usedSidecar = true;
        } else {
          float gW = packMatrixNvfp4RtnOnGpu(src.wDown, C_DIM, FFN_DIM, dst.w_down, dst.s_down, ownedDevicePtrs, stream);
          dst.alpha_down = gW / inv_gA_prod;
        }
      } else {
        needDnMx8 = true; dst.alpha_down = 1.0f;
        packMatrixMxfp8OnGpu(src.wDown, C_DIM, FFN_DIM, dst.w_down, dst.s_down, ownedDevicePtrs, stream);
      }
    }

    // Autotune only cuBLASLt plans actually used by this mode (non-zero dW defeats zero-compression!)
    void *dW = nullptr, *dSW = nullptr;
    FC_CHECK_CUDA(cudaMalloc(&dW, 4 * 1024 * 1024));
    FC_CHECK_CUDA(cudaMalloc(&dSW, 1 * 1024 * 1024));
    FC_CHECK_CUDA(cudaMemset(dW, 0x22, 4 * 1024 * 1024));
    FC_CHECK_CUDA(cudaMemset(dSW, 127, 1 * 1024 * 1024));

    try {
      headFp16 = true;
      auto prepare = [&](ChunkPlan& shape, TuneMode selection, const TimingCache& cache) {
        // v6.3: Full-rate FP16 Stem & Head on BOTH SM 8.9 (Ada) and SM 12.0 (Blackwell)!
        shape.plan_stem_fp16.init(gpuIdx, lt, ws, wsSize, shape.Mp, C_DIM, 256, CUDA_R_16F, CUDA_R_16F, d_scratch, d_w_stem, d_h_chunk, CUBLAS_COMPUTE_16F, selection, cache);
        half* d_tip = d_scratch;
        void* d_pgv_raw = reinterpret_cast<uint8_t*>(d_scratch) + (size_t)shape.Mp * 2048;
        shape.plan_head_fp32.init(gpuIdx, lt, ws, wsSize, shape.Mp, PGV, C_DIM, CUDA_R_16F, CUDA_R_16F, d_tip, d_w_pgv, d_pgv_raw, CUBLAS_COMPUTE_16F, selection, cache);

        if (needQkvMx8 && !shape.plan_qkv_mx8.initialized) shape.plan_qkv_mx8.init(gpuIdx, lt, ws, wsSize, shape.Mp, 3 * C_DIM,   C_DIM,   false, 0.0f, d_qbuf, dW, d_sbuf, dSW, d_scratch, selection, cache);
        if (needQkvNv4 && !shape.plan_qkv_nv4.initialized) shape.plan_qkv_nv4.init(gpuIdx, lt, ws, wsSize, shape.Mp, 3 * C_DIM,   C_DIM,   true,  0.0f, d_qbuf, dW, d_sbuf, dSW, d_scratch, selection, cache);
        if (needOutMx8 && !shape.plan_out_mx8.initialized) shape.plan_out_mx8.init(gpuIdx, lt, ws, wsSize, shape.Mp, C_DIM,       C_DIM,   false, 1.0f, d_qbuf, dW, d_sbuf, dSW, d_h_chunk, selection, cache);
        if (needUgMx8  && !shape.plan_ug_mx8.initialized)  shape.plan_ug_mx8.init (gpuIdx, lt, ws, wsSize, shape.Mp, 2 * FFN_DIM, C_DIM,   false, 0.0f, d_qbuf, dW, d_sbuf, dSW, d_scratch, selection, cache);
        if (needDnMx8  && !shape.plan_dn_mx8.initialized)  shape.plan_dn_mx8.init (gpuIdx, lt, ws, wsSize, shape.Mp, C_DIM,       FFN_DIM, false, 1.0f, d_qbuf, dW, d_sbuf, dSW, d_h_chunk, selection, cache);
        if (needDnNv4  && !shape.plan_dn_nv4.initialized)  shape.plan_dn_nv4.init (gpuIdx, lt, ws, wsSize, shape.Mp, C_DIM,       FFN_DIM, true,  1.0f, d_qbuf, dW, d_sbuf, dSW, d_h_chunk, selection, cache);
      };
      prepare(*this, policy, disk);

      // The tuned trunk works at every row count. Prepare the smaller Lt
      // descriptors with deterministic heuristics at startup, without
      // benchmarking each possible tail or writing new cache files.
      tails.resize(microB);
      TimingCache preset;
      preset.deviceKey = disk.deviceKey;
      for (int b = 1; b < microB; ++b) {
        tails[b].setSize(b, S);
        prepare(tails[b], TuneMode::Preset, preset);
      }
      // Bound executable graph memory even for large benchmark thread sweeps.
      if (useCudaGraphs) partialGraphs.resize(std::min(totalB, 64));
    } catch (...) {
      cudaFree(dW);
      cudaFree(dSW);
      throw;
    }
    FC_CHECK_CUDA(cudaFree(dW));
    FC_CHECK_CUDA(cudaFree(dSW));

    // Re-seed synthetic buffers before Attn + INT8 autotune (in case cuBLASLt plans overwrote d_h_chunk/d_scratch)
    FC_CHECK_CUDA(cudaMemsetAsync(d_h_chunk, 0x30, (size_t)M * (size_t)C_DIM * sizeof(half), stream));
    FC_CHECK_CUDA(cudaMemsetAsync(d_scratch, 0x30, (size_t)M * 2048 * sizeof(half), stream));
    FC_CHECK_CUDA(cudaMemsetAsync(d_qbuf,    0x15, (size_t)M * (size_t)std::max(C_DIM * 2, FFN_DIM), stream));
    FC_CHECK_CUDA(cudaStreamSynchronize(stream));
    if (!packedTrunk) {
      std::lock_guard<std::mutex> guard(plans->legacyMutex);
      auto saved = disk.read("legacy", {
        boardLen == 19 ? 15 : useFp8Attn ? 4 : 14, boardLen == 19 ? 15 : useFp8Attn ? 4 : 14,
        12,12,12,4, C_DIM == 256 ? 8 : 7, M >= 6000 ? 3 : 6,
        C_DIM == 384 ? 7 : 8, C_DIM == 384 ? 4 : 3, 3,3,3,2,3,2,2
      });
      if (!saved.empty()) {
        attnVariant = saved[0]; attnGrpVariant = saved[1];
        i8QkvVar = saved[2]; i8OutVar = saved[3]; i8DnVar = saved[4]; i8DualVar = saved[5];
        i8OutGrpVar = saved[6]; i8DualGrpVar = saved[7]; i8DnGrpVar = saved[8];
        i8DnGrp128Var = saved[9]; i8DualBlkVar = saved[10];
        i8OutRmsVar = saved[11]; i8DnRmsVar = saved[12];
        useAttnOutGrp32 = saved[13]; ffnInt8Mode = saved[14];
        useFusedOutRms = saved[15]; useFusedDnRms = saved[16];
      }
      if (saved.empty() && model.tuning.enabled()) {
        autotuneAttn();
        autotuneInt8Kernels();
        disk.save("legacy", {attnVariant,attnGrpVariant,i8QkvVar,i8OutVar,i8DnVar,i8DualVar,
          i8OutGrpVar,i8DualGrpVar,i8DnGrpVar,i8DnGrp128Var,i8DualBlkVar,i8OutRmsVar,
          i8DnRmsVar,useAttnOutGrp32,ffnInt8Mode,useFusedOutRms,useFusedDnRms});
      } else {
        prepareAttnAttrs(layers[0].out_q == ProjQuant::INT8 ? (useAttnOutGrp32 ? 2 : 1) : 0);
        if (C_DIM == 256) prepareLegacyAttrs<256,768>(hasModelClip);
        else prepareLegacyAttrs<384,1024>(hasModelClip);
      }
    }
    for (int i = 0; !packedTrunk && i < nLayers; i++) {
      if (layers[(size_t)i].ug_q == ProjQuant::NVFP4) {
        const bool outNv4 = (layers[(size_t)i].down_q == ProjQuant::NVFP4);
        if (C_DIM == 256) prepareDualFfnNvfp4V2Attrs<256,  768>(hasModelClip, outNv4);
        else              prepareDualFfnNvfp4V2Attrs<384, 1024>(hasModelClip, outNv4);
        break;
      }
    }

    if (const char* envV = std::getenv("KATAGO_FASTCUDA_VERBOSE")) {
      if (envV[0] == '1') {
        std::fprintf(stderr,
          "[FC_AUTOTUNE] enabled=%d gpu=%d board=%dx%d B=%d microB=%d C=%d mode=%s hyb=(%d,%d) attn=%d g32=%d(v=%d,fRms=%d:%d) ffnM=%d(du=%d,dn=%d,d128=%d,fRms=%d:%d) i8Qkv=%d i8DualBlk=%d\n",
          (int)model.tuning.enabled(), gpuIdx, boardLen, boardLen, totalB, microB, C_DIM, modeToString(mode),
          (int)sm120UseInt8Out, (int)sm120UseInt8Ffn, attnVariant,
          (int)useAttnOutGrp32, i8OutGrpVar, (int)useFusedOutRms, i8OutRmsVar,
          ffnInt8Mode, i8DualGrpVar, i8DnGrpVar, i8DnGrp128Var, (int)useFusedDnRms, i8DnRmsVar,
          i8QkvVar, i8DualBlkVar);
      }
    }

    // Re-zero scratch/qbuf/scales after autotune so padding rows [M, Mp_alloc) are strictly zero before graph capture
    FC_CHECK_CUDA(cudaMemsetAsync(d_h_chunk,   0, (size_t)Mp_alloc * (size_t)C_DIM * sizeof(half), stream));
    FC_CHECK_CUDA(cudaMemsetAsync(d_scratch,   0, (size_t)Mp_alloc * 2048 * sizeof(half), stream));
    FC_CHECK_CUDA(cudaMemsetAsync(d_qbuf,      0, (size_t)Mp_alloc * (size_t)std::max(C_DIM * 2, FFN_DIM), stream));
    FC_CHECK_CUDA(cudaMemsetAsync(d_row_scale, 0, (size_t)Mp_alloc * sizeof(float), stream));
    FC_CHECK_CUDA(cudaMemsetAsync(d_grp_scale, 0, grpScaleElts * sizeof(float), stream));

    // Warmup once outside capture, then capture ENTIRE network into ONE single CUDA Graph!
    for (int c = 0; c < nChunks; c++) enqueueChunk(c * microB, stream);
    FC_CHECK_CUDA(cudaStreamSynchronize(stream));

    if (!useCudaGraphs) return;
    FC_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int c = 0; c < nChunks; c++) enqueueChunk(c * microB, stream);
    FC_CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    FC_CHECK_CUDA(cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));

    // When nChunks >= 2, also capture per-chunk CUDA graphs so FullIO pipelines Chunk c+1 pack+H2D behind Chunk c compute!
    if (nChunks >= 2) {
      chunkGraphs.resize((size_t)nChunks, nullptr);
      chunkGraphExecs.resize((size_t)nChunks, nullptr);
      for (int c = 0; c < nChunks; c++) {
        FC_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        enqueueChunk(c * microB, stream);
        FC_CHECK_CUDA(cudaStreamEndCapture(stream, &chunkGraphs[(size_t)c]));
        FC_CHECK_CUDA(cudaGraphInstantiate(&chunkGraphExecs[(size_t)c], chunkGraphs[(size_t)c], nullptr, nullptr, 0));
      }
    }

    FC_CHECK_CUDA(cudaGraphLaunch(graphExec, stream));
    FC_CHECK_CUDA(cudaStreamSynchronize(stream));
  }

  void launchChunk(int c) {
    if (useCudaGraphs)
      FC_CHECK_CUDA(cudaGraphLaunch(chunkGraphExecs[c], stream));
    else
      enqueueChunk(c * microB, stream);
  }

  cudaGraphExec_t prepareTail(int offset, int rows) {
    // Use the tail's geometry throughout the stem, packed or legacy trunk,
    // and heads. Restore the full shape even if CUDA rejects the capture.
    struct ScopedShape {
      ChunkPlan& current;
      ChunkPlan& tail;
      ScopedShape(ChunkPlan& a, ChunkPlan& b) : current(a), tail(b) { std::swap(current, tail); }
      ~ScopedShape() { std::swap(current, tail); }
    } scope(*this, tails[rows]);
    if (!useCudaGraphs) {
      enqueueChunk(offset, stream);
      return nullptr;
    }
    cudaGraph_t g = nullptr;
    cudaGraphExec_t exec = nullptr;
    FC_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
      enqueueChunk(offset, stream);
    } catch (...) {
      (void)cudaStreamEndCapture(stream, &g);
      if (g) (void)cudaGraphDestroy(g);
      throw;
    }
    FC_CHECK_CUDA(cudaStreamEndCapture(stream, &g));
    const auto status = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
    (void)cudaGraphDestroy(g);
    FC_CHECK_CUDA(status);
    return exec;
  }

  void launch(int batch) {
    if (batch <= 0 || batch > totalB)
      throw std::invalid_argument("FastCUDA: invalid batch size");
    if (useCudaGraphs && batch == totalB) {
      FC_CHECK_CUDA(cudaGraphLaunch(graphExec, stream));
      return;
    }
    // Reuse complete chunks at their original I/O offsets. A partial
    // graph is keyed by the whole batch, since its offset matters too.
    const int full = batch / microB;
    const int rows = batch % microB;
    for (int c = 0; c < full; ++c)
      launchChunk(c);
    if (rows == 0) return;
    if (!useCudaGraphs) {
      prepareTail(full * microB, rows);
      return;
    }
    auto& entry = partialGraphs[batch % partialGraphs.size()];
    if (entry.batch != batch) {
      if (entry.exec) FC_CHECK_CUDA(cudaGraphExecDestroy(entry.exec));
      entry = {};
      entry.exec = prepareTail(full * microB, rows);
      entry.batch = batch;
    }
    FC_CHECK_CUDA(cudaGraphLaunch(entry.exec, stream));
  }

  void destroy() noexcept {
    for (auto& entry : partialGraphs)
      if (entry.exec) (void)cudaGraphExecDestroy(entry.exec);
    partialGraphs.clear();
    for (auto& ge : chunkGraphExecs)        { if (ge) (void)cudaGraphExecDestroy(ge); ge = nullptr; }
    for (auto& g  : chunkGraphs)            { if (g)  (void)cudaGraphDestroy(g);      g  = nullptr; }
    for (auto& ev : h2dChunkEvents)         { if (ev) (void)cudaEventDestroy(ev);     ev = nullptr; }
    for (auto& ev : chunkComputeDoneEvents) { if (ev) (void)cudaEventDestroy(ev);     ev = nullptr; }
    for (auto& ev : chunkD2hDoneEvents)     { if (ev) (void)cudaEventDestroy(ev);     ev = nullptr; }
    chunkGraphExecs.clear(); chunkGraphs.clear();
    h2dChunkEvents.clear(); chunkComputeDoneEvents.clear(); chunkD2hDoneEvents.clear();
    if (graphExec) { (void)cudaGraphExecDestroy(graphExec); graphExec = nullptr; }
    if (graph)     { (void)cudaGraphDestroy(graph);         graph = nullptr; }
    packedTrunk.reset();
    for (auto& shape : tails) shape.release();
    release();
    for (void* p : ownedDevicePtrs) {
      if (p) (void)cudaFree(p);
    }
    ownedDevicePtrs.clear();
    if (d2hStream) { (void)cudaStreamDestroy(d2hStream); d2hStream = nullptr; }
    if (h2dStream) { (void)cudaStreamDestroy(h2dStream); h2dStream = nullptr; }
    if (stream) { (void)cudaStreamDestroy(stream); stream = nullptr; }
    if (lt)     { (void)cublasLtDestroy(lt);       lt = nullptr; }
  }

  ~FastCudaFullEngineImpl() { destroy(); }
};

// ============================================================================
// Public FastCudaFullEngine Wrapper
// ============================================================================

FastCudaFullEngine::FastCudaFullEngine() : impl(new FastCudaFullEngineImpl()) {}
FastCudaFullEngine::~FastCudaFullEngine() { delete impl; impl = nullptr; }

void FastCudaFullEngine::init(
  int gpuIdx, int boardLen, int batchSize, bool inputsUseNHWC, bool hasMask,
  FastCudaMode mode, const HostModelData& model,
  const std::vector<std::vector<float>>& ropeCosSinPerLayer,
  const QuantSidecarData* sidecar,
  int concurrentStreams
) {
  impl->init(gpuIdx, boardLen, batchSize, inputsUseNHWC, hasMask, mode, model, ropeCosSinPerLayer, sidecar, concurrentStreams);
}

void FastCudaFullEngine::uploadInputsAsync(
  int actualBatchSize, const float* hostSpatial, const float* hostGlobal
) {
  FC_CHECK_CUDA(cudaMemcpyAsync(
    impl->d_in_spatial, hostSpatial,
    (size_t)actualBatchSize * 22 * (size_t)impl->S * sizeof(float),
    cudaMemcpyHostToDevice, impl->stream));
  FC_CHECK_CUDA(cudaMemcpyAsync(
    impl->d_in_global, hostGlobal,
    (size_t)actualBatchSize * 39 * sizeof(float),
    cudaMemcpyHostToDevice, impl->stream));
}

void FastCudaFullEngine::uploadInputsSliceAsync(
  int bOff, int bCount, const float* hostSpatialSlice, const float* hostGlobalSlice
) {
  FC_CHECK_CUDA(cudaMemcpyAsync(
    impl->d_in_spatial + (size_t)bOff * 22 * (size_t)impl->S, hostSpatialSlice,
    (size_t)bCount * 22 * (size_t)impl->S * sizeof(float),
    cudaMemcpyHostToDevice, impl->stream));
  FC_CHECK_CUDA(cudaMemcpyAsync(
    impl->d_in_global + (size_t)bOff * 39, hostGlobalSlice,
    (size_t)bCount * 39 * sizeof(float),
    cudaMemcpyHostToDevice, impl->stream));
}

void FastCudaFullEngine::uploadGlobalAsync(int actualBatchSize, const float* hostGlobal) {
  FC_CHECK_CUDA(cudaMemcpyAsync(
    impl->d_in_global, hostGlobal,
    (size_t)actualBatchSize * 39 * sizeof(float),
    cudaMemcpyHostToDevice, impl->stream));
}

void FastCudaFullEngine::uploadSpatialSliceAsync(int bOff, int bCount, const float* hostSpatialSlice) {
  FC_CHECK_CUDA(cudaMemcpyAsync(
    impl->d_in_spatial + (size_t)bOff * 22 * (size_t)impl->S, hostSpatialSlice,
    (size_t)bCount * 22 * (size_t)impl->S * sizeof(float),
    cudaMemcpyHostToDevice, impl->stream));
}

void FastCudaFullEngine::uploadChunkAsync(int chunkIdx, const float* hostSpatialChunk, const float* hostGlobalChunk) {
  const int bOff = chunkIdx * impl->microB;
  const int bCount = impl->microB;
  cudaStream_t st = impl->h2dStream ? impl->h2dStream : impl->stream;
  FC_CHECK_CUDA(cudaMemcpyAsync(
    impl->d_in_global + (size_t)bOff * 39, hostGlobalChunk,
    (size_t)bCount * 39 * sizeof(float),
    cudaMemcpyHostToDevice, st));
  FC_CHECK_CUDA(cudaMemcpyAsync(
    impl->d_in_spatial + (size_t)bOff * 22 * (size_t)impl->S, hostSpatialChunk,
    (size_t)bCount * 22 * (size_t)impl->S * sizeof(float),
    cudaMemcpyHostToDevice, st));
  if (impl->h2dStream) {
    FC_CHECK_CUDA(cudaEventRecord(impl->h2dChunkEvents[(size_t)chunkIdx], impl->h2dStream));
  }
}

void FastCudaFullEngine::launchChunkGraphAsync(int chunkIdx) {
  if (impl->h2dStream) {
    FC_CHECK_CUDA(cudaStreamWaitEvent(impl->stream, impl->h2dChunkEvents[(size_t)chunkIdx], 0));
  }
  impl->launchChunk(chunkIdx);
  if (impl->d2hStream) {
    FC_CHECK_CUDA(cudaEventRecord(impl->chunkComputeDoneEvents[(size_t)chunkIdx], impl->stream));
  }
}

void FastCudaFullEngine::downloadChunkOutputsAsync(
  int chunkIdx,
  float* hostPolicy, float* hostValue, float* hostScoreValue, float* hostOwnership
) {
  const int bOff = chunkIdx * impl->microB;
  const int bCount = impl->microB;
  cudaStream_t st = impl->d2hStream ? impl->d2hStream : impl->stream;
  if (impl->d2hStream) {
    FC_CHECK_CUDA(cudaStreamWaitEvent(impl->d2hStream, impl->chunkComputeDoneEvents[(size_t)chunkIdx], 0));
  }
  const size_t polStride = (size_t)(impl->S + 1);
  const size_t valStride = (size_t)impl->numVal;
  const size_t svStride  = (size_t)impl->numScoreVal;
  const size_t ownStride = (size_t)impl->S;
  FC_CHECK_CUDA(cudaMemcpyAsync(hostPolicy + (size_t)bOff * polStride, impl->d_out_policy + (size_t)bOff * polStride, (size_t)bCount * polStride * sizeof(float), cudaMemcpyDeviceToHost, st));
  FC_CHECK_CUDA(cudaMemcpyAsync(hostValue + (size_t)bOff * valStride, impl->d_out_value + (size_t)bOff * valStride, (size_t)bCount * valStride * sizeof(float), cudaMemcpyDeviceToHost, st));
  FC_CHECK_CUDA(cudaMemcpyAsync(hostScoreValue + (size_t)bOff * svStride, impl->d_out_scoreValue + (size_t)bOff * svStride, (size_t)bCount * svStride * sizeof(float), cudaMemcpyDeviceToHost, st));
  FC_CHECK_CUDA(cudaMemcpyAsync(hostOwnership + (size_t)bOff * ownStride, impl->d_out_ownership + (size_t)bOff * ownStride, (size_t)bCount * ownStride * sizeof(float), cudaMemcpyDeviceToHost, st));
  if (impl->d2hStream) {
    FC_CHECK_CUDA(cudaEventRecord(impl->chunkD2hDoneEvents[(size_t)chunkIdx], impl->d2hStream));
  }
}

void FastCudaFullEngine::waitChunkD2h(int chunkIdx) {
  if (impl->d2hStream) {
    FC_CHECK_CUDA(cudaEventSynchronize(impl->chunkD2hDoneEvents[(size_t)chunkIdx]));
  } else {
    FC_CHECK_CUDA(cudaStreamSynchronize(impl->stream));
  }
}

void FastCudaFullEngine::launchGraphAsync(int actualBatchSize) {
  impl->launch(actualBatchSize);
}

void FastCudaFullEngine::poisonDeviceOutputsAsync(int actualBatchSize) {
  FC_CHECK_CUDA(cudaMemsetAsync(impl->d_out_policy, 0xFF, (size_t)actualBatchSize * (size_t)(impl->S + 1) * sizeof(float), impl->stream));
  FC_CHECK_CUDA(cudaMemsetAsync(impl->d_out_value, 0xFF, (size_t)actualBatchSize * impl->numVal * sizeof(float), impl->stream));
  FC_CHECK_CUDA(cudaMemsetAsync(impl->d_out_scoreValue, 0xFF, (size_t)actualBatchSize * impl->numScoreVal * sizeof(float), impl->stream));
  FC_CHECK_CUDA(cudaMemsetAsync(impl->d_out_ownership, 0xFF, (size_t)actualBatchSize * (size_t)impl->S * sizeof(float), impl->stream));
}

void FastCudaFullEngine::downloadOutputsAsync(
  int actualBatchSize,
  float* hostPolicy, float* hostValue, float* hostScoreValue, float* hostOwnership
) {
  FC_CHECK_CUDA(cudaMemcpyAsync(hostPolicy, impl->d_out_policy, (size_t)actualBatchSize * (size_t)(impl->S + 1) * sizeof(float), cudaMemcpyDeviceToHost, impl->stream));
  FC_CHECK_CUDA(cudaMemcpyAsync(hostValue, impl->d_out_value, (size_t)actualBatchSize * impl->numVal * sizeof(float), cudaMemcpyDeviceToHost, impl->stream));
  FC_CHECK_CUDA(cudaMemcpyAsync(hostScoreValue, impl->d_out_scoreValue, (size_t)actualBatchSize * impl->numScoreVal * sizeof(float), cudaMemcpyDeviceToHost, impl->stream));
  FC_CHECK_CUDA(cudaMemcpyAsync(hostOwnership, impl->d_out_ownership, (size_t)actualBatchSize * (size_t)impl->S * sizeof(float), cudaMemcpyDeviceToHost, impl->stream));
}

void FastCudaFullEngine::downloadOutputsBlobAsync(float* hostOutBlob, size_t totalBytes) {
  FC_CHECK_CUDA(cudaMemcpyAsync(hostOutBlob, impl->d_out_blob, totalBytes, cudaMemcpyDeviceToHost, impl->stream));
}

void FastCudaFullEngine::runFullIO(
  int actualBatchSize,
  const float* hostSpatial, const float* hostGlobal,
  float* hostPolicy, float* hostValue, float* hostScoreValue, float* hostOwnership
) {
  uploadInputsAsync(actualBatchSize, hostSpatial, hostGlobal);
  launchGraphAsync(actualBatchSize);
  downloadOutputsAsync(actualBatchSize, hostPolicy, hostValue, hostScoreValue, hostOwnership);
  synchronizeStream();
}

void FastCudaFullEngine::synchronizeStream() { FC_CHECK_CUDA(cudaStreamSynchronize(impl->stream)); }
cudaStream_t FastCudaFullEngine::getStream() const { return impl->stream; }
int FastCudaFullEngine::getMaxBatchSize() const { return impl->totalB; }
int FastCudaFullEngine::getNumChunks() const { return impl->nChunks; }
int FastCudaFullEngine::getMicroBatchSize() const { return impl->microB; }
size_t FastCudaFullEngine::getOutputBlobBytes() const { return impl->outBlobBytes; }
int FastCudaFullEngine::getAttnVariant() const { return impl->attnVariant; }
const char* FastCudaFullEngine::getAttnVariantName() const {
  if (impl->packedTrunk) return impl->packedTrunk->attentionName();
  static const char* kNames15[14] = {
    "QS1_W5", "QS1_W8", "QS1_W15", "QS2_W8", "QS2_W4",
    "QS1_W5_B128", "QS1_W8_B128", "QS2_W8_B128",
    "2Q_QS1_W8", "2Q_QS2_W4", "QS1_W8_B128_MB3",
    "QS1_W12_MB3", "QS1_W10_MB3", "QS1_W15_B128_MB2"
  };
  static const char* kNames19[15] = {
    "QS1_W8", "QS1_W12", "QS2_W6", "QS2_W4",
    "QS1_W8_B128", "QS1_W12_B128", "QS2_W6_B128", "QS2_W8_B128",
    "QS3_W8", "QS3_W8_B128",
    "QS2_W12_B64", "QS2_W12_B96_OVL", "QS1_W12_B96",
    "QS1_W23_B64_MB1", "QS1_W23_B96_MB1"
  };
  int v = impl->attnVariant;
  if (impl->boardLen == 19) {
    return (v >= 0 && v < 15) ? kNames19[v] : "UNKNOWN";
  }
  return (v >= 0 && v < 14) ? kNames15[v] : "UNKNOWN";
}
FastCudaMode FastCudaFullEngine::getMode() const { return impl->mode; }
bool FastCudaFullEngine::usesQuantSidecar() const { return impl->usedSidecar; }
bool FastCudaFullEngine::isMasked() const { return impl->hasMask; }

} // namespace fc
