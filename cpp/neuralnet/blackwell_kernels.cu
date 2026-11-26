#include "blackwell_engine.h"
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

namespace bw {

namespace {

void checkCuda(cudaError_t err, const char* file, int line) {
  if (err != cudaSuccess) {
    throw std::runtime_error(
      std::string("Blackwell CUDA error at ") + file + ":" + std::to_string(line) +
      ": " + cudaGetErrorString(err));
  }
}

void checkLt(cublasStatus_t st, const char* file, int line) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(
      std::string("Blackwell cuBLASLt error at ") + file + ":" + std::to_string(line) +
      ": status=" + std::to_string((int)st));
  }
}

#define BW_CHECK_CUDA(x) checkCuda((x), __FILE__, __LINE__)
#define BW_CHECK_LT(x) checkLt((x), __FILE__, __LINE__)

// ============================================================================
// Common Device Helpers (SM 12.0 Blackwell)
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
  return (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest);
}

__device__ __forceinline__ int8_t float_to_int8_sym(float x) {
  int v = __float2int_rn(fminf(fmaxf(x, -127.0f), 127.0f));
  return static_cast<int8_t>(v);
}

__device__ __forceinline__ uint32_t pack_s8x4(float a, float b, float c, float d) {
  uint32_t b0 = static_cast<uint8_t>(float_to_int8_sym(a));
  uint32_t b1 = static_cast<uint8_t>(float_to_int8_sym(b));
  uint32_t b2 = static_cast<uint8_t>(float_to_int8_sym(c));
  uint32_t b3 = static_cast<uint8_t>(float_to_int8_sym(d));
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void mma_f16_16816(uint32_t d[2], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
    "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
    : "+r"(d[0]), "+r"(d[1])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_fp8_f16_16832(uint32_t d[2], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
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

__device__ __forceinline__ void mma_nvfp4_16864(
  float d[4], const uint32_t a[4], const uint32_t b[2], uint32_t sa, uint32_t sb
) {
  asm volatile(
    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
      "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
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

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
  __half2 h = __float22half2_rn(make_float2(a, b));
  return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ int swz_off32(int row, int col_half) {
  int chunk = col_half >> 3;
  int swz_chunk = chunk ^ (row & 3);
  return (row << 5) | (swz_chunk << 3) | (col_half & 7);
}

__device__ __forceinline__ float apply_activation(float x, int act) {
  if (act == ACTIVATION_SILU) {
    return x / (1.0f + expf(-x));
  } else if (act == ACTIVATION_RELU) {
    return fmaxf(x, 0.0f);
  } else if (act == ACTIVATION_MISH) {
    if (x >= 20.0f) return x;
    float u = expf(x);
    float t = u * u + 2.0f * u;
    return x * (t / (t + 2.0f));
  } else if (act == ACTIVATION_MISH_SCALE8) {
    if (x >= 2.5f) return x;
    float u = expf(x * 8.0f);
    float t = u * u + 2.0f * u;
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
// Extracts channel 0 of spatialIn into per-token u8 mask, 8-word bitmask, and maskSum!
// ============================================================================
template<bool INPUT_NHWC>
__global__ void __launch_bounds__(256, 4)
extractMaskKernel(
  const float* __restrict__ spatialIn,
  uint8_t* __restrict__ maskU8,      // [Mp]
  uint32_t* __restrict__ maskBits,   // [microB * 8]
  float* __restrict__ maskSum,       // [microB]
  int bOff, int microB
) {
  const int bLoc = blockIdx.x;
  const int bGlobal = bOff + bLoc;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  bool valid = false;
  if (tid < 225) {
    float mv;
    if constexpr (INPUT_NHWC) {
      mv = spatialIn[((size_t)bGlobal * 225 + tid) * 22];
    } else {
      mv = spatialIn[((size_t)bGlobal * 22) * 225 + tid];
    }
    valid = (mv > 0.5f);
    maskU8[(size_t)bLoc * 225 + tid] = valid ? 1u : 0u;
  }
  uint32_t wbits = __ballot_sync(0xffffffff, valid);
  if (lane == 0) {
    maskBits[(size_t)bLoc * 8 + warp] = wbits;
  }

  __shared__ int s_cnt[8];
  if (lane == 0) s_cnt[warp] = __popc(wbits);
  __syncthreads();
  if (tid == 0) {
    int total = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3] +
                s_cnt[4] + s_cnt[5] + s_cnt[6] + s_cnt[7];
    maskSum[bLoc] = fmaxf((float)total, 1.0f);
  }
}

// ============================================================================
// Stem Kernel: Pack 3x3 Spatial Patch (198) + Global (39) + Zero (19) -> [Mp, 256] FP16
// When HAS_MASK == true, masked tokens pack all zeros -> 0 @ W_stem = 0!
// ============================================================================
template<bool INPUT_NHWC, bool HAS_MASK>
__global__ void __launch_bounds__(256, 4)
stemPackKernel(
  const float* __restrict__ spatialIn,
  const float* __restrict__ globalIn,
  const uint8_t* __restrict__ maskU8,
  half* __restrict__ stemX,
  int bOff, int microB, int Mp
) {
  const int row = blockIdx.x;
  const int k = threadIdx.x; // 0..255
  const int M = microB * 225;
  if (row >= Mp) return;

  float val = 0.0f;
  bool live = (row < M);
  if constexpr (HAS_MASK) {
    if (live && maskU8[row] == 0) live = false;
  }
  if (live) {
    const int bLoc = row / 225;
    const int xy = row - bLoc * 225;
    const int bGlobal = bOff + bLoc;
    if (k < 198) {
      const int y = xy / 15;
      const int x = xy - y * 15;
      const int patchIdx = k / 22;
      const int ic = k - patchIdx * 22;
      const int ky = patchIdx / 3;
      const int kx = patchIdx - ky * 3;
      const int ny = y + ky - 1;
      const int nx = x + kx - 1;
      if (ny >= 0 && ny < 15 && nx >= 0 && nx < 15) {
        const int nxy = ny * 15 + nx;
        if constexpr (INPUT_NHWC) {
          val = spatialIn[((size_t)bGlobal * 225 + nxy) * 22 + ic];
        } else {
          val = spatialIn[((size_t)bGlobal * 22 + ic) * 225 + nxy];
        }
      }
    } else if (k < 237) {
      val = globalIn[(size_t)bGlobal * 39 + (k - 198)];
    }
  }
  stemX[(size_t)row * 256 + k] = __float2half_rn(val);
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
      pack_s8x4(y0 * inv_s, y1 * inv_s, y2 * inv_s, y3 * inv_s);
    if (rtid == 0) rowScale[row] = sc;
  }
}

// Fast FP16 [Mp, K] -> INT8 [Mp, K] + rowScale [Mp] (used for ALL-INT8 mode after Attn / Dual-FFN)
template<int K_DIM>
__global__ void __launch_bounds__(256, 4)
fp16ToInt8RowQuantKernel(
  const half* __restrict__ X,
  int8_t* __restrict__ Y,
  float* __restrict__ rowScale,
  int M, int Mp
) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (row >= Mp) return;
  if (row >= M) {
    for (int k = tid * 4; k < K_DIM; k += 256 * 4) {
      *reinterpret_cast<uint32_t*>(Y + (size_t)row * K_DIM + k) = 0u;
    }
    if (tid == 0) rowScale[row] = 0.0f;
    return;
  }

  __shared__ float s_mx[8];
  const half* rowPtr = X + (size_t)row * K_DIM;
  float mx = 0.0f;
  for (int k = tid * 4; k < K_DIM; k += 256 * 4) {
    uint2 raw = *reinterpret_cast<const uint2*>(rowPtr + k);
    float2 a = __half22float2(*reinterpret_cast<half2*>(&raw.x));
    float2 b = __half22float2(*reinterpret_cast<half2*>(&raw.y));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
  }
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
  if ((tid & 31) == 0) s_mx[tid >> 5] = mx;
  __syncthreads();

  float rmx = fmaxf(fmaxf(fmaxf(s_mx[0], s_mx[1]), fmaxf(s_mx[2], s_mx[3])),
                    fmaxf(fmaxf(s_mx[4], s_mx[5]), fmaxf(s_mx[6], s_mx[7])));
  float sc = fmaxf(rmx, 1e-12f) * (1.0f / 127.0f);
  float inv_s = 1.0f / sc;
  if (tid == 0) rowScale[row] = sc;

  for (int k = tid * 4; k < K_DIM; k += 256 * 4) {
    uint2 raw = *reinterpret_cast<const uint2*>(rowPtr + k);
    float2 a = __half22float2(*reinterpret_cast<half2*>(&raw.x));
    float2 b = __half22float2(*reinterpret_cast<half2*>(&raw.y));
    *reinterpret_cast<uint32_t*>(Y + (size_t)row * K_DIM + k) =
      pack_s8x4(a.x * inv_s, a.y * inv_s, b.x * inv_s, b.y * inv_s);
  }
}

// ============================================================================
// Trunk Kernel 2A: MEGA-FUSED V3 FP16 Attention
// Templated over: H (8 or 12), USE_QKNORM, HAS_MASK, OUT_FP16 (false=MXFP8, true=FP16)
// ============================================================================
template<int H_DIM, bool USE_QKNORM, bool HAS_MASK, bool OUT_FP16, int Q_SPLITS, int NWARPS, int MIN_BLKS>
__global__ void __launch_bounds__(NWARPS * 32, MIN_BLKS)
megaFusedAttnV3Fp16Kernel(
  const half* __restrict__ QKV,
  const half* __restrict__ qGamma,
  const half* __restrict__ kGamma,
  const half2* __restrict__ ropeCosSin,
  const uint32_t* __restrict__ maskBits, // [microB * 8] when HAS_MASK
  uint8_t* __restrict__ O_mx,            // MXFP8 output [Mp, C] (when !OUT_FP16)
  uint8_t* __restrict__ O_swz,           // SWIZZLE_32_4_4 (when !OUT_FP16)
  half* __restrict__ O_fp16,             // FP16 output [Mp, C] (when OUT_FP16)
  float qEps, float kEps
) {
  constexpr int C_DIM = H_DIM * 32;
  constexpr int QKV_STRIDE = C_DIM * 3;
  constexpr int K_SB = C_DIM / 128;
  constexpr int S = 225;
  constexpr int BKV = 64;
  constexpr int NUM_TILES = 4;
  constexpr int S_PAD = 256;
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

  __shared__ __align__(16) half kSmem[S_PAD * D];
  __shared__ __align__(16) half vSmem[S_PAD * D];
  __shared__ uint32_t s_mBits[8];

  if constexpr (HAS_MASK) {
    if (tid < 8) s_mBits[tid] = maskBits[(size_t)b * 8 + tid];
  }

  const half* Qbase = QKV + (size_t)b * S * QKV_STRIDE + h * D;
  const half* Kbase = Qbase + C_DIM;
  const half* Vbase = Qbase + C_DIM * 2;

  #pragma unroll
  for (int i = tid; i < S * 4; i += NTHREADS) {
    int row = i >> 2;
    int chunk = i & 3;
    int d0 = chunk << 3;
    int swz = (row << 5) | ((chunk ^ (row & 3)) << 3);
    cp_async16(&kSmem[swz], Kbase + (size_t)row * QKV_STRIDE + d0);
    cp_async16(&vSmem[swz], Vbase + (size_t)row * QKV_STRIDE + d0);
  }
  for (int i = tid; i < (S_PAD - S) * 4; i += NTHREADS) {
    int row = S + (i >> 2);
    int chunk = i & 3;
    int swz = (row << 5) | ((chunk ^ (row & 3)) << 3);
    *reinterpret_cast<uint4*>(&kSmem[swz]) = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&vSmem[swz]) = make_uint4(0, 0, 0, 0);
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

  // In-place 4-lane (Optional KNorm) + Learned 2D RoPE on kSmem
  {
    float2 kg0 = make_float2(1.0f, 1.0f), kg1 = kg0, kg2_ = kg0, kg3 = kg0;
    if constexpr (USE_QKNORM) {
      const half2* kg2 = reinterpret_cast<const half2*>(kGamma);
      kg0  = __half22float2(kg2[q4]);
      kg1  = __half22float2(kg2[4 + q4]);
      kg2_ = __half22float2(kg2[8 + q4]);
      kg3  = __half22float2(kg2[12 + q4]);
    }
    constexpr int ROW_STEP = NTHREADS >> 2;
    const int row_grp = tid >> 2;
    for (int base = 0; base < S; base += ROW_STEP) {
      int row = base + row_grp;
      bool live = (row < S);
      int r_safe = live ? row : 0;
      int o0 = swz_off32(r_safe, q4 * 2);
      int o1 = swz_off32(r_safe, 8 + q4 * 2);
      int o2 = swz_off32(r_safe, 16 + q4 * 2);
      int o3 = swz_off32(r_safe, 24 + q4 * 2);
      float2 k0 = __half22float2(*reinterpret_cast<const half2*>(&kSmem[o0]));
      float2 k1 = __half22float2(*reinterpret_cast<const half2*>(&kSmem[o1]));
      float2 k2 = __half22float2(*reinterpret_cast<const half2*>(&kSmem[o2]));
      float2 k3 = __half22float2(*reinterpret_cast<const half2*>(&kSmem[o3]));
      float rstd = 1.0f;
      if constexpr (USE_QKNORM) {
        float ss = k0.x*k0.x + k0.y*k0.y + k1.x*k1.x + k1.y*k1.y +
                   k2.x*k2.x + k2.y*k2.y + k3.x*k3.x + k3.y*k3.y;
        ss += __shfl_xor_sync(0xffffffff, ss, 1);
        ss += __shfl_xor_sync(0xffffffff, ss, 2);
        rstd = rsqrtf(ss * (1.0f / 32.0f) + kEps);
      }
      if (live) {
        const half2* rcs = ropeCosSin + (row * H_DIM + h) * 16;
        auto apply_kr = [&](float2 v, float2 g, half2 cs_h) -> uint32_t {
          float a = USE_QKNORM ? (v.x * rstd * g.x) : v.x;
          float b_ = USE_QKNORM ? (v.y * rstd * g.y) : v.y;
          float2 cs = __half22float2(cs_h);
          return pack_h2(a * cs.x - b_ * cs.y, a * cs.y + b_ * cs.x);
        };
        *reinterpret_cast<uint32_t*>(&kSmem[o0]) = apply_kr(k0, kg0,  rcs[q4]);
        *reinterpret_cast<uint32_t*>(&kSmem[o1]) = apply_kr(k1, kg1,  rcs[4 + q4]);
        *reinterpret_cast<uint32_t*>(&kSmem[o2]) = apply_kr(k2, kg2_, rcs[8 + q4]);
        *reinterpret_cast<uint32_t*>(&kSmem[o3]) = apply_kr(k3, kg3,  rcs[12 + q4]);
      }
    }
  }
  __syncthreads();

  const float scaleLog2 = 0.17677669529663687f * 1.4426950408889634f;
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
          if constexpr (OUT_FP16) {
            half* dst = O_fp16 + (size_t)global_row * C_DIM + h * 32;
            #pragma unroll
            for (int nt = 0; nt < 4; nt++)
              *reinterpret_cast<uint32_t*>(dst + nt * 8 + q4 * 2) = 0u;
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

    uint32_t qA[2][4];
    {
      float2 qg0 = make_float2(1.0f, 1.0f), qg1 = qg0, qg2_ = qg0, qg3 = qg0;
      if constexpr (USE_QKNORM) {
        const half2* qg2 = reinterpret_cast<const half2*>(qGamma);
        qg0  = __half22float2(qg2[q4]);
        qg1  = __half22float2(qg2[4 + q4]);
        qg2_ = __half22float2(qg2[8 + q4]);
        qg3  = __half22float2(qg2[12 + q4]);
      }
      const int r0 = qRowStart + gr;
      const int r1 = r0 + 8;
      const int d0 = q4 * 2;
      const bool v0 = (r0 < S), v1 = (r1 < S);
      const half* p0 = Qbase + (size_t)(v0 ? r0 : 0) * QKV_STRIDE;
      const half* p1 = Qbase + (size_t)(v1 ? r1 : 0) * QKV_STRIDE;
      uint32_t u00 = v0 ? *reinterpret_cast<const uint32_t*>(p0 + d0)      : 0u;
      uint32_t u01 = v0 ? *reinterpret_cast<const uint32_t*>(p0 + d0 + 8)  : 0u;
      uint32_t u02 = v0 ? *reinterpret_cast<const uint32_t*>(p0 + d0 + 16) : 0u;
      uint32_t u03 = v0 ? *reinterpret_cast<const uint32_t*>(p0 + d0 + 24) : 0u;
      uint32_t u10 = v1 ? *reinterpret_cast<const uint32_t*>(p1 + d0)      : 0u;
      uint32_t u11 = v1 ? *reinterpret_cast<const uint32_t*>(p1 + d0 + 8)  : 0u;
      uint32_t u12 = v1 ? *reinterpret_cast<const uint32_t*>(p1 + d0 + 16) : 0u;
      uint32_t u13 = v1 ? *reinterpret_cast<const uint32_t*>(p1 + d0 + 24) : 0u;

      float2 f00 = __half22float2(*reinterpret_cast<half2*>(&u00));
      float2 f01 = __half22float2(*reinterpret_cast<half2*>(&u01));
      float2 f02 = __half22float2(*reinterpret_cast<half2*>(&u02));
      float2 f03 = __half22float2(*reinterpret_cast<half2*>(&u03));
      float2 f10 = __half22float2(*reinterpret_cast<half2*>(&u10));
      float2 f11 = __half22float2(*reinterpret_cast<half2*>(&u11));
      float2 f12 = __half22float2(*reinterpret_cast<half2*>(&u12));
      float2 f13 = __half22float2(*reinterpret_cast<half2*>(&u13));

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

      auto apply_qr = [](float2 v, float rstd, float2 g, half2 cs_h) -> uint32_t {
        float a = USE_QKNORM ? (v.x * rstd * g.x) : v.x;
        float b_ = USE_QKNORM ? (v.y * rstd * g.y) : v.y;
        float2 cs = __half22float2(cs_h);
        return pack_h2(a * cs.x - b_ * cs.y, a * cs.y + b_ * cs.x);
      };
      if (v0) {
        const half2* rcs0 = ropeCosSin + (r0 * H_DIM + h) * 16;
        qA[0][0] = apply_qr(f00, rstd0, qg0,  rcs0[q4]);
        qA[0][2] = apply_qr(f01, rstd0, qg1,  rcs0[4 + q4]);
        qA[1][0] = apply_qr(f02, rstd0, qg2_, rcs0[8 + q4]);
        qA[1][2] = apply_qr(f03, rstd0, qg3,  rcs0[12 + q4]);
      } else {
        qA[0][0] = qA[0][2] = qA[1][0] = qA[1][2] = 0u;
      }
      if (v1) {
        const half2* rcs1 = ropeCosSin + (r1 * H_DIM + h) * 16;
        qA[0][1] = apply_qr(f10, rstd1, qg0,  rcs1[q4]);
        qA[0][3] = apply_qr(f11, rstd1, qg1,  rcs1[4 + q4]);
        qA[1][1] = apply_qr(f12, rstd1, qg2_, rcs1[8 + q4]);
        qA[1][3] = apply_qr(f13, rstd1, qg3,  rcs1[12 + q4]);
      } else {
        qA[0][1] = qA[0][3] = qA[1][1] = qA[1][3] = 0u;
      }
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
      for (int nt = 0; nt < NT; nt++) { sH[nt][0] = 0u; sH[nt][1] = 0u; }

      #pragma unroll
      for (int kt = 0; kt < 2; kt++) {
        #pragma unroll
        for (int ntp = 0; ntp < NT / 2; ntp++) {
          uint32_t b_frag[4];
          int kr = kvOff + ntp * 16 + ((lane >> 4) & 1) * 8 + (lane & 7);
          int kc = kt * 16 + ((lane >> 3) & 1) * 8;
          ldmatrix_x4(b_frag[0], b_frag[1], b_frag[2], b_frag[3], &kSmem[swz_off32(kr, kc)]);
          mma_f16_16816(sH[2 * ntp], qA[kt], b_frag);
          mma_f16_16816(sH[2 * ntp + 1], qA[kt], b_frag + 2);
        }
      }

      __half2 hmax0 = __float2half2_rn(-65504.0f);
      __half2 hmax1 = __float2half2_rn(-65504.0f);
      if constexpr (HAS_MASK) {
        if ((mLo & mHi) != 0xFFFFFFFFu) {
          #pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            uint32_t w = (nt < 4) ? mLo : mHi;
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
        if (tile < NUM_TILES - 1) {
          #pragma unroll
          for (int nt = 0; nt < NT; nt++) {
            hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&sH[nt][0]));
            hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&sH[nt][1]));
          }
        } else {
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
        }
      }
      float2 hm0f = __half22float2(hmax0);
      float2 hm1f = __half22float2(hmax1);
      float m0 = fmaxf(hm0f.x, hm0f.y) * scaleLog2;
      float m1 = fmaxf(hm1f.x, hm1f.y) * scaleLog2;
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
      for (int c = 0; c < NT / 4; c++) {
        uint32_t pA[2][4];
        #pragma unroll
        for (int sub = 0; sub < 2; sub++) {
          int kt2 = 2 * c + sub;
          float2 f00 = __half22float2(*reinterpret_cast<__half2*>(&sH[2*kt2][0]));
          float2 f01 = __half22float2(*reinterpret_cast<__half2*>(&sH[2*kt2][1]));
          float2 f10 = __half22float2(*reinterpret_cast<__half2*>(&sH[2*kt2+1][0]));
          float2 f11 = __half22float2(*reinterpret_cast<__half2*>(&sH[2*kt2+1][1]));
          // Masked lanes hold -65504.0f -> fmaf(-65504, scaleLog2, -newMax) < -16000 -> ex2 = 0.0f!
          float p00 = fast_exp2(fmaf(f00.x, scaleLog2, -newMax0));
          float p01 = fast_exp2(fmaf(f00.y, scaleLog2, -newMax0));
          float p02 = fast_exp2(fmaf(f01.x, scaleLog2, -newMax1));
          float p03 = fast_exp2(fmaf(f01.y, scaleLog2, -newMax1));
          float p10 = fast_exp2(fmaf(f10.x, scaleLog2, -newMax0));
          float p11 = fast_exp2(fmaf(f10.y, scaleLog2, -newMax0));
          float p12 = fast_exp2(fmaf(f11.x, scaleLog2, -newMax1));
          float p13 = fast_exp2(fmaf(f11.y, scaleLog2, -newMax1));
          sum0 += (p00 + p01) + (p10 + p11);
          sum1 += (p02 + p03) + (p12 + p13);
          pA[sub][0] = pack_h2(p00, p01);
          pA[sub][1] = pack_h2(p02, p03);
          pA[sub][2] = pack_h2(p10, p11);
          pA[sub][3] = pack_h2(p12, p13);
        }
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          uint32_t b_frag[4];
          int vr = kvOff + c * 32 + lane;
          ldmatrix_x4_trans(b_frag[0], b_frag[1], b_frag[2], b_frag[3], &vSmem[swz_off32(vr, nt * 8)]);
          mma_f16_16816(oAccH[nt], pA[0], b_frag);
          mma_f16_16816(oAccH[nt], pA[1], b_frag + 2);
        }
      }
      sum0 += __shfl_xor_sync(0xffffffff, sum0, 1);
      sum0 += __shfl_xor_sync(0xffffffff, sum0, 2);
      sum1 += __shfl_xor_sync(0xffffffff, sum1, 1);
      sum1 += __shfl_xor_sync(0xffffffff, sum1, 2);
      rowSum0 += sum0; rowSum1 += sum1;
    }

    float inv0 = (rowSum0 > 0.0f) ? (1.0f / rowSum0) : 0.0f;
    float inv1 = (rowSum1 > 0.0f) ? (1.0f / rowSum1) : 0.0f;
    int r0 = qRowStart + gr;
    int r1 = r0 + 8;

    auto write_row = [&](int r, float inv, int halfIdx) {
      if (r >= S) return;
      bool live = is_valid_pos(r);
      int global_row = b * S + r;
      if constexpr (OUT_FP16) {
        half* dst = O_fp16 + (size_t)global_row * C_DIM + h * 32;
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          int d0 = nt * 8 + q4 * 2;
          float2 v = __half22float2(*reinterpret_cast<__half2*>(&oAccH[nt][halfIdx]));
          *reinterpret_cast<uint32_t*>(dst + d0) = live ? pack_h2(v.x * inv, v.y * inv) : 0u;
        }
      } else {
        float o[8];
        float amax = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          float2 v = __half22float2(*reinterpret_cast<__half2*>(&oAccH[nt][halfIdx]));
          o[2*nt]   = live ? (v.x * inv) : 0.0f;
          o[2*nt+1] = live ? (v.y * inv) : 0.0f;
          amax = fmaxf(amax, fmaxf(fabsf(o[2*nt]), fabsf(o[2*nt+1])));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        float inv_s = 0.0f;
        uint8_t e8 = live ? amax_to_e8m0(amax, inv_s) : 0;
        uint8_t* dst = O_mx + (size_t)global_row * C_DIM + h * 32;
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          int d0 = nt * 8 + q4 * 2;
          *reinterpret_cast<uint16_t*>(dst + d0) = live ? float2_to_fp8x2(o[2*nt] * inv_s, o[2*nt+1] * inv_s) : 0;
        }
        if (q4 == 0) O_swz[swz_scale_off(global_row, h, K_SB)] = e8;
      }
    };
    write_row(r0, inv0, 0);
    write_row(r1, inv1, 1);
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
        const half2* rcs = ropeCosSin + (row * H_DIM + h) * 16;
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
      const half2* rcs0 = ropeCosSin + ((v0 ? r0 : 0) * H_DIM + h) * 16;
      const half2* rcs1 = ropeCosSin + ((v1 ? r1 : 0) * H_DIM + h) * 16;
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
// Trunk Kernel 3A: SM 12.0 FUSED INT8 GEMM (QKV / OUT+Res / DOWN+Res, ZERO CALIB!)
// ============================================================================
template<int K_DIM, bool ADD_RES>
__global__ void __launch_bounds__(256, 2)
fusedInt8GemmKernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA,
  const int8_t* __restrict__ W,
  const float*  __restrict__ sW,
  half* __restrict__ D,
  int M, int N
) {
  __shared__ __align__(16) union {
    struct {
      int8_t a[2][128 * 64];
      int8_t w[2][128 * 64];
    } main;
    half ep[128 * 128];
  } smem;
  __shared__ float s_sW[128];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int q4 = lane & 3;
  const int wm = warp >> 1;
  const int wn = warp & 1;

  const int mBase = blockIdx.x * 128;
  const int nBase = blockIdx.y * 128;

  if (tid < 128) s_sW[tid] = sW[nBase + tid];

  auto load_stage = [&](int stage, int kStage) {
    const int kOff = kStage * 64;
    #pragma unroll
    for (int i = 0; i < 2; i++) {
      int idx = tid + i * 256;
      int r = idx >> 2, c = idx & 3;
      int swz = (r << 6) | ((c ^ (r & 3)) << 4);
      cp_async16(&smem.main.a[stage][swz], A + (size_t)(mBase + r) * K_DIM + kOff + (c << 4));
      cp_async16(&smem.main.w[stage][swz], W + (size_t)(nBase + r) * K_DIM + kOff + (c << 4));
    }
    asm volatile("cp.async.commit_group;\n");
  };

  int32_t acc[2][8][4];
  #pragma unroll
  for (int mr = 0; mr < 2; mr++)
    #pragma unroll
    for (int nt = 0; nt < 8; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) acc[mr][nt][k] = 0;

  constexpr int K_STAGES = K_DIM / 64;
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

    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      uint32_t aFrag[2][4];
      #pragma unroll
      for (int mr = 0; mr < 2; mr++) {
        int ar = wm * 32 + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
        int ac = kk * 2 + (lane >> 4);
        int aswz = (ar << 6) | ((ac ^ (ar & 3)) << 4);
        ldmatrix_x4(aFrag[mr][0], aFrag[mr][1], aFrag[mr][2], aFrag[mr][3], &smem.main.a[cur][aswz]);
      }
      #pragma unroll
      for (int ntp = 0; ntp < 4; ntp++) {
        int br = wn * 64 + (2 * ntp + (lane >> 4)) * 8 + (lane & 7);
        int bc = kk * 2 + ((lane >> 3) & 1);
        int bswz = (br << 6) | ((bc ^ (br & 3)) << 4);
        uint32_t b0[2], b1[2];
        ldmatrix_x4(b0[0], b0[1], b1[0], b1[1], &smem.main.w[cur][bswz]);
        mma_s8_16832(acc[0][2 * ntp],     aFrag[0], b0);
        mma_s8_16832(acc[1][2 * ntp],     aFrag[1], b0);
        mma_s8_16832(acc[0][2 * ntp + 1], aFrag[0], b1);
        mma_s8_16832(acc[1][2 * ntp + 1], aFrag[1], b1);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      int local_r = wm * 32 + mr * 16 + hr * 8 + gr;
      int global_r = mBase + local_r;
      float sa = (global_r < M) ? sA[global_r] : 0.0f;
      half* epRow = &smem.ep[local_r * 128 + wn * 64];
      #pragma unroll
      for (int nt = 0; nt < 8; nt++) {
        int c0 = nt * 8 + q4 * 2;
        float v0 = (float)acc[mr][nt][hr * 2]     * sa * s_sW[wn * 64 + c0];
        float v1 = (float)acc[mr][nt][hr * 2 + 1] * sa * s_sW[wn * 64 + c0 + 1];
        *reinterpret_cast<half2*>(epRow + c0) = __floats2half2_rn(v0, v1);
      }
    }
  }
  __syncthreads();

  #pragma unroll
  for (int i = 0; i < 8; i++) {
    int idx = tid + i * 256;
    int r = idx >> 4;
    int c8 = idx & 15;
    int gr_out = mBase + r;
    if (gr_out < M) {
      uint4 val = *reinterpret_cast<const uint4*>(&smem.ep[r * 128 + c8 * 8]);
      half* dst = D + (size_t)gr_out * N + nBase + c8 * 8;
      if constexpr (ADD_RES) {
        uint4 cur = *reinterpret_cast<const uint4*>(dst);
        half2* vh = reinterpret_cast<half2*>(&val);
        const half2* ch = reinterpret_cast<const half2*>(&cur);
        #pragma unroll
        for (int k = 0; k < 4; k++) vh[k] = __hadd2(ch[k], vh[k]);
      }
      *reinterpret_cast<uint4*>(dst) = val;
    }
  }
}

// ============================================================================
// Trunk Kernel 3B: SM 12.0 FUSED DUAL-FFN INT8 (UP+GATE + SwiGLU -> MXFP8 or FP16!)
// ============================================================================
template<int C_DIM, int FFN_DIM, bool OUT_FP16>
__global__ void __launch_bounds__(256, 2)
fusedDualFfnInt8Kernel(
  const int8_t* __restrict__ A,
  const float*  __restrict__ sA,
  const int8_t* __restrict__ W_ug,
  const float*  __restrict__ sW_ug,
  uint8_t* __restrict__ P_mx,
  uint8_t* __restrict__ P_swz,
  half* __restrict__ P_fp16,
  int M, float clip
) {
  __shared__ __align__(16) int8_t sA_sm[2][128 * 64];
  __shared__ __align__(16) int8_t sWu_sm[2][64 * 64];
  __shared__ __align__(16) int8_t sWg_sm[2][64 * 64];
  __shared__ float s_sWu[64];
  __shared__ float s_sWg[64];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int q4 = lane & 3;
  const int wm = warp >> 1;
  const int wn = warp & 1;

  const int mBase = blockIdx.x * 128;
  const int nBase = blockIdx.y * 64;
  const int8_t* W_up = W_ug;
  const int8_t* W_gt = W_ug + (size_t)FFN_DIM * C_DIM;

  if (tid < 64) {
    s_sWu[tid] = sW_ug[nBase + tid];
    s_sWg[tid] = sW_ug[FFN_DIM + nBase + tid];
  }

  auto load_stage = [&](int stage, int kStage) {
    const int kOff = kStage * 64;
    #pragma unroll
    for (int i = 0; i < 2; i++) {
      int idx = tid + i * 256;
      int r = idx >> 2, c = idx & 3;
      int swz = (r << 6) | ((c ^ (r & 3)) << 4);
      cp_async16(&sA_sm[stage][swz], A + (size_t)(mBase + r) * C_DIM + kOff + (c << 4));
    }
    {
      int r = tid >> 2, c = tid & 3;
      int swz = (r << 6) | ((c ^ (r & 3)) << 4);
      cp_async16(&sWu_sm[stage][swz], W_up + (size_t)(nBase + r) * C_DIM + kOff + (c << 4));
      cp_async16(&sWg_sm[stage][swz], W_gt + (size_t)(nBase + r) * C_DIM + kOff + (c << 4));
    }
    asm volatile("cp.async.commit_group;\n");
  };

  int32_t accU[2][4][4], accG[2][4][4];
  #pragma unroll
  for (int mr = 0; mr < 2; mr++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) { accU[mr][nt][k] = 0; accG[mr][nt][k] = 0; }

  constexpr int K_STAGES = C_DIM / 64;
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

    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      uint32_t aFrag[2][4];
      #pragma unroll
      for (int mr = 0; mr < 2; mr++) {
        int ar = wm * 32 + mr * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
        int ac = kk * 2 + (lane >> 4);
        int aswz = (ar << 6) | ((ac ^ (ar & 3)) << 4);
        ldmatrix_x4(aFrag[mr][0], aFrag[mr][1], aFrag[mr][2], aFrag[mr][3], &sA_sm[cur][aswz]);
      }
      #pragma unroll
      for (int ntp = 0; ntp < 2; ntp++) {
        int br = wn * 32 + (2 * ntp + (lane >> 4)) * 8 + (lane & 7);
        int bc = kk * 2 + ((lane >> 3) & 1);
        int bswz = (br << 6) | ((bc ^ (br & 3)) << 4);
        uint32_t bu0[2], bu1[2], bg0[2], bg1[2];
        ldmatrix_x4(bu0[0], bu0[1], bu1[0], bu1[1], &sWu_sm[cur][bswz]);
        mma_s8_16832(accU[0][2 * ntp],     aFrag[0], bu0);
        mma_s8_16832(accU[1][2 * ntp],     aFrag[1], bu0);
        mma_s8_16832(accU[0][2 * ntp + 1], aFrag[0], bu1);
        mma_s8_16832(accU[1][2 * ntp + 1], aFrag[1], bu1);

        ldmatrix_x4(bg0[0], bg0[1], bg1[0], bg1[1], &sWg_sm[cur][bswz]);
        mma_s8_16832(accG[0][2 * ntp],     aFrag[0], bg0);
        mma_s8_16832(accG[1][2 * ntp],     aFrag[1], bg0);
        mma_s8_16832(accG[0][2 * ntp + 1], aFrag[0], bg1);
        mma_s8_16832(accG[1][2 * ntp + 1], aFrag[1], bg1);
      }
    }
    __syncthreads();
  }

  uint8_t* epStage = reinterpret_cast<uint8_t*>(sA_sm[0]);
  constexpr int K_SB = FFN_DIM / 128;
  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    #pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      int local_r = wm * 32 + mr * 16 + hr * 8 + gr;
      int global_r = mBase + local_r;
      bool live = (global_r < M);
      float sa = live ? sA[global_r] : 0.0f;

      if constexpr (OUT_FP16) {
        if (live) {
          half* dstRow = P_fp16 + (size_t)global_r * FFN_DIM + nBase + wn * 32;
          #pragma unroll
          for (int nt = 0; nt < 4; nt++) {
            int c0 = wn * 32 + nt * 8 + q4 * 2;
            float u0 = (float)accU[mr][nt][hr * 2]     * sa * s_sWu[c0];
            float u1 = (float)accU[mr][nt][hr * 2 + 1] * sa * s_sWu[c0 + 1];
            float g0 = (float)accG[mr][nt][hr * 2]     * sa * s_sWg[c0];
            float g1 = (float)accG[mr][nt][hr * 2 + 1] * sa * s_sWg[c0 + 1];
            float su0 = u0 / (1.0f + __expf(-u0));
            float su1 = u1 / (1.0f + __expf(-u1));
            if (clip > 0.0f) {
              su0 = fminf(fmaxf(su0, -clip), clip); g0 = fminf(fmaxf(g0, -clip), clip);
              su1 = fminf(fmaxf(su1, -clip), clip); g1 = fminf(fmaxf(g1, -clip), clip);
            }
            *reinterpret_cast<uint32_t*>(dstRow + nt * 8 + q4 * 2) = pack_h2(su0 * g0, su1 * g1);
          }
        }
      } else {
        float p[8];
        float amax = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          int c0 = wn * 32 + nt * 8 + q4 * 2;
          float u0 = (float)accU[mr][nt][hr * 2]     * sa * s_sWu[c0];
          float u1 = (float)accU[mr][nt][hr * 2 + 1] * sa * s_sWu[c0 + 1];
          float g0 = (float)accG[mr][nt][hr * 2]     * sa * s_sWg[c0];
          float g1 = (float)accG[mr][nt][hr * 2 + 1] * sa * s_sWg[c0 + 1];
          float su0 = u0 / (1.0f + __expf(-u0));
          float su1 = u1 / (1.0f + __expf(-u1));
          if (clip > 0.0f) {
            su0 = fminf(fmaxf(su0, -clip), clip); g0 = fminf(fmaxf(g0, -clip), clip);
            su1 = fminf(fmaxf(su1, -clip), clip); g1 = fminf(fmaxf(g1, -clip), clip);
          }
          p[2*nt]   = live ? su0 * g0 : 0.0f;
          p[2*nt+1] = live ? su1 * g1 : 0.0f;
          amax = fmaxf(amax, fmaxf(fabsf(p[2*nt]), fabsf(p[2*nt+1])));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        float inv_s = 0.0f;
        uint8_t e8 = live ? amax_to_e8m0(amax, inv_s) : 0;
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          uint16_t q = live ? float2_to_fp8x2(p[2*nt] * inv_s, p[2*nt+1] * inv_s) : 0;
          *reinterpret_cast<uint16_t*>(&epStage[local_r * 64 + wn * 32 + nt * 8 + q4 * 2]) = q;
        }
        if (q4 == 0) {
          int kb = (nBase + wn * 32) >> 5;
          P_swz[swz_scale_off(global_r, kb, K_SB)] = e8;
        }
      }
    }
  }
  if constexpr (!OUT_FP16) {
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 2; i++) {
      int idx = tid + i * 256;
      int r = idx >> 2, c16 = idx & 3;
      *reinterpret_cast<uint4*>(P_mx + (size_t)(mBase + r) * FFN_DIM + nBase + (c16 << 4)) =
        *reinterpret_cast<const uint4*>(&epStage[r * 64 + (c16 << 4)]);
    }
  }
}

// ============================================================================
// Trunk Kernel 3C: SM 12.0 FUSED DUAL-FFN NVFP4 (C=384, FFN=1024)
// ============================================================================
template<bool OUT_NV4>
__global__ void __launch_bounds__(256, 2)
fusedDualFfnNvfp4Kernel(
  const uint8_t* __restrict__ A,
  const uint8_t* __restrict__ SA,
  const uint8_t* __restrict__ W_ug,
  const uint8_t* __restrict__ SW_ug,
  uint8_t* __restrict__ P_q,
  uint8_t* __restrict__ P_s,
  int M, float alpha_ug, float clip, float inv_gA_div6, float inv_gA
) {
  __shared__ __align__(16) uint8_t  sA[2][128 * 64];
  __shared__ __align__(16) uint8_t  sWu[2][64 * 64];
  __shared__ __align__(16) uint8_t  sWg[2][64 * 64];
  __shared__ __align__(16) uint32_t sSA[2][2][128];
  __shared__ __align__(16) uint32_t sSU[2][2][128];
  __shared__ __align__(16) uint32_t sSG[2][2][128];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gr = lane >> 2;
  const int q4 = lane & 3;
  const int wm = warp >> 1;
  const int wn = warp & 1;

  const int mTile = blockIdx.x;
  const int nTile = blockIdx.y;
  const int mBase = mTile * 128;
  const int nBase = nTile * 64;
  const int w_rtile_u = nTile >> 1;
  const int w_rtile_g = (1024 >> 7) + (nTile >> 1);
  const int w_half    = (nTile & 1) * 64;

  const uint8_t* W_up = W_ug;
  const uint8_t* W_gt = W_ug + (size_t)1024 * 192;

  auto swz64_u32 = [](int r, int u32_col) -> int {
    int c16 = u32_col >> 2;
    return (r << 4) | ((c16 ^ (r & 3)) << 2) | (u32_col & 3);
  };

  const int rA0 = wm * 32 + gr + (q4 & 1) * 8;
  const int rA1 = rA0 + 16;
  const int sa_idx0 = (rA0 & 31) * 4 + (rA0 >> 5);
  const int sa_idx1 = (rA1 & 31) * 4 + (rA1 >> 5);
  const int cW0 = w_half + wn * 32 + gr;
  const int sw_idx[4] = {
    ((cW0)      & 31) * 4 + ((cW0)      >> 5),
    ((cW0 + 8)  & 31) * 4 + ((cW0 + 8)  >> 5),
    ((cW0 + 16) & 31) * 4 + ((cW0 + 16) >> 5),
    ((cW0 + 24) & 31) * 4 + ((cW0 + 24) >> 5),
  };

  auto load_stage = [&](int stage, int kStage) {
    const int kByteOff = kStage * 64;
    #pragma unroll
    for (int i = 0; i < 2; i++) {
      int idx = tid + i * 256;
      int r = idx >> 2, c = idx & 3;
      int swz = (r << 6) | ((c ^ (r & 3)) << 4);
      cp_async16(&sA[stage][swz], A + (size_t)(mBase + r) * 192 + kByteOff + (c << 4));
    }
    {
      int r = tid >> 2, c = tid & 3;
      int swz = (r << 6) | ((c ^ (r & 3)) << 4);
      cp_async16(&sWu[stage][swz], W_up + (size_t)(nBase + r) * 192 + kByteOff + (c << 4));
      cp_async16(&sWg[stage][swz], W_gt + (size_t)(nBase + r) * 192 + kByteOff + (c << 4));
    }
    if (tid < 64) {
      int ks = tid >> 5, j = tid & 31;
      cp_async16(&sSA[stage][ks][j * 4], SA + ((size_t)mTile * 6 + kStage * 2 + ks) * 512 + j * 16);
    } else if (tid < 128) {
      int u = tid - 64, ks = u >> 5, j = u & 31;
      cp_async16(&sSU[stage][ks][j * 4], SW_ug + ((size_t)w_rtile_u * 6 + kStage * 2 + ks) * 512 + j * 16);
    } else if (tid < 192) {
      int u = tid - 128, ks = u >> 5, j = u & 31;
      cp_async16(&sSG[stage][ks][j * 4], SW_ug + ((size_t)w_rtile_g * 6 + kStage * 2 + ks) * 512 + j * 16);
    }
    asm volatile("cp.async.commit_group;\n");
  };

  float accU[2][4][4];
  float accG[2][4][4];
  #pragma unroll
  for (int mr = 0; mr < 2; mr++)
    #pragma unroll
    for (int nt = 0; nt < 4; nt++)
      #pragma unroll
      for (int k = 0; k < 4; k++) { accU[mr][nt][k] = 0.0f; accG[mr][nt][k] = 0.0f; }

  load_stage(0, 0);

  #pragma unroll
  for (int kStage = 0; kStage < 3; kStage++) {
    int cur = kStage & 1;
    if (kStage + 1 < 3) {
      load_stage(cur ^ 1, kStage + 1);
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    const uint32_t* sA_u32  = reinterpret_cast<const uint32_t*>(sA[cur]);
    const uint32_t* sWu_u32 = reinterpret_cast<const uint32_t*>(sWu[cur]);
    const uint32_t* sWg_u32 = reinterpret_cast<const uint32_t*>(sWg[cur]);

    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      int k_u32_off = ks * 8;
      uint32_t aFrag[2][4];
      #pragma unroll
      for (int mr = 0; mr < 2; mr++) {
        int r0 = wm * 32 + mr * 16 + gr;
        int r1 = r0 + 8;
        aFrag[mr][0] = sA_u32[swz64_u32(r0, k_u32_off + q4)];
        aFrag[mr][1] = sA_u32[swz64_u32(r1, k_u32_off + q4)];
        aFrag[mr][2] = sA_u32[swz64_u32(r0, k_u32_off + 4 + q4)];
        aFrag[mr][3] = sA_u32[swz64_u32(r1, k_u32_off + 4 + q4)];
      }
      uint32_t sa0 = sSA[cur][ks][sa_idx0];
      uint32_t sa1 = sSA[cur][ks][sa_idx1];
      #pragma unroll
      for (int nt = 0; nt < 4; nt++) {
        int c = wn * 32 + nt * 8 + gr;
        uint32_t bu[2], bg[2];
        bu[0] = sWu_u32[swz64_u32(c, k_u32_off + q4)];
        bu[1] = sWu_u32[swz64_u32(c, k_u32_off + 4 + q4)];
        uint32_t su = sSU[cur][ks][sw_idx[nt]];
        mma_nvfp4_16864(accU[0][nt], aFrag[0], bu, sa0, su);
        mma_nvfp4_16864(accU[1][nt], aFrag[1], bu, sa1, su);

        bg[0] = sWg_u32[swz64_u32(c, k_u32_off + q4)];
        bg[1] = sWg_u32[swz64_u32(c, k_u32_off + 4 + q4)];
        uint32_t sg = sSG[cur][ks][sw_idx[nt]];
        mma_nvfp4_16864(accG[0][nt], aFrag[0], bg, sa0, sg);
        mma_nvfp4_16864(accG[1][nt], aFrag[1], bg, sa1, sg);
      }
    }
    __syncthreads();
  }

  auto swiglu_act = [&](float u, float g) -> float {
    u *= alpha_ug;
    g *= alpha_ug;
    float su = u / (1.0f + __expf(-u));
    if (clip > 0.0f) {
      su = fminf(fmaxf(su, -clip), clip);
      g  = fminf(fmaxf(g,  -clip), clip);
    }
    return su * g;
  };

  uint8_t* epStage = sA[0];
  #pragma unroll
  for (int mr = 0; mr < 2; mr++) {
    #pragma unroll
    for (int half_r = 0; half_r < 2; half_r++) {
      int local_r = wm * 32 + mr * 16 + half_r * 8 + gr;
      int global_r = mBase + local_r;
      bool live = (global_r < M);

      if constexpr (OUT_NV4) {
        #pragma unroll
        for (int blk = 0; blk < 2; blk++) {
          float v0 = live ? swiglu_act(accU[mr][blk*2][half_r*2],     accG[mr][blk*2][half_r*2])     : 0.0f;
          float v1 = live ? swiglu_act(accU[mr][blk*2][half_r*2+1],   accG[mr][blk*2][half_r*2+1])   : 0.0f;
          float v2 = live ? swiglu_act(accU[mr][blk*2+1][half_r*2],   accG[mr][blk*2+1][half_r*2])   : 0.0f;
          float v3 = live ? swiglu_act(accU[mr][blk*2+1][half_r*2+1], accG[mr][blk*2+1][half_r*2+1]) : 0.0f;
          float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
          uint8_t bs_u8 = 0, b0 = 0, b1 = 0;
          if (live) {
            float bs_f = fminf(fmaxf(amax * inv_gA_div6, 1.0f / 512.0f), 448.0f);
            bs_u8 = float_to_fp8_e4m3(bs_f);
            float bs_q = fp8_e4m3_to_float(bs_u8);
            float inv_eff = inv_gA / fmaxf(bs_q, 1e-7f);
            b0 = float2_to_fp4x2(v0 * inv_eff, v1 * inv_eff);
            b1 = float2_to_fp4x2(v2 * inv_eff, v3 * inv_eff);
          }
          int col_b = wn * 16 + blk * 8;
          epStage[local_r * 32 + col_b + q4]     = b0;
          epStage[local_r * 32 + col_b + 4 + q4] = b1;
          if (q4 == 0) {
            int kb = (nBase + wn * 32 + blk * 16) >> 4;
            P_s[swz_scale_off(global_r, kb, 16)] = bs_u8;
          }
        }
      } else {
        float p[8];
        float amax = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          p[2*nt]   = live ? swiglu_act(accU[mr][nt][half_r*2],   accG[mr][nt][half_r*2])   : 0.0f;
          p[2*nt+1] = live ? swiglu_act(accU[mr][nt][half_r*2+1], accG[mr][nt][half_r*2+1]) : 0.0f;
          amax = fmaxf(amax, fmaxf(fabsf(p[2*nt]), fabsf(p[2*nt+1])));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        uint8_t e8 = 0;
        float inv_s = 0.0f;
        if (live) e8 = amax_to_e8m0(amax, inv_s);
        int col_b = wn * 32;
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
          uint16_t q = live ? float2_to_fp8x2(p[2*nt] * inv_s, p[2*nt+1] * inv_s) : 0;
          *reinterpret_cast<uint16_t*>(&epStage[local_r * 64 + col_b + nt * 8 + q4 * 2]) = q;
        }
        if (q4 == 0) {
          int kb = (nBase + wn * 32) >> 5;
          P_s[swz_scale_off(global_r, kb, 8)] = e8;
        }
      }
    }
  }
  __syncthreads();

  if constexpr (OUT_NV4) {
    int r = tid >> 1, c16 = tid & 1;
    *reinterpret_cast<uint4*>(P_q + (size_t)(mBase + r) * 512 + (nBase >> 1) + (c16 << 4)) =
      *reinterpret_cast<const uint4*>(&epStage[r * 32 + (c16 << 4)]);
  } else {
    #pragma unroll
    for (int i = 0; i < 2; i++) {
      int idx = tid + i * 256;
      int r = idx >> 2, c16 = idx & 3;
      *reinterpret_cast<uint4*>(P_q + (size_t)(mBase + r) * 1024 + nBase + (c16 << 4)) =
        *reinterpret_cast<const uint4*>(&epStage[r * 64 + (c16 << 4)]);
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
// Head Kernels: TrunkTip BN+Act, Fused PolicyHead, Fused ValueHead (Mask-aware!)
// ============================================================================

template<bool HAS_MASK>
__global__ void __launch_bounds__(256, 4)
trunkTipBnActKernel(
  const half* __restrict__ hIn,
  const uint8_t* __restrict__ maskU8,
  float* __restrict__ tipOut,
  const float* __restrict__ mergedScale,
  const float* __restrict__ mergedBias,
  int M, int C_DIM, int act
) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)M * (size_t)C_DIM;
  if (idx >= total) return;
  const int row = (int)(idx / (size_t)C_DIM);
  if constexpr (HAS_MASK) {
    if (maskU8[row] == 0) {
      tipOut[idx] = 0.0f;
      return;
    }
  }
  const int c = (int)(idx - (size_t)row * (size_t)C_DIM);
  float v = __half2float(hIn[idx]) * mergedScale[c] + mergedBias[c];
  tipOut[idx] = apply_activation(v, act);
}

template<bool HAS_MASK>
__global__ void __launch_bounds__(256, 2)
policyHeadKernel(
  const float* __restrict__ pgv,
  const uint8_t* __restrict__ maskU8,
  const float* __restrict__ maskSum,
  const float* __restrict__ g1Scale,
  const float* __restrict__ g1BiasBn,
  const float* __restrict__ wGpoolToBias,
  const float* __restrict__ p1Scale,
  const float* __restrict__ p1BiasBn,
  const float* __restrict__ wP2,
  const float* __restrict__ wGpoolToPass,
  float* __restrict__ outPolicy,
  int bOff, int p1, int g1, int PGV, int g1Act, int p1Act
) {
  const int bLoc = blockIdx.x;
  const int bGlobal = bOff + bLoc;
  const int tid = threadIdx.x;
  const float* pgv_b = pgv + (size_t)bLoc * 225 * PGV;
  const uint8_t* m_b = HAS_MASK ? (maskU8 + (size_t)bLoc * 225) : nullptr;
  const float div = HAS_MASK ? maskSum[bLoc] : 225.0f;
  const float sqrtdiv = HAS_MASK ? sqrtf(div) : 15.0f;

  __shared__ float s_gpool[3 * 128];
  __shared__ float s_g1Bias[128];

  if (tid < g1) {
    float sc = g1Scale[tid];
    float bi = g1BiasBn[tid];
    float sum = 0.0f;
    float mx = -1.0f;
    for (int xy = 0; xy < 225; xy++) {
      if constexpr (HAS_MASK) {
        if (m_b[xy] == 0) continue;
      }
      float v = apply_activation(pgv_b[(size_t)xy * PGV + p1 + tid] * sc + bi, g1Act);
      sum += v;
      mx = fmaxf(mx, v);
    }
    float mean = sum / div;
    s_gpool[tid]          = mean;
    s_gpool[g1 + tid]     = mean * (sqrtdiv - 14.0f) * 0.1f;
    s_gpool[2 * g1 + tid] = mx;
  }
  __syncthreads();

  const int gpoolDim = 3 * g1;
  if (tid < p1) {
    float acc = 0.0f;
    for (int k = 0; k < gpoolDim; k++) {
      acc += s_gpool[k] * wGpoolToBias[(size_t)k * p1 + tid];
    }
    s_g1Bias[tid] = acc;
  } else if (tid == p1) {
    float pass = 0.0f;
    for (int k = 0; k < gpoolDim; k++) {
      pass += s_gpool[k] * wGpoolToPass[k];
    }
    outPolicy[(size_t)bGlobal * 226 + 225] = pass;
  }
  __syncthreads();

  if (tid < 225) {
    if constexpr (HAS_MASK) {
      if (m_b[tid] == 0) {
        outPolicy[(size_t)bGlobal * 226 + tid] = 0.0f;
        return;
      }
    }
    const float* p1_row = pgv_b + (size_t)tid * PGV;
    float acc = 0.0f;
    for (int c = 0; c < p1; c++) {
      float v = p1_row[c] + s_g1Bias[c];
      v = apply_activation(v * p1Scale[c] + p1BiasBn[c], p1Act);
      acc += v * wP2[c];
    }
    outPolicy[(size_t)bGlobal * 226 + tid] = acc;
  }
}

template<bool HAS_MASK>
__global__ void __launch_bounds__(256, 2)
valueHeadKernel(
  const float* __restrict__ pgv,
  const uint8_t* __restrict__ maskU8,
  const float* __restrict__ maskSum,
  const float* __restrict__ v1Scale,
  const float* __restrict__ v1BiasBn,
  const float* __restrict__ wOwn,
  const float* __restrict__ wV2,
  const float* __restrict__ bV2,
  const float* __restrict__ wV3,
  const float* __restrict__ bV3,
  const float* __restrict__ wSV3,
  const float* __restrict__ bSV3,
  float* __restrict__ outValue,
  float* __restrict__ outScoreValue,
  float* __restrict__ outOwnership,
  int bOff, int v1Offset, int v1, int v2, int numVal, int numScoreVal, int PGV, int v1Act, int v2Act
) {
  const int bLoc = blockIdx.x;
  const int bGlobal = bOff + bLoc;
  const int tid = threadIdx.x;
  const float* v1_base = pgv + (size_t)bLoc * 225 * PGV + v1Offset;
  const uint8_t* m_b = HAS_MASK ? (maskU8 + (size_t)bLoc * 225) : nullptr;
  const float div = HAS_MASK ? maskSum[bLoc] : 225.0f;
  const float sqrtdiv = HAS_MASK ? sqrtf(div) : 15.0f;
  const float s1 = (sqrtdiv - 14.0f) * 0.1f;
  const float s2 = (sqrtdiv - 14.0f) * (sqrtdiv - 14.0f) * 0.01f - 0.1f;

  __shared__ float s_vpool[3 * 128];
  __shared__ float s_v2[256];
  __shared__ float s_v1Scale[128];
  __shared__ float s_v1Bias[128];
  __shared__ float s_wOwn[128];
  __shared__ float s_tile[225 * 32];

  if (tid < v1) {
    s_v1Scale[tid] = v1Scale[tid];
    s_v1Bias[tid]  = v1BiasBn[tid];
    s_wOwn[tid]    = wOwn[tid];
  }
  __syncthreads();

  float ownAcc = 0.0f;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int cBase = 0; cBase < v1; cBase += 32) {
    const int cLen = min(32, v1 - cBase);
    const int c = cBase + lane;
    float sc = (lane < cLen) ? s_v1Scale[c] : 0.0f;
    float bi = (lane < cLen) ? s_v1Bias[c]  : 0.0f;
    float cSum = 0.0f;
    for (int xy = warp; xy < 225; xy += 8) {
      float v = 0.0f;
      bool live = (lane < cLen);
      if constexpr (HAS_MASK) {
        if (live && m_b[xy] == 0) live = false;
      }
      if (live) {
        v = apply_activation(v1_base[(size_t)xy * PGV + c] * sc + bi, v1Act);
        cSum += v;
      }
      s_tile[xy * 32 + lane] = v;
    }
    s_v2[warp * 32 + lane] = cSum;
    __syncthreads();

    if (tid < cLen) {
      float total = s_v2[tid] + s_v2[32 + tid] + s_v2[64 + tid] + s_v2[96 + tid] +
                    s_v2[128 + tid] + s_v2[160 + tid] + s_v2[192 + tid] + s_v2[224 + tid];
      float mean = total / div;
      int cc = cBase + tid;
      s_vpool[cc]          = mean;
      s_vpool[v1 + cc]     = mean * s1;
      s_vpool[2 * v1 + cc] = mean * s2;
    }
    if (tid < 225) {
      const float* rowT = &s_tile[tid * 32];
      #pragma unroll
      for (int k = 0; k < 32; k++) {
        if (k < cLen) ownAcc += rowT[k] * s_wOwn[cBase + k];
      }
    }
    __syncthreads();
  }

  if (tid < 225) {
    outOwnership[(size_t)bGlobal * 225 + tid] = ownAcc;
  }

  const int vpoolDim = 3 * v1;
  if (tid < v2) {
    float acc = bV2[tid];
    for (int k = 0; k < vpoolDim; k++) {
      acc += s_vpool[k] * wV2[(size_t)k * v2 + tid];
    }
    s_v2[tid] = apply_activation(acc, v2Act);
  }
  __syncthreads();

  if (tid < numVal) {
    float acc = bV3[tid];
    for (int k = 0; k < v2; k++) {
      acc += s_v2[k] * wV3[(size_t)k * numVal + tid];
    }
    outValue[(size_t)bGlobal * numVal + tid] = acc;
  } else if (tid < numVal + numScoreVal) {
    int sv = tid - numVal;
    float acc = bSV3[sv];
    for (int k = 0; k < v2; k++) {
      acc += s_v2[k] * wSV3[(size_t)k * numScoreVal + sv];
    }
    outScoreValue[(size_t)bGlobal * numScoreVal + sv] = acc;
  }
}

// ============================================================================
// cuBLASLt Plans
// ============================================================================

// Process-wide autotune mutex & caches: guarantees 100% bit-exact determinism
// across multi-stream concurrent handles (S>=2) and instant startup for lane 1..S-1.
std::mutex g_bwAutotuneMutex;
std::map<std::tuple<int, int, int, int, int, int>, cublasLtMatmulAlgo_t> g_blkAlgoCache;
std::map<std::tuple<int, int, int, int, int, int>, cublasLtMatmulAlgo_t> g_denseAlgoCache;
std::map<std::tuple<int, int, int, int, int, int, int>, int> g_attnVariantCache;

struct BlkGemmPlan {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
  cublasLtMatmulAlgo_t algo{};
  bool initialized = false;
  bool isNvfp4 = false;
  float beta = 0.0f;

  void init(int gpuIdx, cublasLtHandle_t lt, void* ws, size_t wsSize,
            int Mp, int N, int K, bool nv4, float betaVal,
            void* dummyA, void* dummyB, void* dummySA, void* dummySB, void* dummyC) {
    isNvfp4 = nv4;
    beta = betaVal;
    BW_CHECK_LT(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    BW_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    BW_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    cublasLtMatmulMatrixScale_t sm = nv4 ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    BW_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)));
    BW_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)));
    BW_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummySB, sizeof(dummySB)));
    BW_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummySA, sizeof(dummySA)));

    cudaDataType_t et = nv4 ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
    BW_CHECK_LT(cublasLtMatrixLayoutCreate(&layA, et, K, N, K));
    BW_CHECK_LT(cublasLtMatrixLayoutCreate(&layB, et, K, Mp, K));
    BW_CHECK_LT(cublasLtMatrixLayoutCreate(&layC, CUDA_R_16F, N, Mp, N));

    std::lock_guard<std::mutex> lock(g_bwAutotuneMutex);
    auto cacheKey = std::make_tuple(gpuIdx, Mp, N, K, (int)nv4, (int)(betaVal > 0.5f));
    auto it = g_blkAlgoCache.find(cacheKey);
    if (it != g_blkAlgoCache.end()) {
      algo = it->second;
      initialized = true;
      return;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    BW_CHECK_LT(cublasLtMatmulPreferenceCreate(&pref));
    BW_CHECK_LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsSize, sizeof(wsSize)));
    const int kMax = 64;
    cublasLtMatmulHeuristicResult_t res[kMax];
    int nRes = 0;
    BW_CHECK_LT(cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layC, layC, pref, kMax, res, &nRes));

    float alpha = 1.0f;
    float bestMs = 1e9f;
    int bestIdx = -1;
    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    BW_CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    BW_CHECK_CUDA(cudaEventCreate(&e0));
    BW_CHECK_CUDA(cudaEventCreate(&e1));

    for (int i = 0; i < nRes; i++) {
      if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
      int32_t splitK = 1;
      size_t attrSz = 0;
      if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitK, sizeof(splitK), &attrSz) == CUBLAS_STATUS_SUCCESS && splitK > 1)
        continue;
      if (cublasLtMatmul(lt, desc, &alpha, dummyB, layA, dummyA, layB, &beta, dummyC, layC, dummyC, layC, &res[i].algo, ws, wsSize, st) != CUBLAS_STATUS_SUCCESS)
        continue;
      BW_CHECK_CUDA(cudaStreamSynchronize(st));
      cudaGraph_t g = nullptr;
      cudaGraphExec_t inst = nullptr;
      BW_CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
      for (int r = 0; r < 10; r++)
        BW_CHECK_LT(cublasLtMatmul(lt, desc, &alpha, dummyB, layA, dummyA, layB, &beta, dummyC, layC, dummyC, layC, &res[i].algo, ws, wsSize, st));
      BW_CHECK_CUDA(cudaStreamEndCapture(st, &g));
      BW_CHECK_CUDA(cudaGraphInstantiate(&inst, g, nullptr, nullptr, 0));
      BW_CHECK_CUDA(cudaGraphLaunch(inst, st));
      BW_CHECK_CUDA(cudaStreamSynchronize(st));
      BW_CHECK_CUDA(cudaEventRecord(e0, st));
      for (int r = 0; r < 4; r++) BW_CHECK_CUDA(cudaGraphLaunch(inst, st));
      BW_CHECK_CUDA(cudaEventRecord(e1, st));
      BW_CHECK_CUDA(cudaEventSynchronize(e1));
      float ms = 0.0f;
      BW_CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
      if (ms < bestMs) { bestMs = ms; bestIdx = i; }
      BW_CHECK_CUDA(cudaGraphExecDestroy(inst));
      BW_CHECK_CUDA(cudaGraphDestroy(g));
    }

    BW_CHECK_CUDA(cudaEventDestroy(e0));
    BW_CHECK_CUDA(cudaEventDestroy(e1));
    BW_CHECK_CUDA(cudaStreamDestroy(st));
    cublasLtMatmulPreferenceDestroy(pref);

    if (bestIdx < 0) {
      throw std::runtime_error("Blackwell BlkGemmPlan: no valid cuBLASLt heuristic found");
    }
    algo = res[bestIdx].algo;
    g_blkAlgoCache[cacheKey] = algo;
    initialized = true;
  }

  void run(cublasLtHandle_t lt, void* ws, size_t wsSize,
           const void* A, const void* sA, const void* W, const void* sW,
           const void* C, void* D, float alpha, cudaStream_t stream) const {
    BW_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sW, sizeof(sW)));
    BW_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sA, sizeof(sA)));
    BW_CHECK_LT(cublasLtMatmul(lt, desc, &alpha, W, layA, A, layB, &beta, C, layC, D, layC, &algo, ws, wsSize, stream));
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

  void init(int gpuIdx, cublasLtHandle_t lt, void* ws, size_t wsSize,
            int M, int N, int K, cudaDataType_t dtype,
            void* dummyA, void* dummyB, void* dummyC,
            cublasComputeType_t computeType = CUBLAS_COMPUTE_32F) {
    BW_CHECK_LT(cublasLtMatmulDescCreate(&desc, computeType, CUDA_R_32F));
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    BW_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    BW_CHECK_LT(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

    BW_CHECK_LT(cublasLtMatrixLayoutCreate(&layA, dtype, K, N, K));
    BW_CHECK_LT(cublasLtMatrixLayoutCreate(&layB, dtype, K, M, K));
    BW_CHECK_LT(cublasLtMatrixLayoutCreate(&layC, dtype, N, M, N));

    std::lock_guard<std::mutex> lock(g_bwAutotuneMutex);
    auto cacheKey = std::make_tuple(gpuIdx, M, N, K, (int)dtype, (int)computeType);
    auto it = g_denseAlgoCache.find(cacheKey);
    if (it != g_denseAlgoCache.end()) {
      algo = it->second;
      initialized = true;
      return;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    BW_CHECK_LT(cublasLtMatmulPreferenceCreate(&pref));
    BW_CHECK_LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsSize, sizeof(wsSize)));
    const int kMax = 16;
    cublasLtMatmulHeuristicResult_t res[kMax];
    int nRes = 0;
    BW_CHECK_LT(cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layC, layC, pref, kMax, res, &nRes));

    float alpha = 1.0f, beta = 0.0f;
    float bestMs = 1e9f;
    int bestIdx = -1;
    cudaStream_t st = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    BW_CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    BW_CHECK_CUDA(cudaEventCreate(&e0));
    BW_CHECK_CUDA(cudaEventCreate(&e1));

    for (int i = 0; i < nRes; i++) {
      if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
      int32_t splitK = 1;
      size_t attrSz = 0;
      if (cublasLtMatmulAlgoConfigGetAttribute(&res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitK, sizeof(splitK), &attrSz) == CUBLAS_STATUS_SUCCESS && splitK > 1)
        continue;
      if (cublasLtMatmul(lt, desc, &alpha, dummyB, layA, dummyA, layB, &beta, dummyC, layC, dummyC, layC, &res[i].algo, ws, wsSize, st) != CUBLAS_STATUS_SUCCESS)
        continue;
      BW_CHECK_CUDA(cudaStreamSynchronize(st));
      BW_CHECK_CUDA(cudaEventRecord(e0, st));
      for (int r = 0; r < 10; r++)
        BW_CHECK_LT(cublasLtMatmul(lt, desc, &alpha, dummyB, layA, dummyA, layB, &beta, dummyC, layC, dummyC, layC, &res[i].algo, ws, wsSize, st));
      BW_CHECK_CUDA(cudaEventRecord(e1, st));
      BW_CHECK_CUDA(cudaEventSynchronize(e1));
      float ms = 0.0f;
      BW_CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
      if (ms < bestMs) { bestMs = ms; bestIdx = i; }
    }

    BW_CHECK_CUDA(cudaEventDestroy(e0));
    BW_CHECK_CUDA(cudaEventDestroy(e1));
    BW_CHECK_CUDA(cudaStreamDestroy(st));
    cublasLtMatmulPreferenceDestroy(pref);

    if (bestIdx < 0) {
      throw std::runtime_error("Blackwell DenseGemmPlan: no valid cuBLASLt heuristic found");
    }
    algo = res[bestIdx].algo;
    g_denseAlgoCache[cacheKey] = algo;
    initialized = true;
  }

  void run(cublasLtHandle_t lt, void* ws, size_t wsSize,
           const void* A, const void* W, void* D, cudaStream_t stream) const {
    float alpha = 1.0f, beta = 0.0f;
    BW_CHECK_LT(cublasLtMatmul(lt, desc, &alpha, W, layA, A, layB, &beta, D, layC, D, layC, &algo, ws, wsSize, stream));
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
  BW_CHECK_CUDA(cudaMalloc(&ptr, bytes));
  owned.push_back(ptr);
  BW_CHECK_CUDA(cudaMemcpy(ptr, vec.data(), bytes, cudaMemcpyHostToDevice));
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
  BW_CHECK_CUDA(cudaMalloc(&d_tmp, (size_t)N * K * sizeof(float)));
  BW_CHECK_CUDA(cudaMemcpyAsync(d_tmp, wHost.data(), (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice, stream));

  BW_CHECK_CUDA(cudaMalloc(&d_q, (size_t)N * K));
  owned.push_back(d_q);
  uint8_t* d_su8 = nullptr;
  const size_t sBytes = (size_t)(N / 128) * (K / 128) * 512;
  BW_CHECK_CUDA(cudaMalloc(&d_su8, sBytes));
  owned.push_back(d_su8);
  BW_CHECK_CUDA(cudaMemsetAsync(d_su8, 0, sBytes, stream));
  d_s = d_su8;

  const int totalWarps = N * (K / 32);
  const int blocks = (totalWarps + 7) / 8;
  packWeightMxfp8Kernel<<<blocks, 256, 0, stream>>>(d_tmp, d_q, d_su8, N, K);
  BW_CHECK_CUDA(cudaPeekAtLastError());
  BW_CHECK_CUDA(cudaStreamSynchronize(stream));
  BW_CHECK_CUDA(cudaFree(d_tmp));
}

void packMatrixInt8OnGpu(
  const std::vector<float>& wHost, int N, int K,
  uint8_t*& d_q, void*& d_s, std::vector<void*>& owned, cudaStream_t stream
) {
  float* d_tmp = nullptr;
  BW_CHECK_CUDA(cudaMalloc(&d_tmp, (size_t)N * K * sizeof(float)));
  BW_CHECK_CUDA(cudaMemcpyAsync(d_tmp, wHost.data(), (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice, stream));

  BW_CHECK_CUDA(cudaMalloc(&d_q, (size_t)N * K));
  owned.push_back(d_q);
  float* d_sf = nullptr;
  BW_CHECK_CUDA(cudaMalloc(&d_sf, (size_t)N * sizeof(float)));
  owned.push_back(d_sf);
  d_s = d_sf;

  packWeightInt8Kernel<<<N, 256, 0, stream>>>(d_tmp, reinterpret_cast<int8_t*>(d_q), d_sf, N, K);
  BW_CHECK_CUDA(cudaPeekAtLastError());
  BW_CHECK_CUDA(cudaStreamSynchronize(stream));
  BW_CHECK_CUDA(cudaFree(d_tmp));
}

float packMatrixNvfp4RtnOnGpu(
  const std::vector<float>& wHost, int N, int K,
  uint8_t*& d_q, void*& d_s, std::vector<void*>& owned, cudaStream_t stream
) {
  float amax = 1e-12f;
  for (float v : wHost) { float a = std::fabs(v); if (a > amax) amax = a; }
  const float gW = amax / (6.0f * 448.0f);
  const float inv_gW = 1.0f / gW;

  float* d_tmp = nullptr;
  BW_CHECK_CUDA(cudaMalloc(&d_tmp, (size_t)N * K * sizeof(float)));
  BW_CHECK_CUDA(cudaMemcpyAsync(d_tmp, wHost.data(), (size_t)N * K * sizeof(float), cudaMemcpyHostToDevice, stream));

  BW_CHECK_CUDA(cudaMalloc(&d_q, (size_t)N * (K / 2)));
  owned.push_back(d_q);
  uint8_t* d_su8 = nullptr;
  const size_t sBytes = (size_t)(N / 128) * (K / 64) * 512;
  BW_CHECK_CUDA(cudaMalloc(&d_su8, sBytes));
  owned.push_back(d_su8);
  BW_CHECK_CUDA(cudaMemsetAsync(d_su8, 0, sBytes, stream));
  d_s = d_su8;

  const int totalGrps = N * (K / 16);
  const int blocks = (totalGrps + 31) / 32;
  packWeightNvfp4RtnKernel<<<blocks, 256, 0, stream>>>(d_tmp, d_q, d_su8, N, K, inv_gW / 6.0f, inv_gW);
  BW_CHECK_CUDA(cudaPeekAtLastError());
  BW_CHECK_CUDA(cudaStreamSynchronize(stream));
  BW_CHECK_CUDA(cudaFree(d_tmp));
  return gW;
}

} // namespace

// ============================================================================
// Mode Parsing & BWQ1 Sidecar Loader
// ============================================================================

const char* modeToString(BlackwellMode mode) {
  switch (mode) {
    case BlackwellMode::AUTO:               return "auto";
    case BlackwellMode::MXFP8:              return "mxfp8";
    case BlackwellMode::PERF_DN_NVFP4:      return "perf_dn_nvfp4";
    case BlackwellMode::PERF_HYB16_NVFP4:   return "perf_hyb16_nvfp4";
    case BlackwellMode::PERF_HYB20_NVFP4:   return "perf_hyb20_nvfp4";
    case BlackwellMode::HYB_FFN_NVFP4:      return "hyb_ffn_nvfp4";
    case BlackwellMode::HYB_FFN_NVFP4_FP8A: return "hyb_ffn_nvfp4_fp8a";
    case BlackwellMode::INT8:               return "int8";
    case BlackwellMode::PERF_INT8_MX8:      return "perf_int8_mx8";
    case BlackwellMode::PERF_INT8_MX8_FP8A: return "perf_int8_mx8_fp8a";
    case BlackwellMode::MXFP8_FP8A:         return "mxfp8_fp8a";
    default:                                return "unknown";
  }
}

BlackwellMode parseModeString(const std::string& s, bool& ok) {
  ok = true;
  if (s == "auto") return BlackwellMode::AUTO;
  if (s == "mxfp8") return BlackwellMode::MXFP8;
  if (s == "perf_dn_nvfp4") return BlackwellMode::PERF_DN_NVFP4;
  if (s == "perf_hyb16_nvfp4") return BlackwellMode::PERF_HYB16_NVFP4;
  if (s == "perf_hyb20_nvfp4") return BlackwellMode::PERF_HYB20_NVFP4;
  if (s == "hyb_ffn_nvfp4") return BlackwellMode::HYB_FFN_NVFP4;
  if (s == "hyb_ffn_nvfp4_fp8a") return BlackwellMode::HYB_FFN_NVFP4_FP8A;
  if (s == "int8") return BlackwellMode::INT8;
  if (s == "perf_int8_mx8") return BlackwellMode::PERF_INT8_MX8;
  if (s == "perf_int8_mx8_fp8a") return BlackwellMode::PERF_INT8_MX8_FP8A;
  if (s == "mxfp8_fp8a") return BlackwellMode::MXFP8_FP8A;
  ok = false;
  return BlackwellMode::AUTO;
}

bool loadBwqFile(const std::string& path, BwqFileData& out, std::string& errMsg) {
  out = BwqFileData();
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
    BwqLayerData& L = out.layers[i];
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
// BlackwellFullEngineImpl
// ============================================================================

struct BlackwellFullEngineImpl {
  int gpuIdx = 0;
  int totalB = 0;
  int microB = 0;
  int nChunks = 0;
  int M = 0;
  int Mp = 0;

  int C_DIM = 384;
  int H_DIM = 12;
  int FFN_DIM = 1024;
  int nLayers = 36;
  bool useQKNorm = true;
  bool inputsUseNHWC = true;
  bool hasMask = false;
  BlackwellMode mode = BlackwellMode::MXFP8;
  bool useFp8Attn = false;
  bool usedBwq = false;
  int attnVariant = 0;

  float inv_gA_norm = 256.0f;
  float inv_gA_prod = 160.0f;

  int p1 = 48, g1 = 48, v1 = 96, v2 = 128, PGV = 192;
  int numVal = 3, numScoreVal = 6;
  int tipAct = 3, g1Act = 3, p1Act = 3, v1Act = 3, v2Act = 3;

  cublasLtHandle_t lt = nullptr;
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graphExec = nullptr;

  void* ws = nullptr;
  size_t wsSize = 64 * 1024 * 1024;

  // Persistent I/O device buffers [totalB, ...]
  float* d_in_spatial = nullptr;
  float* d_in_global = nullptr;
  float* d_out_policy = nullptr;
  float* d_out_value = nullptr;
  float* d_out_scoreValue = nullptr;
  float* d_out_ownership = nullptr;

  // Mask buffers (when hasMask == true)
  uint8_t*  d_mask_u8 = nullptr;   // [Mp]
  uint32_t* d_mask_bits = nullptr; // [microB * 8]
  float*    d_mask_sum = nullptr;  // [microB]

  // L2-resident chunk activation buffers
  half*    d_h_chunk   = nullptr; // [Mp, C]
  half*    d_scratch   = nullptr; // [Mp, max(2*FFN, 2048)] FP16
  uint8_t* d_qbuf      = nullptr; // [Mp, max(C, FFN)]
  uint8_t* d_sbuf      = nullptr; // [Mp/128, 16, 512]
  float*   d_row_scale = nullptr; // [Mp] for INT8 dynamic per-token scale

  // Stem & Head device weights
  half*  d_w_stem = nullptr;
  float* d_tip_scale = nullptr;
  float* d_tip_bias = nullptr;
  float* d_w_pgv = nullptr;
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

  DenseGemmPlan plan_stem_fp16;
  DenseGemmPlan plan_head_fp32;
  BlkGemmPlan plan_qkv_mx8, plan_out_mx8, plan_ug_mx8, plan_dn_mx8, plan_dn_nv4;

  template<int H, bool QKN, bool MSK, bool OUT_FP16>
  void dispatchAttnFp16(int variant, const DeviceLayerWeights& L, cudaStream_t s) const {
    half* oFp16 = OUT_FP16 ? d_scratch : nullptr; // reuse d_scratch? WAIT: QKV is in d_scratch! Write to d_qbuf (as half*)?
    // Wait: d_qbuf size is Mp * max(C, FFN) bytes! For C=256, FFN=768 -> 768 B/row >= 256*2 = 512 B/row!
    // For C=384, FFN=1024 -> 1024 B/row >= 384*2 = 768 B/row! So d_qbuf ALWAYS fits [Mp, C] FP16 with zero overlap with QKV!
    oFp16 = OUT_FP16 ? reinterpret_cast<half*>(d_qbuf) : nullptr;
    if      (variant == 0) megaFusedAttnV3Fp16Kernel<H, QKN, MSK, OUT_FP16, 1, 5, 3><<<dim3(1, H, microB), 160, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, L.q_eps, L.k_eps);
    else if (variant == 1) megaFusedAttnV3Fp16Kernel<H, QKN, MSK, OUT_FP16, 1, 8, 3><<<dim3(1, H, microB), 256, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, L.q_eps, L.k_eps);
    else if (variant == 2) megaFusedAttnV3Fp16Kernel<H, QKN, MSK, OUT_FP16, 2, 8, 3><<<dim3(2, H, microB), 256, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, L.q_eps, L.k_eps);
    else                   megaFusedAttnV3Fp16Kernel<H, QKN, MSK, OUT_FP16, 2, 4, 3><<<dim3(2, H, microB), 128, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, oFp16, L.q_eps, L.k_eps);
  }

  template<int H, bool QKN, bool MSK>
  void dispatchAttnFp8(int variant, const DeviceLayerWeights& L, cudaStream_t s) const {
    if      (variant == 0) megaFusedAttnV3Fp8Kernel<H, QKN, MSK, 1, 5, 4><<<dim3(1, H, microB), 160, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, L.q_eps, L.k_eps);
    else if (variant == 1) megaFusedAttnV3Fp8Kernel<H, QKN, MSK, 1, 8, 4><<<dim3(1, H, microB), 256, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, L.q_eps, L.k_eps);
    else if (variant == 2) megaFusedAttnV3Fp8Kernel<H, QKN, MSK, 2, 8, 4><<<dim3(2, H, microB), 256, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, L.q_eps, L.k_eps);
    else                   megaFusedAttnV3Fp8Kernel<H, QKN, MSK, 2, 4, 4><<<dim3(2, H, microB), 128, 0, s>>>(d_scratch, L.q_gamma, L.k_gamma, L.rope_cos_sin, d_mask_bits, d_qbuf, d_sbuf, L.q_eps, L.k_eps);
  }

  void launchAttn(int variant, bool fp8, bool outFp16, const DeviceLayerWeights& L, cudaStream_t s) const {
    auto run_for_h_qkn_msk = [&](auto hTag, auto qknTag, auto mskTag) {
      constexpr int H = decltype(hTag)::value;
      constexpr bool QKN = decltype(qknTag)::value;
      constexpr bool MSK = decltype(mskTag)::value;
      if (!fp8) {
        if (outFp16) dispatchAttnFp16<H, QKN, MSK, true>(variant, L, s);
        else         dispatchAttnFp16<H, QKN, MSK, false>(variant, L, s);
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

  void autotuneAttn() {
    const auto& L = layers[0];
    const bool outFp16 = (L.out_q == ProjQuant::INT8);
    std::lock_guard<std::mutex> lock(g_bwAutotuneMutex);
    auto cacheKey = std::make_tuple(gpuIdx, microB, H_DIM, (int)useQKNorm, (int)hasMask, (int)useFp8Attn, (int)outFp16);
    auto it = g_attnVariantCache.find(cacheKey);
    if (it != g_attnVariantCache.end()) {
      attnVariant = it->second;
      return;
    }

    // Warm up GPU clocks before timing variant 0 so cold boost doesn't skew selection
    for (int w = 0; w < 10; w++) launchAttn(0, useFp8Attn, outFp16, L, stream);
    BW_CHECK_CUDA(cudaStreamSynchronize(stream));

    cudaEvent_t e0 = nullptr, e1 = nullptr;
    BW_CHECK_CUDA(cudaEventCreate(&e0));
    BW_CHECK_CUDA(cudaEventCreate(&e1));
    float bestMs = 1e9f;
    int bestV = 0;
    for (int v = 0; v < 4; v++) {
      for (int w = 0; w < 5; w++) launchAttn(v, useFp8Attn, outFp16, L, stream);
      BW_CHECK_CUDA(cudaStreamSynchronize(stream));
      cudaGraph_t g = nullptr;
      cudaGraphExec_t inst = nullptr;
      BW_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      for (int r = 0; r < 20; r++) launchAttn(v, useFp8Attn, outFp16, L, stream);
      BW_CHECK_CUDA(cudaStreamEndCapture(stream, &g));
      BW_CHECK_CUDA(cudaGraphInstantiate(&inst, g, nullptr, nullptr, 0));
      BW_CHECK_CUDA(cudaGraphLaunch(inst, stream));
      BW_CHECK_CUDA(cudaStreamSynchronize(stream));
      BW_CHECK_CUDA(cudaEventRecord(e0, stream));
      for (int r = 0; r < 5; r++) BW_CHECK_CUDA(cudaGraphLaunch(inst, stream));
      BW_CHECK_CUDA(cudaEventRecord(e1, stream));
      BW_CHECK_CUDA(cudaEventSynchronize(e1));
      float ms = 0.0f;
      BW_CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
      if (ms < bestMs) { bestMs = ms; bestV = v; }
      BW_CHECK_CUDA(cudaGraphExecDestroy(inst));
      BW_CHECK_CUDA(cudaGraphDestroy(g));
    }
    attnVariant = bestV;
    g_attnVariantCache[cacheKey] = bestV;
    BW_CHECK_CUDA(cudaEventDestroy(e0));
    BW_CHECK_CUDA(cudaEventDestroy(e1));
  }

  void enqueueChunk(int chunkIdx, cudaStream_t s) {
    const int bOff = chunkIdx * microB;

    // 0. Extract mask if HAS_MASK
    if (hasMask) {
      if (inputsUseNHWC) extractMaskKernel<true> <<<microB, 256, 0, s>>>(d_in_spatial, d_mask_u8, d_mask_bits, d_mask_sum, bOff, microB);
      else               extractMaskKernel<false><<<microB, 256, 0, s>>>(d_in_spatial, d_mask_u8, d_mask_bits, d_mask_sum, bOff, microB);
    }

    // 1. Stem: pack 3x3 spatial + global -> d_scratch [Mp, 256] FP16 -> FP16 GEMM -> d_h_chunk [Mp, C]
    if (inputsUseNHWC) {
      if (hasMask) stemPackKernel<true,  true> <<<Mp, 256, 0, s>>>(d_in_spatial, d_in_global, d_mask_u8, d_scratch, bOff, microB, Mp);
      else         stemPackKernel<true,  false><<<Mp, 256, 0, s>>>(d_in_spatial, d_in_global, nullptr,   d_scratch, bOff, microB, Mp);
    } else {
      if (hasMask) stemPackKernel<false, true> <<<Mp, 256, 0, s>>>(d_in_spatial, d_in_global, d_mask_u8, d_scratch, bOff, microB, Mp);
      else         stemPackKernel<false, false><<<Mp, 256, 0, s>>>(d_in_spatial, d_in_global, nullptr,   d_scratch, bOff, microB, Mp);
    }
    plan_stem_fp16.run(lt, ws, wsSize, d_scratch, d_w_stem, d_h_chunk, s);

    // 2. Trunk Layers
    dim3 gridRms((Mp + 3) / 4);
    dim3 gridSwi(Mp);
    dim3 gridFfn(Mp / 128, FFN_DIM / 64);

    for (int i = 0; i < nLayers; i++) {
      const auto& L = layers[i];

      // --- Attention Block ---
      if (L.qkv_q == ProjQuant::INT8) {
        if (C_DIM == 256) rmsnormQuantKernel<256, 2><<<gridRms, 256, 0, s>>>(d_h_chunk, L.norm1_gamma, d_qbuf, nullptr, d_row_scale, M, Mp, L.norm1_eps, 0.0f, 0.0f);
        else              rmsnormQuantKernel<384, 2><<<gridRms, 384, 0, s>>>(d_h_chunk, L.norm1_gamma, d_qbuf, nullptr, d_row_scale, M, Mp, L.norm1_eps, 0.0f, 0.0f);
        dim3 gridQkv(Mp / 128, (3 * C_DIM) / 128);
        if (C_DIM == 256) fusedInt8GemmKernel<256, false><<<gridQkv, 256, 0, s>>>(reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_qkv), reinterpret_cast<const float*>(L.s_qkv), d_scratch, M, 3 * 256);
        else              fusedInt8GemmKernel<384, false><<<gridQkv, 256, 0, s>>>(reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_qkv), reinterpret_cast<const float*>(L.s_qkv), d_scratch, M, 3 * 384);
      } else {
        if (C_DIM == 256) rmsnormQuantKernel<256, 0><<<gridRms, 256, 0, s>>>(d_h_chunk, L.norm1_gamma, d_qbuf, d_sbuf, nullptr, M, Mp, L.norm1_eps, 0.0f, 0.0f);
        else              rmsnormQuantKernel<384, 0><<<gridRms, 384, 0, s>>>(d_h_chunk, L.norm1_gamma, d_qbuf, d_sbuf, nullptr, M, Mp, L.norm1_eps, 0.0f, 0.0f);
        plan_qkv_mx8.run(lt, ws, wsSize, d_qbuf, d_sbuf, L.w_qkv, L.s_qkv, d_scratch, d_scratch, L.alpha_qkv, s);
      }

      if (L.out_q == ProjQuant::INT8) {
        launchAttn(attnVariant, false, true, L, s); // writes FP16 [Mp, C] into d_qbuf
        if (C_DIM == 256) {
          fp16ToInt8RowQuantKernel<256><<<Mp, 256, 0, s>>>(reinterpret_cast<const half*>(d_qbuf), reinterpret_cast<int8_t*>(d_scratch), d_row_scale, M, Mp);
          fusedInt8GemmKernel<256, true><<<dim3(Mp / 128, 256 / 128), 256, 0, s>>>(reinterpret_cast<const int8_t*>(d_scratch), d_row_scale, reinterpret_cast<const int8_t*>(L.w_out), reinterpret_cast<const float*>(L.s_out), d_h_chunk, M, 256);
        } else {
          fp16ToInt8RowQuantKernel<384><<<Mp, 256, 0, s>>>(reinterpret_cast<const half*>(d_qbuf), reinterpret_cast<int8_t*>(d_scratch), d_row_scale, M, Mp);
          fusedInt8GemmKernel<384, true><<<dim3(Mp / 128, 384 / 128), 256, 0, s>>>(reinterpret_cast<const int8_t*>(d_scratch), d_row_scale, reinterpret_cast<const int8_t*>(L.w_out), reinterpret_cast<const float*>(L.s_out), d_h_chunk, M, 384);
        }
      } else {
        launchAttn(attnVariant, useFp8Attn, false, L, s); // writes MXFP8 into d_qbuf, d_sbuf
        plan_out_mx8.run(lt, ws, wsSize, d_qbuf, d_sbuf, L.w_out, L.s_out, d_h_chunk, d_h_chunk, L.alpha_out, s);
      }

      // --- FFN Block ---
      if (L.ug_q == ProjQuant::INT8) {
        if (C_DIM == 256) rmsnormQuantKernel<256, 2><<<gridRms, 256, 0, s>>>(d_h_chunk, L.norm2_gamma, d_qbuf, nullptr, d_row_scale, M, Mp, L.norm2_eps, 0.0f, 0.0f);
        else              rmsnormQuantKernel<384, 2><<<gridRms, 384, 0, s>>>(d_h_chunk, L.norm2_gamma, d_qbuf, nullptr, d_row_scale, M, Mp, L.norm2_eps, 0.0f, 0.0f);

        if (L.down_q == ProjQuant::INT8) {
          // Fused Dual-FFN INT8 -> FP16 [Mp, FFN] in d_scratch -> INT8 quant in d_qbuf -> Fused INT8 DOWN+Res
          if (C_DIM == 256) {
            fusedDualFfnInt8Kernel<256, 768, true><<<gridFfn, 256, 0, s>>>(reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_ug), reinterpret_cast<const float*>(L.s_ug), nullptr, nullptr, d_scratch, M, L.clip);
            fp16ToInt8RowQuantKernel<768><<<Mp, 256, 0, s>>>(d_scratch, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, M, Mp);
            fusedInt8GemmKernel<768, true><<<dim3(Mp / 128, 256 / 128), 256, 0, s>>>(reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_down), reinterpret_cast<const float*>(L.s_down), d_h_chunk, M, 256);
          } else {
            fusedDualFfnInt8Kernel<384, 1024, true><<<gridFfn, 256, 0, s>>>(reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_ug), reinterpret_cast<const float*>(L.s_ug), nullptr, nullptr, d_scratch, M, L.clip);
            fp16ToInt8RowQuantKernel<1024><<<Mp, 256, 0, s>>>(d_scratch, reinterpret_cast<int8_t*>(d_qbuf), d_row_scale, M, Mp);
            fusedInt8GemmKernel<1024, true><<<dim3(Mp / 128, 384 / 128), 256, 0, s>>>(reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_down), reinterpret_cast<const float*>(L.s_down), d_h_chunk, M, 384);
          }
        } else {
          // Fused Dual-FFN INT8 -> direct MXFP8 in d_scratch -> cuBLASLt MXFP8 DOWN+Res (ZERO intermediate buffer!)
          uint8_t* p_q = reinterpret_cast<uint8_t*>(d_scratch);
          uint8_t* p_s = p_q + (size_t)Mp * FFN_DIM;
          if (C_DIM == 256) fusedDualFfnInt8Kernel<256, 768,  false><<<gridFfn, 256, 0, s>>>(reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_ug), reinterpret_cast<const float*>(L.s_ug), p_q, p_s, nullptr, M, L.clip);
          else              fusedDualFfnInt8Kernel<384, 1024, false><<<gridFfn, 256, 0, s>>>(reinterpret_cast<const int8_t*>(d_qbuf), d_row_scale, reinterpret_cast<const int8_t*>(L.w_ug), reinterpret_cast<const float*>(L.s_ug), p_q, p_s, nullptr, M, L.clip);
          plan_dn_mx8.run(lt, ws, wsSize, p_q, p_s, L.w_down, L.s_down, d_h_chunk, d_h_chunk, L.alpha_down, s);
        }
      } else if (L.ug_q == ProjQuant::NVFP4) {
        // C=384 NVFP4 Fused Dual-FFN path
        rmsnormQuantKernel<384, 1><<<gridRms, 384, 0, s>>>(
          d_h_chunk, L.norm2_gamma, d_qbuf, d_sbuf, nullptr, M, Mp, L.norm2_eps, inv_gA_norm / 6.0f, inv_gA_norm);
        uint8_t* p_q = reinterpret_cast<uint8_t*>(d_scratch);
        uint8_t* p_s = p_q + (size_t)Mp * 1024;
        if (L.down_q == ProjQuant::NVFP4) {
          fusedDualFfnNvfp4Kernel<true><<<gridFfn, 256, 0, s>>>(
            d_qbuf, d_sbuf, L.w_ug, reinterpret_cast<const uint8_t*>(L.s_ug), p_q, p_s, M,
            L.alpha_ug, L.clip, inv_gA_prod / 6.0f, inv_gA_prod);
          plan_dn_nv4.run(lt, ws, wsSize, p_q, p_s, L.w_down, L.s_down, d_h_chunk, d_h_chunk, L.alpha_down, s);
        } else {
          fusedDualFfnNvfp4Kernel<false><<<gridFfn, 256, 0, s>>>(
            d_qbuf, d_sbuf, L.w_ug, reinterpret_cast<const uint8_t*>(L.s_ug), p_q, p_s, M,
            L.alpha_ug, L.clip, 0.0f, 0.0f);
          plan_dn_mx8.run(lt, ws, wsSize, p_q, p_s, L.w_down, L.s_down, d_h_chunk, d_h_chunk, L.alpha_down, s);
        }
      } else {
        // MXFP8 UP+GATE path
        if (C_DIM == 256) rmsnormQuantKernel<256, 0><<<gridRms, 256, 0, s>>>(d_h_chunk, L.norm2_gamma, d_qbuf, d_sbuf, nullptr, M, Mp, L.norm2_eps, 0.0f, 0.0f);
        else              rmsnormQuantKernel<384, 0><<<gridRms, 384, 0, s>>>(d_h_chunk, L.norm2_gamma, d_qbuf, d_sbuf, nullptr, M, Mp, L.norm2_eps, 0.0f, 0.0f);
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

    // 3. Final TrunkTip BN+Act -> Combined TF32 1x1 Conv (p1+g1+v1) -> PolicyHead & ValueHead
    float* d_tip = reinterpret_cast<float*>(d_scratch);
    float* d_pgv = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_scratch) + (size_t)Mp * 2048);
    {
      const size_t total = (size_t)M * (size_t)C_DIM;
      const int blocks = (int)((total + 255) / 256);
      if (hasMask) trunkTipBnActKernel<true> <<<blocks, 256, 0, s>>>(d_h_chunk, d_mask_u8, d_tip, d_tip_scale, d_tip_bias, M, C_DIM, tipAct);
      else         trunkTipBnActKernel<false><<<blocks, 256, 0, s>>>(d_h_chunk, nullptr,   d_tip, d_tip_scale, d_tip_bias, M, C_DIM, tipAct);
    }
    plan_head_fp32.run(lt, ws, wsSize, d_tip, d_w_pgv, d_pgv, s);

    if (hasMask) {
      policyHeadKernel<true><<<microB, 256, 0, s>>>(
        d_pgv, d_mask_u8, d_mask_sum, d_g1_scale, d_g1_bias, d_w_gpool_bias,
        d_p1_scale, d_p1_bias, d_w_p2, d_w_gpool_pass,
        d_out_policy, bOff, p1, g1, PGV, g1Act, p1Act);
      valueHeadKernel<true><<<microB, 256, 0, s>>>(
        d_pgv, d_mask_u8, d_mask_sum, d_v1_scale, d_v1_bias, d_w_own,
        d_w_v2, d_b_v2, d_w_v3, d_b_v3, d_w_sv3, d_b_sv3,
        d_out_value, d_out_scoreValue, d_out_ownership,
        bOff, p1 + g1, v1, v2, numVal, numScoreVal, PGV, v1Act, v2Act);
    } else {
      policyHeadKernel<false><<<microB, 256, 0, s>>>(
        d_pgv, nullptr, nullptr, d_g1_scale, d_g1_bias, d_w_gpool_bias,
        d_p1_scale, d_p1_bias, d_w_p2, d_w_gpool_pass,
        d_out_policy, bOff, p1, g1, PGV, g1Act, p1Act);
      valueHeadKernel<false><<<microB, 256, 0, s>>>(
        d_pgv, nullptr, nullptr, d_v1_scale, d_v1_bias, d_w_own,
        d_w_v2, d_b_v2, d_w_v3, d_b_v3, d_w_sv3, d_b_sv3,
        d_out_value, d_out_scoreValue, d_out_ownership,
        bOff, p1 + g1, v1, v2, numVal, numScoreVal, PGV, v1Act, v2Act);
    }
  }

  void init(
    int gpuIdx_, int batchSize, bool inputsUseNHWC_, bool hasMask_,
    BlackwellMode reqMode, const HostModelData& model, const BwqFileData* bwq
  ) {
    gpuIdx = gpuIdx_;
    BW_CHECK_CUDA(cudaSetDevice(gpuIdx));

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
      throw std::runtime_error("BlackwellFullEngine: only (C=384,H=12,FFN=1024) and (C=256,H=8,FFN=768) are supported");
    }

    // Unified default: perf_int8_mx8 (zero-calibration, PERFECT <= 0.005 on both C=256 and C=384, with or without QKNorm/clip)
    if (reqMode == BlackwellMode::AUTO) {
      mode = BlackwellMode::PERF_INT8_MX8;
    } else {
      mode = reqMode;
    }
    if (C_DIM == 256 && (mode == BlackwellMode::PERF_DN_NVFP4 || mode == BlackwellMode::PERF_HYB16_NVFP4 ||
                         mode == BlackwellMode::PERF_HYB20_NVFP4 || mode == BlackwellMode::HYB_FFN_NVFP4 ||
                         mode == BlackwellMode::HYB_FFN_NVFP4_FP8A)) {
      throw std::runtime_error("BlackwellFullEngine: NVFP4 modes are only supported on C=384 clipped models; use perf_int8_mx8, int8, or mxfp8 for C=256");
    }

    useFp8Attn = (mode == BlackwellMode::HYB_FFN_NVFP4_FP8A ||
                  mode == BlackwellMode::PERF_INT8_MX8_FP8A ||
                  mode == BlackwellMode::MXFP8_FP8A);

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
      throw std::runtime_error("BlackwellFullEngine: unsupported head channel dimensions");
    }

    if (totalB > 64 && (totalB % 64) == 0) {
      microB = 64;
      nChunks = totalB / 64;
    } else {
      microB = totalB;
      nChunks = 1;
    }
    M = microB * 225;
    Mp = ((M + 127) / 128) * 128;

    BW_CHECK_LT(cublasLtCreate(&lt));
    BW_CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    BW_CHECK_CUDA(cudaMalloc(&ws, wsSize));
    ownedDevicePtrs.push_back(ws);

    auto allocZero = [&](size_t bytes) -> void* {
      void* p = nullptr;
      BW_CHECK_CUDA(cudaMalloc(&p, bytes));
      ownedDevicePtrs.push_back(p);
      BW_CHECK_CUDA(cudaMemset(p, 0, bytes));
      return p;
    };

    d_in_spatial     = static_cast<float*>(allocZero((size_t)totalB * 22 * 225 * sizeof(float)));
    d_in_global      = static_cast<float*>(allocZero((size_t)totalB * 39 * sizeof(float)));
    d_out_policy     = static_cast<float*>(allocZero((size_t)totalB * 226 * sizeof(float)));
    d_out_value      = static_cast<float*>(allocZero((size_t)totalB * numVal * sizeof(float)));
    d_out_scoreValue = static_cast<float*>(allocZero((size_t)totalB * numScoreVal * sizeof(float)));
    d_out_ownership  = static_cast<float*>(allocZero((size_t)totalB * 225 * sizeof(float)));

    if (hasMask) {
      d_mask_u8   = static_cast<uint8_t*>(allocZero((size_t)Mp));
      d_mask_bits = static_cast<uint32_t*>(allocZero((size_t)microB * 8 * sizeof(uint32_t)));
      d_mask_sum  = static_cast<float*>(allocZero((size_t)microB * sizeof(float)));
    }

    d_h_chunk   = static_cast<half*>(allocZero((size_t)Mp * (size_t)C_DIM * sizeof(half)));
    d_scratch   = static_cast<half*>(allocZero((size_t)Mp * 2048 * sizeof(half))); // Mp * 4096 B
    d_qbuf      = static_cast<uint8_t*>(allocZero((size_t)Mp * (size_t)std::max(C_DIM * 2, FFN_DIM)));
    d_sbuf      = static_cast<uint8_t*>(allocZero((size_t)(Mp / 128) * 16 * 512));
    d_row_scale = static_cast<float*>(allocZero((size_t)Mp * sizeof(float)));

    // Stem & Head weights
    d_w_stem    = allocAndUploadHalf(model.wStem, ownedDevicePtrs);
    d_tip_scale = allocAndUpload(model.tipScale, ownedDevicePtrs);
    d_tip_bias  = allocAndUpload(model.tipBias, ownedDevicePtrs);

    std::vector<float> wPgv((size_t)PGV * (size_t)C_DIM);
    std::memcpy(wPgv.data(), model.wP1.data(), (size_t)p1 * (size_t)C_DIM * sizeof(float));
    std::memcpy(wPgv.data() + (size_t)p1 * (size_t)C_DIM, model.wG1.data(), (size_t)g1 * (size_t)C_DIM * sizeof(float));
    std::memcpy(wPgv.data() + (size_t)(p1 + g1) * (size_t)C_DIM, model.wV1.data(), (size_t)v1 * (size_t)C_DIM * sizeof(float));
    d_w_pgv = allocAndUpload(wPgv, ownedDevicePtrs);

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

    const bool hasValidBwq = (bwq != nullptr && bwq->loaded &&
                              (int)bwq->numLayers == nLayers &&
                              (int)bwq->trunkChannels == C_DIM &&
                              (int)bwq->ffnChannels == FFN_DIM);

    bool needQkvMx8 = false, needOutMx8 = false, needUgMx8 = false, needDnMx8 = false, needDnNv4 = false;
    layers.resize((size_t)nLayers);

    for (int i = 0; i < nLayers; i++) {
      const HostLayerDesc& src = model.layers[(size_t)i];
      DeviceLayerWeights& dst = layers[(size_t)i];
      dst.norm1_gamma  = allocAndUploadHalf(src.norm1Gamma, ownedDevicePtrs);
      dst.norm1_eps    = src.norm1Eps;
      dst.q_gamma      = src.useQKNorm ? allocAndUploadHalf(src.qGamma, ownedDevicePtrs) : nullptr;
      dst.q_eps        = src.qEps;
      dst.k_gamma      = src.useQKNorm ? allocAndUploadHalf(src.kGamma, ownedDevicePtrs) : nullptr;
      dst.k_eps        = src.kEps;
      dst.rope_cos_sin = allocAndUploadHalf2(src.ropeCosSin, ownedDevicePtrs);
      dst.norm2_gamma  = allocAndUploadHalf(src.norm2Gamma, ownedDevicePtrs);
      dst.norm2_eps    = src.norm2Eps;
      dst.clip         = src.swigluClip;

      ProjQuant qQkv = ProjQuant::MXFP8, qOut = ProjQuant::MXFP8;
      ProjQuant qUg  = ProjQuant::MXFP8, qDn  = ProjQuant::MXFP8;

      if (mode == BlackwellMode::INT8) {
        qQkv = ProjQuant::INT8; qOut = ProjQuant::INT8; qUg = ProjQuant::INT8; qDn = ProjQuant::INT8;
      } else if (mode == BlackwellMode::PERF_INT8_MX8 || mode == BlackwellMode::PERF_INT8_MX8_FP8A) {
        qQkv = ProjQuant::INT8; qOut = ProjQuant::MXFP8; qUg = ProjQuant::INT8; qDn = ProjQuant::MXFP8;
      } else if (mode == BlackwellMode::MXFP8 || mode == BlackwellMode::MXFP8_FP8A) {
        // all MXFP8
      } else if (mode == BlackwellMode::PERF_DN_NVFP4) {
        qDn = ProjQuant::NVFP4;
      } else if (mode == BlackwellMode::PERF_HYB16_NVFP4) {
        if (i >= 8 && i < 24) qUg = ProjQuant::NVFP4;
        qDn = ProjQuant::NVFP4;
      } else if (mode == BlackwellMode::PERF_HYB20_NVFP4) {
        if (i >= 6 && i < 26) qUg = ProjQuant::NVFP4;
        qDn = ProjQuant::NVFP4;
      } else {
        qUg = ProjQuant::NVFP4; qDn = ProjQuant::NVFP4;
      }

      dst.qkv_q = qQkv; dst.out_q = qOut; dst.ug_q = qUg; dst.down_q = qDn;

      // Pack QKV
      if (qQkv == ProjQuant::INT8) {
        packMatrixInt8OnGpu(src.wQkv, 3 * C_DIM, C_DIM, dst.w_qkv, dst.s_qkv, ownedDevicePtrs, stream);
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

      // Pack UG
      if (qUg == ProjQuant::INT8) {
        packMatrixInt8OnGpu(src.wUg, 2 * FFN_DIM, C_DIM, dst.w_ug, dst.s_ug, ownedDevicePtrs, stream);
      } else if (qUg == ProjQuant::NVFP4) {
        if (hasValidBwq) {
          dst.w_ug = allocAndUpload(bwq->layers[(size_t)i].w_ug, ownedDevicePtrs);
          dst.s_ug = allocAndUpload(bwq->layers[(size_t)i].s_ug, ownedDevicePtrs);
          dst.alpha_ug = bwq->layers[(size_t)i].g_ug / inv_gA_norm;
          usedBwq = true;
        } else {
          float gW = packMatrixNvfp4RtnOnGpu(src.wUg, 2 * FFN_DIM, C_DIM, dst.w_ug, dst.s_ug, ownedDevicePtrs, stream);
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
        if (hasValidBwq) {
          dst.w_down = allocAndUpload(bwq->layers[(size_t)i].w_dn, ownedDevicePtrs);
          dst.s_down = allocAndUpload(bwq->layers[(size_t)i].s_dn, ownedDevicePtrs);
          dst.alpha_down = bwq->layers[(size_t)i].g_dn / inv_gA_prod;
          usedBwq = true;
        } else {
          float gW = packMatrixNvfp4RtnOnGpu(src.wDown, C_DIM, FFN_DIM, dst.w_down, dst.s_down, ownedDevicePtrs, stream);
          dst.alpha_down = gW / inv_gA_prod;
        }
      } else {
        needDnMx8 = true; dst.alpha_down = 1.0f;
        packMatrixMxfp8OnGpu(src.wDown, C_DIM, FFN_DIM, dst.w_down, dst.s_down, ownedDevicePtrs, stream);
      }
    }

    // Autotune only cuBLASLt plans actually used by this mode
    void *dW = nullptr, *dSW = nullptr;
    BW_CHECK_CUDA(cudaMalloc(&dW, 4 * 1024 * 1024));
    BW_CHECK_CUDA(cudaMalloc(&dSW, 1 * 1024 * 1024));
    BW_CHECK_CUDA(cudaMemset(dW, 0, 4 * 1024 * 1024));
    BW_CHECK_CUDA(cudaMemset(dSW, 127, 1 * 1024 * 1024));

    try {
      plan_stem_fp16.init(gpuIdx, lt, ws, wsSize, Mp, C_DIM, 256, CUDA_R_16F, d_scratch, d_w_stem, d_h_chunk);
      float* d_tip = reinterpret_cast<float*>(d_scratch);
      float* d_pgv = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_scratch) + (size_t)Mp * 2048);
      plan_head_fp32.init(gpuIdx, lt, ws, wsSize, M, PGV, C_DIM, CUDA_R_32F, d_tip, d_w_pgv, d_pgv, CUBLAS_COMPUTE_32F_FAST_TF32);

      if (needQkvMx8) plan_qkv_mx8.init(gpuIdx, lt, ws, wsSize, Mp, 3 * C_DIM,   C_DIM,   false, 0.0f, d_qbuf, dW, d_sbuf, dSW, d_scratch);
      if (needOutMx8) plan_out_mx8.init(gpuIdx, lt, ws, wsSize, Mp, C_DIM,       C_DIM,   false, 1.0f, d_qbuf, dW, d_sbuf, dSW, d_h_chunk);
      if (needUgMx8)  plan_ug_mx8.init (gpuIdx, lt, ws, wsSize, Mp, 2 * FFN_DIM, C_DIM,   false, 0.0f, d_qbuf, dW, d_sbuf, dSW, d_scratch);
      if (needDnMx8)  plan_dn_mx8.init (gpuIdx, lt, ws, wsSize, Mp, C_DIM,       FFN_DIM, false, 1.0f, d_qbuf, dW, d_sbuf, dSW, d_h_chunk);
      if (needDnNv4)  plan_dn_nv4.init (gpuIdx, lt, ws, wsSize, Mp, C_DIM,       FFN_DIM, true,  1.0f, d_qbuf, dW, d_sbuf, dSW, d_h_chunk);
    } catch (...) {
      cudaFree(dW);
      cudaFree(dSW);
      throw;
    }
    BW_CHECK_CUDA(cudaFree(dW));
    BW_CHECK_CUDA(cudaFree(dSW));

    // Autotune MegaAttn-V3 CTA/warp config (if hasMask, seed valid mask bits so autotune doesn't short-circuit!)
    if (hasMask) {
      std::vector<uint32_t> ones((size_t)microB * 8, 0xffffffffu);
      BW_CHECK_CUDA(cudaMemcpy(d_mask_bits, ones.data(), ones.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    autotuneAttn();

    // Warmup once outside capture, then capture ENTIRE network into ONE single CUDA Graph!
    for (int c = 0; c < nChunks; c++) enqueueChunk(c, stream);
    BW_CHECK_CUDA(cudaStreamSynchronize(stream));

    BW_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int c = 0; c < nChunks; c++) enqueueChunk(c, stream);
    BW_CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    BW_CHECK_CUDA(cudaGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));

    BW_CHECK_CUDA(cudaGraphLaunch(graphExec, stream));
    BW_CHECK_CUDA(cudaStreamSynchronize(stream));
  }

  void destroy() noexcept {
    if (graphExec) { (void)cudaGraphExecDestroy(graphExec); graphExec = nullptr; }
    if (graph)     { (void)cudaGraphDestroy(graph);         graph = nullptr; }
    plan_stem_fp16.destroy();
    plan_head_fp32.destroy();
    plan_qkv_mx8.destroy();
    plan_out_mx8.destroy();
    plan_ug_mx8.destroy();
    plan_dn_mx8.destroy();
    plan_dn_nv4.destroy();
    for (void* p : ownedDevicePtrs) {
      if (p) (void)cudaFree(p);
    }
    ownedDevicePtrs.clear();
    if (stream) { (void)cudaStreamDestroy(stream); stream = nullptr; }
    if (lt)     { (void)cublasLtDestroy(lt);       lt = nullptr; }
  }

  ~BlackwellFullEngineImpl() { destroy(); }
};

// ============================================================================
// Public BlackwellFullEngine Wrapper
// ============================================================================

BlackwellFullEngine::BlackwellFullEngine() : impl(new BlackwellFullEngineImpl()) {}
BlackwellFullEngine::~BlackwellFullEngine() { delete impl; impl = nullptr; }

void BlackwellFullEngine::init(
  int gpuIdx, int batchSize, bool inputsUseNHWC, bool hasMask,
  BlackwellMode mode, const HostModelData& model, const BwqFileData* bwq
) {
  impl->init(gpuIdx, batchSize, inputsUseNHWC, hasMask, mode, model, bwq);
}

void BlackwellFullEngine::uploadInputsAsync(
  int actualBatchSize, const float* hostSpatial, const float* hostGlobal
) {
  BW_CHECK_CUDA(cudaMemcpyAsync(
    impl->d_in_spatial, hostSpatial,
    (size_t)actualBatchSize * 22 * 225 * sizeof(float),
    cudaMemcpyHostToDevice, impl->stream));
  BW_CHECK_CUDA(cudaMemcpyAsync(
    impl->d_in_global, hostGlobal,
    (size_t)actualBatchSize * 39 * sizeof(float),
    cudaMemcpyHostToDevice, impl->stream));
}

void BlackwellFullEngine::launchGraphAsync() {
  BW_CHECK_CUDA(cudaGraphLaunch(impl->graphExec, impl->stream));
}

void BlackwellFullEngine::poisonDeviceOutputsAsync(int actualBatchSize) {
  BW_CHECK_CUDA(cudaMemsetAsync(impl->d_out_policy, 0xFF, (size_t)actualBatchSize * 226 * sizeof(float), impl->stream));
  BW_CHECK_CUDA(cudaMemsetAsync(impl->d_out_value, 0xFF, (size_t)actualBatchSize * impl->numVal * sizeof(float), impl->stream));
  BW_CHECK_CUDA(cudaMemsetAsync(impl->d_out_scoreValue, 0xFF, (size_t)actualBatchSize * impl->numScoreVal * sizeof(float), impl->stream));
  BW_CHECK_CUDA(cudaMemsetAsync(impl->d_out_ownership, 0xFF, (size_t)actualBatchSize * 225 * sizeof(float), impl->stream));
}

void BlackwellFullEngine::downloadOutputsAsync(
  int actualBatchSize,
  float* hostPolicy, float* hostValue, float* hostScoreValue, float* hostOwnership
) {
  BW_CHECK_CUDA(cudaMemcpyAsync(hostPolicy, impl->d_out_policy, (size_t)actualBatchSize * 226 * sizeof(float), cudaMemcpyDeviceToHost, impl->stream));
  BW_CHECK_CUDA(cudaMemcpyAsync(hostValue, impl->d_out_value, (size_t)actualBatchSize * impl->numVal * sizeof(float), cudaMemcpyDeviceToHost, impl->stream));
  BW_CHECK_CUDA(cudaMemcpyAsync(hostScoreValue, impl->d_out_scoreValue, (size_t)actualBatchSize * impl->numScoreVal * sizeof(float), cudaMemcpyDeviceToHost, impl->stream));
  BW_CHECK_CUDA(cudaMemcpyAsync(hostOwnership, impl->d_out_ownership, (size_t)actualBatchSize * 225 * sizeof(float), cudaMemcpyDeviceToHost, impl->stream));
}

void BlackwellFullEngine::runFullIO(
  int actualBatchSize,
  const float* hostSpatial, const float* hostGlobal,
  float* hostPolicy, float* hostValue, float* hostScoreValue, float* hostOwnership
) {
  uploadInputsAsync(actualBatchSize, hostSpatial, hostGlobal);
  launchGraphAsync();
  downloadOutputsAsync(actualBatchSize, hostPolicy, hostValue, hostScoreValue, hostOwnership);
  synchronizeStream();
}

void BlackwellFullEngine::synchronizeStream() { BW_CHECK_CUDA(cudaStreamSynchronize(impl->stream)); }
cudaStream_t BlackwellFullEngine::getStream() const { return impl->stream; }
int BlackwellFullEngine::getMaxBatchSize() const { return impl->totalB; }
int BlackwellFullEngine::getAttnVariant() const { return impl->attnVariant; }
const char* BlackwellFullEngine::getAttnVariantName() const {
  static const char* kNames[4] = {"QS1_W5", "QS1_W8", "QS2_W8", "QS2_W4"};
  int v = impl->attnVariant;
  return (v >= 0 && v < 4) ? kNames[v] : "UNKNOWN";
}
BlackwellMode BlackwellFullEngine::getMode() const { return impl->mode; }
bool BlackwellFullEngine::usesBwqWeights() const { return impl->usedBwq; }
bool BlackwellFullEngine::isMasked() const { return impl->hasMask; }

} // namespace bw
