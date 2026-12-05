// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// CUDA FP4 (E2M1) / FP8 (E4M3) conversion intrinsics for AMD ROCm HIP (-DYSKN_HIP=ON), as used by the Qwen4 engine.
// Bit-exact software versions of __nv_cvt_* (round to nearest even, saturate to the largest finite value).
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include "cuda_fp8.h"

#ifndef YSKN_HIP_FP4_SHIM
#define YSKN_HIP_FP4_SHIM

enum __nv_fp4_interpretation_t { __NV_E2M1 = 0 };
typedef unsigned char __nv_fp4x2_storage_t;

// E2M1 nibble -> half bits. Values: 0, 0.5, 1, 1.5, 2, 3, 4, 6 (and negatives).
__host__ __device__ __forceinline__ unsigned short yskn_e2m1_to_half_bits(unsigned nib) {
  const unsigned s = (nib >> 3) & 1u, e = (nib >> 1) & 3u, m = nib & 1u;
  unsigned short h;
  if (e == 0u) h = m ? 0x3800u : 0u;                                   // 0.5 or 0
  else h = static_cast<unsigned short>(((e + 14u) << 10) | (m << 9)); // 2^(e-1) * (1 + m/2)
  return static_cast<unsigned short>(h | (s << 15));
}

// E4M3 byte -> half bits (exact: every E4M3 value is a normal or subnormal half).
__host__ __device__ __forceinline__ unsigned short yskn_e4m3_to_half_bits(unsigned b) {
  const unsigned s = (b >> 7) & 1u, e = (b >> 3) & 15u, m = b & 7u;
  unsigned short h;
  if (e == 15u && m == 7u) h = 0x7E00u;                                // NaN
  else if (e == 0u) {
    if (m == 0u) h = 0;
    else {                                                              // m * 2^-9, normalise
      int ex = -9; unsigned mm = m;
      while (!(mm & 8u)) { mm <<= 1; --ex; }
      // value = 1.(mm&7)/8 * 2^(ex+3)
      h = static_cast<unsigned short>(((ex + 3 + 15) << 10) | ((mm & 7u) << 7));
    }
  } else h = static_cast<unsigned short>(((e + 8u) << 10) | (m << 7));
  return static_cast<unsigned short>(h | (s << 15));
}

__host__ __device__ __forceinline__ __half2_raw __nv_cvt_fp4x2_to_halfraw2(__nv_fp4x2_storage_t x, __nv_fp4_interpretation_t) {
  const uint32_t bits = yskn_e2m1_to_half_bits(x & 15u) | (static_cast<uint32_t>(yskn_e2m1_to_half_bits((x >> 4) & 15u)) << 16);
  __half2_raw r; __builtin_memcpy(&r, &bits, 4);
  return r;
}

__host__ __device__ __forceinline__ __half_raw __nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t x, __nv_fp8_interpretation_t) {
  const unsigned short bits = yskn_e4m3_to_half_bits(x);
  __half_raw r; __builtin_memcpy(&r, &bits, 2);
  return r;
}

__host__ __device__ __forceinline__ __half2_raw __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t x, __nv_fp8_interpretation_t) {
  const uint32_t bits = yskn_e4m3_to_half_bits(x & 0xFFu) | (static_cast<uint32_t>(yskn_e4m3_to_half_bits((x >> 8) & 0xFFu)) << 16);
  __half2_raw r; __builtin_memcpy(&r, &bits, 4);
  return r;
}

// float -> E2M1, round to nearest even, saturate to +-6.
__host__ __device__ __forceinline__ unsigned yskn_float_to_e2m1(float f) {
  uint32_t u; __builtin_memcpy(&u, &f, 4);
  const unsigned s = (u >> 31) << 3;
  const float a = fabsf(f);
  unsigned v;
  // representable: 0 0.5 1 1.5 2 3 4 6 -> codes 0..7; midpoints round to even code
  if (!(a == a)) v = 7;
  else if (a <= 0.25f) v = 0;
  else if (a < 0.75f) v = 1;
  else if (a <= 1.25f) v = 2;
  else if (a < 1.75f) v = 3;
  else if (a <= 2.5f) v = 4;
  else if (a < 3.5f) v = 5;
  else if (a <= 5.0f) v = 6;
  else v = 7;
  return s | v;
}

__host__ __device__ __forceinline__ __nv_fp4x2_storage_t __nv_cvt_float2_to_fp4x2(float2 x, __nv_fp4_interpretation_t, int /*rounding*/) {
  return static_cast<__nv_fp4x2_storage_t>(yskn_float_to_e2m1(x.x) | (yskn_float_to_e2m1(x.y) << 4));
}

#ifndef cudaRoundNearest
#define cudaRoundNearest 0
#endif

#endif  // YSKN_HIP_FP4_SHIM
