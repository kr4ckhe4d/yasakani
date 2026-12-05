// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Minimal CUDA FP8 shim for AMD ROCm HIP (-DYSKN_HIP=ON).
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

#ifndef YSKN_HIP_FP8_CVT
#define YSKN_HIP_FP8_CVT
enum __nv_fp8_interpretation_t { __NV_E4M3 = 0, __NV_E5M2 = 1 };
enum __nv_saturation_t { __NV_NOSAT = 0, __NV_SATFINITE = 1 };
typedef unsigned char __nv_fp8_storage_t;
typedef unsigned short __nv_fp8x2_storage_t;
// float -> E4M3, round to nearest even, saturate to +-448.
__host__ __device__ __forceinline__ __nv_fp8_storage_t __nv_cvt_float_to_fp8(float f, __nv_saturation_t, __nv_fp8_interpretation_t) {
  uint32_t u; __builtin_memcpy(&u, &f, 4);
  const unsigned s = (u >> 31) << 7;
  float a = fabsf(f);
  if (!(a == a)) return static_cast<__nv_fp8_storage_t>(s | 0x7Fu);   // NaN
  if (a >= 448.0f) return static_cast<__nv_fp8_storage_t>(s | 0x7Eu); // satfinite
  if (a < 0.015625f) {                                                  // subnormal range: step 2^-9
    const float q = rintf(a * 512.0f);                                  // 0..8 (8 = smallest normal)
    return static_cast<__nv_fp8_storage_t>(s | static_cast<unsigned>(q));
  }
  uint32_t ua; __builtin_memcpy(&ua, &a, 4);
  // keep 3 mantissa bits with RNE
  const uint32_t lsb = (ua >> 20) & 1u;
  ua += 0x7FFFFu + lsb;
  const int e = static_cast<int>((ua >> 23) & 0xFFu) - 127 + 7;
  const unsigned m = (ua >> 20) & 7u;
  unsigned v = (static_cast<unsigned>(e) << 3) | m;
  if (v > 0x7Eu) v = 0x7Eu;
  return static_cast<__nv_fp8_storage_t>(s | v);
}

#endif

struct __nv_fp8_e4m3 {
  unsigned char __x;
  __host__ __device__ __nv_fp8_e4m3() = default;
  __host__ __device__ explicit __nv_fp8_e4m3(float f) : __x(__nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3)) {}
  __host__ __device__ explicit operator float() const {
    const unsigned s = (__x >> 7) & 1u;
    const unsigned e = (__x >> 3) & 15u;
    const unsigned m = __x & 7u;
    if (e == 0u) {
      const float v = static_cast<float>(m) * (1.0f / 512.0f);
      return s ? -v : v;
    }
    if (e == 15u && m == 7u) return __uint_as_float(0x7FC00000u);
    const unsigned fbits = (s << 31) | ((e + 120u) << 23) | (m << 20);
    return __uint_as_float(fbits);
  }
};

struct __nv_fp8_e5m2 {
  unsigned char __x;
  __host__ __device__ __nv_fp8_e5m2() = default;
};
