// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 the YASAKANI authors
//
// Portable stand-ins for PTX mma.sync.aligned.m16n8k* on AMD Wave32 (HIP port of the Qwen4 engine).
// Each lane keeps exactly the PTX register fragments, so the surrounding CUDA code is unchanged:
//   groupID g = lane >> 2, t = lane & 3
//   A 16xK (row): a0 row g, a1 row g+8, a2 row g (upper K half), a3 row g+8 (upper K half)
//   B Kx8 (col):  b0 lower K half, b1 upper K half, column g
//   C/D 16x8:     c0,c1 row g cols 2t,2t+1; c2,c3 row g+8 cols 2t,2t+1
// The products are gathered with wave shuffles (correct, not fast). Hot kernels get native WMMA versions later.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <type_traits>

namespace yskn_hip_mma {

__device__ __forceinline__ uint32_t shfl_u32(uint32_t v, int src) { return static_cast<uint32_t>(__shfl(static_cast<int>(v), src, 32)); }
// Value of lane (lane & ~3) + TT (same quad) via DPP quad_perm: an ALU operand modifier, no LDS crossbar traffic.
template <int TT>
__device__ __forceinline__ uint32_t quad_bcast(uint32_t v) {
  return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), TT * 0x55, 0xF, 0xF, false));
}
// Butterfly within a quad: XM = 1 or 2.
template <int XM>
__device__ __forceinline__ int quad_xor(int v) {
  return __builtin_amdgcn_mov_dpp(v, XM == 1 ? 0xB1 : 0x4E, 0xF, 0xF, false);
}
__device__ __forceinline__ int sdot4(int a, int b, int c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1200__) || defined(__gfx1201__)
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
  int s = c;
  #pragma unroll
  for (int i = 0; i < 4; ++i) s += static_cast<int>(static_cast<signed char>(a >> (8 * i))) * static_cast<int>(static_cast<signed char>(b >> (8 * i)));
  return s;
#endif
}
__device__ __forceinline__ float bf16lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf16hi(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }
__device__ __forceinline__ float f16lo(uint32_t u) { return __half2float(__ushort_as_half(static_cast<unsigned short>(u & 0xFFFFu))); }
__device__ __forceinline__ float f16hi(uint32_t u) { return __half2float(__ushort_as_half(static_cast<unsigned short>(u >> 16))); }

// m16n8k16, 16-bit inputs (IsBf16 = bf16, else f16), f32 accumulate. d[4] += A * B.
template <bool IsBf16>
__device__ __forceinline__ void m16n8k16(float& d0, float& d1, float& d2, float& d3,
                                         uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  (void)g;
  auto step = [&](auto tt_c) {
    constexpr int tt = decltype(tt_c)::value;  // lane 4g+tt holds rows g / g+8, k = 2tt,2tt+1 (lo) and 2tt+8,2tt+9 (hi)
    const uint32_t A0 = quad_bcast<tt>(a0), A1 = quad_bcast<tt>(a1), A2 = quad_bcast<tt>(a2), A3 = quad_bcast<tt>(a3);
    const int lb0 = 4 * (2 * t) + tt, lb1 = 4 * (2 * t + 1) + tt;  // columns 2t and 2t+1
    const uint32_t B00 = shfl_u32(b0, lb0), B01 = shfl_u32(b1, lb0), B10 = shfl_u32(b0, lb1), B11 = shfl_u32(b1, lb1);
    auto lo = [](uint32_t u) { return IsBf16 ? bf16lo(u) : f16lo(u); };
    auto hi = [](uint32_t u) { return IsBf16 ? bf16hi(u) : f16hi(u); };
    s0 += lo(A0) * lo(B00) + hi(A0) * hi(B00) + lo(A2) * lo(B01) + hi(A2) * hi(B01);
    s1 += lo(A0) * lo(B10) + hi(A0) * hi(B10) + lo(A2) * lo(B11) + hi(A2) * hi(B11);
    s2 += lo(A1) * lo(B00) + hi(A1) * hi(B00) + lo(A3) * lo(B01) + hi(A3) * hi(B01);
    s3 += lo(A1) * lo(B10) + hi(A1) * hi(B10) + lo(A3) * lo(B11) + hi(A3) * hi(B11);
  };
  step(std::integral_constant<int, 0>{}); step(std::integral_constant<int, 1>{});
  step(std::integral_constant<int, 2>{}); step(std::integral_constant<int, 3>{});
  d0 += s0; d1 += s1; d2 += s2; d3 += s3;
}

// m16n8k32, s8 inputs, s32 accumulate.
__device__ __forceinline__ void m16n8k32_s8(int& d0, int& d1, int& d2, int& d3,
                                            uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  (void)g;
  auto step = [&](auto tt_c) {
    constexpr int tt = decltype(tt_c)::value;
    const int A0 = static_cast<int>(quad_bcast<tt>(a0)), A1 = static_cast<int>(quad_bcast<tt>(a1));
    const int A2 = static_cast<int>(quad_bcast<tt>(a2)), A3 = static_cast<int>(quad_bcast<tt>(a3));
    const int lb0 = 4 * (2 * t) + tt, lb1 = 4 * (2 * t + 1) + tt;
    const int B00 = static_cast<int>(shfl_u32(b0, lb0)), B01 = static_cast<int>(shfl_u32(b1, lb0));
    const int B10 = static_cast<int>(shfl_u32(b0, lb1)), B11 = static_cast<int>(shfl_u32(b1, lb1));
    s0 = sdot4(A0, B00, s0); s0 = sdot4(A2, B01, s0);
    s1 = sdot4(A0, B10, s1); s1 = sdot4(A2, B11, s1);
    s2 = sdot4(A1, B00, s2); s2 = sdot4(A3, B01, s2);
    s3 = sdot4(A1, B10, s3); s3 = sdot4(A3, B11, s3);
  };
  step(std::integral_constant<int, 0>{}); step(std::integral_constant<int, 1>{});
  step(std::integral_constant<int, 2>{}); step(std::integral_constant<int, 3>{});
  d0 += s0; d1 += s1; d2 += s2; d3 += s3;
}

// m16n8k8, tf32 inputs (f32 registers), f32 accumulate. A: a0 (g, t), a1 (g+8, t), a2 (g, t+4), a3 (g+8, t+4);
// B: b0 (k=t, n=g), b1 (k=t+4, n=g).
__device__ __forceinline__ void m16n8k8_tf32(float& d0, float& d1, float& d2, float& d3,
                                             uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  auto tf = [](uint32_t u) { return __uint_as_float(u & 0xFFFFE000u); };  // tf32: 10 mantissa bits
  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  (void)g;
  auto step = [&](auto tt_c) {
    constexpr int tt = decltype(tt_c)::value;
    const float A0 = tf(quad_bcast<tt>(a0)), A1 = tf(quad_bcast<tt>(a1)), A2 = tf(quad_bcast<tt>(a2)), A3 = tf(quad_bcast<tt>(a3));
    const int lb0 = 4 * (2 * t) + tt, lb1 = 4 * (2 * t + 1) + tt;
    const float B00 = tf(shfl_u32(b0, lb0)), B01 = tf(shfl_u32(b1, lb0)), B10 = tf(shfl_u32(b0, lb1)), B11 = tf(shfl_u32(b1, lb1));
    s0 += A0 * B00 + A2 * B01;
    s1 += A0 * B10 + A2 * B11;
    s2 += A1 * B00 + A3 * B01;
    s3 += A1 * B10 + A3 * B11;
  };
  step(std::integral_constant<int, 0>{}); step(std::integral_constant<int, 1>{});
  step(std::integral_constant<int, 2>{}); step(std::integral_constant<int, 3>{});
  d0 += s0; d1 += s1; d2 += s2; d3 += s3;
}

// M=1 (one live B column) form of m16n8k32_s8 for LNORD GEMV loops: each lane multiplies its own k slice (b = column 0 of
// its tig) into d[0] (row g) and d[2] (row g+8); n1_reduce sums the 4 lanes of a group before d is read.
__device__ __forceinline__ void n1_s8(int* d, const unsigned* a, uint2 b) {
  d[0] = sdot4(static_cast<int>(a[0]), static_cast<int>(b.x), d[0]);
  d[0] = sdot4(static_cast<int>(a[2]), static_cast<int>(b.y), d[0]);
  d[2] = sdot4(static_cast<int>(a[1]), static_cast<int>(b.x), d[2]);
  d[2] = sdot4(static_cast<int>(a[3]), static_cast<int>(b.y), d[2]);
}
__device__ __forceinline__ void n1_reduce(int* d) {
  d[0] += quad_xor<1>(d[0]); d[0] += quad_xor<2>(d[0]);
  d[2] += quad_xor<1>(d[2]); d[2] += quad_xor<2>(d[2]);
}

// Deferred k-slice form of m16n8k32_s8 for GEMV-style loops with nc live B columns (nc warp-uniform, <= 8).
// Each lane keeps partial sums over its own k slice for rows g / g+8 and every live column (B of column n comes from lane
// 4n+t by shuffle). ks_take() sums the 4 lanes of a quad and returns the PTX D fragment (rows g/g+8, cols 2t/2t+1),
// i.e. what the chain of mma.sync calls since the last take would have produced, then clears the partials.
struct KsAcc8 { int r0[8]; int r1[8]; };
__device__ __forceinline__ void ks_zero(KsAcc8& a) {
  #pragma unroll
  for (int n = 0; n < 8; ++n) { a.r0[n] = 0; a.r1[n] = 0; }
}
__device__ __forceinline__ void ks_mma(KsAcc8& acc, const unsigned* a, uint2 b, int nc) {
  const int t = threadIdx.x & 3;
  #pragma unroll
  for (int n = 0; n < 8; ++n) {
    if (n < nc) {
      const int bx = __shfl(static_cast<int>(b.x), 4 * n + t, 32);
      const int by = __shfl(static_cast<int>(b.y), 4 * n + t, 32);
      acc.r0[n] = sdot4(static_cast<int>(a[0]), bx, acc.r0[n]);
      acc.r0[n] = sdot4(static_cast<int>(a[2]), by, acc.r0[n]);
      acc.r1[n] = sdot4(static_cast<int>(a[1]), bx, acc.r1[n]);
      acc.r1[n] = sdot4(static_cast<int>(a[3]), by, acc.r1[n]);
    }
  }
}
__device__ __forceinline__ void ks_take(KsAcc8& acc, int* d, int nc) {
  const int t = threadIdx.x & 3;
  d[0] = d[1] = d[2] = d[3] = 0;
  #pragma unroll
  for (int n = 0; n < 8; ++n) {
    if (n < nc) {
      int v0 = acc.r0[n], v1 = acc.r1[n];
      v0 += quad_xor<1>(v0); v0 += quad_xor<2>(v0);
      v1 += quad_xor<1>(v1); v1 += quad_xor<2>(v1);
      if (n == 2 * t)     { d[0] = v0; d[2] = v1; }
      if (n == 2 * t + 1) { d[1] = v0; d[3] = v1; }
      acc.r0[n] = 0; acc.r1[n] = 0;
    }
  }
}

// As ks_take, but adds into d (drop-in after a loop of mma.sync calls that accumulate into d).
__device__ __forceinline__ void ks_take_add(KsAcc8& acc, int* d, int nc) {
  int t[4];
  ks_take(acc, t, nc);
  d[0] += t[0]; d[1] += t[1]; d[2] += t[2]; d[3] += t[3];
}

}  // namespace yskn_hip_mma
