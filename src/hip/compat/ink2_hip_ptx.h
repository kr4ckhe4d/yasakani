// SPDX-License-Identifier: Apache-2.0
// HIP port (branch hip-inkling2): portable stand-ins for the PTX helpers of the Inkling-2 engine (src/inkling2).
// The same scheme as the Qwen4 vision tower (src/qwen4/q4_vision.cu): mma.sync m16n8k16 bf16 through the wave32 shuffle
// stand-in of q4_hip_mma.h (PTX fragment layout kept), ldmatrix through per-lane row pointers (each lane supplies one
// row address, as in PTX), cp.async as a synchronous 16-byte copy (zero fill when invalid; commit/wait are no-ops, so
// the __syncthreads() the CUDA code already has before reading shared memory is enough).
#pragma once
#if defined(YSKN_HIP)
#include <stdint.h>
#include "q4_hip_mma.h"

namespace yskn_ink2_hip {

__device__ __forceinline__ void mma16816(float* c, const unsigned* a, unsigned b0, unsigned b1) {
  yskn_hip_mma::m16n8k16<true>(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
}
__device__ __forceinline__ void ldsm4(unsigned* r, const void* p) {
  const int lane = threadIdx.x & 31;
  const unsigned long long me = reinterpret_cast<unsigned long long>(p);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned long long rowp = __shfl(me, i * 8 + (lane >> 2), 32);
    r[i] = reinterpret_cast<const unsigned*>(rowp)[lane & 3];
  }
}
__device__ __forceinline__ void ldsm4t(unsigned* r, const void* p) {
  const int lane = threadIdx.x & 31;
  const unsigned long long me = reinterpret_cast<unsigned long long>(p);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned long long r0 = __shfl(me, i * 8 + 2 * (lane & 3), 32);
    const unsigned long long r1 = __shfl(me, i * 8 + 2 * (lane & 3) + 1, 32);
    const uint16_t lo = reinterpret_cast<const uint16_t*>(r0)[lane >> 2];
    const uint16_t hi = reinterpret_cast<const uint16_t*>(r1)[lane >> 2];
    r[i] = static_cast<unsigned>(lo) | (static_cast<unsigned>(hi) << 16);
  }
}
__device__ __forceinline__ void cp16(void* smem, const void* g, bool valid) {
  *reinterpret_cast<uint4*>(smem) = valid ? *reinterpret_cast<const uint4*>(g) : make_uint4(0u, 0u, 0u, 0u);
}

}  // namespace yskn_ink2_hip
#endif  // YSKN_HIP
