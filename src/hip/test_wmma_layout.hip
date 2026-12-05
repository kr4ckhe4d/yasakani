// SPDX-License-Identifier: Apache-2.0
// Phase 0.4 of docs/hip-roadmap.md: pin down the wave32 gfx12 WMMA fragment layouts that the M=8 verify and prefill
// kernels will rely on, against a scalar reference, with random data.
//   hipcc --offload-arch=gfx1201 -O2 src/hip/test_wmma_layout.hip -o build_hip_q4/test_wmma_layout && ./build_hip_q4/test_wmma_layout
// Assumed layout (16x16x16, wave32, gfx12), checked here:
//   A (16 x 16, row-major M x K): lane l holds row (l & 15), k = 8 * (l >> 4) + 0..7   (8 elements)
//   B (16 x 16, K x N):          lane l holds col (l & 15), k = 8 * (l >> 4) + 0..7   (8 elements)
//   C/D (16 x 16, f32 or i32):   lane l holds col (l & 15), rows 8 * (l >> 4) + 0..7  (8 values, one VGPR each)
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>

typedef __attribute__((ext_vector_type(8))) __bf16 v8bf;
typedef __attribute__((ext_vector_type(8))) float v8f;
typedef __attribute__((ext_vector_type(2))) int v2i;
typedef __attribute__((ext_vector_type(8))) int v8i;

__device__ __forceinline__ int a_row(int l) { return l & 15; }
__device__ __forceinline__ int k0(int l) { return 8 * (l >> 4); }

__global__ void k_bf16(const uint16_t* A, const uint16_t* B, const float* C, float* D) {
  const int l = threadIdx.x;
  v8bf a, b;
  v8f c;
  for (int i = 0; i < 8; ++i) {
    uint16_t ua = A[a_row(l) * 16 + k0(l) + i], ub = B[(k0(l) + i) * 16 + (l & 15)];
    a[i] = __builtin_bit_cast(__bf16, ua);
    b[i] = __builtin_bit_cast(__bf16, ub);
    c[i] = C[(8 * (l >> 4) + i) * 16 + (l & 15)];
  }
  c = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
  for (int i = 0; i < 8; ++i) D[(8 * (l >> 4) + i) * 16 + (l & 15)] = c[i];
}

__global__ void k_iu8(const int8_t* A, const int8_t* B, const int* C, int* D) {
  const int l = threadIdx.x;
  int8_t a8[8], b8[8];
  v8i c;
  for (int i = 0; i < 8; ++i) {
    a8[i] = A[a_row(l) * 16 + k0(l) + i];
    b8[i] = B[(k0(l) + i) * 16 + (l & 15)];
    c[i] = C[(8 * (l >> 4) + i) * 16 + (l & 15)];
  }
  v2i a, b;
  __builtin_memcpy(&a, a8, 8);
  __builtin_memcpy(&b, b8, 8);
  c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);  // both signed, no clamp
  for (int i = 0; i < 8; ++i) D[(8 * (l >> 4) + i) * 16 + (l & 15)] = c[i];
}

static float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }

int main() {
  srand(7);
  int bad = 0;
  {  // bf16 -> f32
    uint16_t hA[256], hB[256]; float hC[256], hD[256], ref[256];
    for (int i = 0; i < 256; ++i) { hA[i] = f2bf((rand() % 2001 - 1000) / 250.f); hB[i] = f2bf((rand() % 2001 - 1000) / 250.f); hC[i] = (rand() % 201 - 100) / 10.f; }
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 16; ++n) {
      double s = hC[m * 16 + n];
      for (int k = 0; k < 16; ++k) s += (double)bf2f(hA[m * 16 + k]) * bf2f(hB[k * 16 + n]);
      ref[m * 16 + n] = (float)s;
    }
    uint16_t *dA, *dB; float *dC, *dD;
    hipMalloc(&dA, 512); hipMalloc(&dB, 512); hipMalloc(&dC, 1024); hipMalloc(&dD, 1024);
    hipMemcpy(dA, hA, 512, hipMemcpyHostToDevice); hipMemcpy(dB, hB, 512, hipMemcpyHostToDevice); hipMemcpy(dC, hC, 1024, hipMemcpyHostToDevice);
    k_bf16<<<1, 32>>>(dA, dB, dC, dD);
    hipMemcpy(hD, dD, 1024, hipMemcpyDeviceToHost);
    double mx = 0; for (int i = 0; i < 256; ++i) mx = fmax(mx, fabs(hD[i] - ref[i]) / (1.0 + fabs(ref[i])));
    printf("wmma bf16 16x16x16: max rel err %.2e %s\n", mx, mx < 1e-4 ? "OK" : "LAYOUT MISMATCH");
    bad += !(mx < 1e-4);
  }
  {  // iu8 -> i32
    int8_t hA[256], hB[256]; int hC[256], hD[256], ref[256];
    for (int i = 0; i < 256; ++i) { hA[i] = (int8_t)(rand() % 255 - 127); hB[i] = (int8_t)(rand() % 255 - 127); hC[i] = rand() % 20001 - 10000; }
    for (int m = 0; m < 16; ++m) for (int n = 0; n < 16; ++n) {
      int s = hC[m * 16 + n];
      for (int k = 0; k < 16; ++k) s += hA[m * 16 + k] * hB[k * 16 + n];
      ref[m * 16 + n] = s;
    }
    int8_t *dA, *dB; int *dC, *dD;
    hipMalloc(&dA, 256); hipMalloc(&dB, 256); hipMalloc(&dC, 1024); hipMalloc(&dD, 1024);
    hipMemcpy(dA, hA, 256, hipMemcpyHostToDevice); hipMemcpy(dB, hB, 256, hipMemcpyHostToDevice); hipMemcpy(dC, hC, 1024, hipMemcpyHostToDevice);
    k_iu8<<<1, 32>>>(dA, dB, dC, dD);
    hipMemcpy(hD, dD, 1024, hipMemcpyDeviceToHost);
    int nbad = 0; for (int i = 0; i < 256; ++i) nbad += hD[i] != ref[i];
    printf("wmma iu8 16x16x16 (signed): %d of 256 wrong %s\n", nbad, nbad ? "LAYOUT MISMATCH" : "OK");
    bad += nbad != 0;
  }
  printf(bad ? "FAIL\n" : "all layouts as documented\n");
  return bad;
}
