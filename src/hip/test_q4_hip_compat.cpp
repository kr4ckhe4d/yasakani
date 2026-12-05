// SPDX-License-Identifier: Apache-2.0
// Unit test for the HIP stand-ins used by the Qwen4 port (q4_hip_mma.h, cuda_fp4.h, cuda_fp8.h):
// mma.sync m16n8k16 (bf16/f16), m16n8k32 (s8), m16n8k8 (tf32) against a CPU reference built from the PTX fragment layout,
// and the E2M1 / E4M3 conversions against a value table.
//   /opt/rocm/lib/llvm/bin/clang++ -x hip --offload-arch=gfx1201 -O2 -I src/hip/compat \
//     -include src/hip/compat/cuda_runtime.h -include src/hip/compat/q4_hip_extra.h src/hip/test_q4_hip_compat.cpp -o /tmp/t
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { printf("HIP error %s at %d\n", hipGetErrorString(e_), __LINE__); exit(2); } } while (0)

// PTX layout helpers: element (row, k) of A and (k, col) of B held by lane/register for m16n8kK, 16-bit (2 per reg)
static void a_pos16(int lane, int reg, int half, int& row, int& k) {
  const int g = lane >> 2, t = lane & 3;
  row = g + ((reg & 1) ? 8 : 0);
  k = 2 * t + half + ((reg & 2) ? 8 : 0);
}
static void b_pos16(int lane, int reg, int half, int& k, int& col) {
  const int g = lane >> 2, t = lane & 3;
  col = g;
  k = 2 * t + half + (reg ? 8 : 0);
}
static void c_pos(int lane, int i, int& row, int& col) {
  const int g = lane >> 2, t = lane & 3;
  row = g + (i >= 2 ? 8 : 0);
  col = 2 * t + (i & 1);
}

static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); return uint16_t((u + 0x7FFF + ((u >> 16) & 1)) >> 16); }
static float bf2f(uint16_t b) { uint32_t u = uint32_t(b) << 16; float f; memcpy(&f, &u, 4); return f; }

template <bool Bf>
__global__ void k_mma16(const uint32_t* A, const uint32_t* B, float* D) {
  const int l = threadIdx.x;
  float d0 = 1.f, d1 = 2.f, d2 = 3.f, d3 = 4.f;  // nonzero accumulators
  yskn_hip_mma::m16n8k16<Bf>(d0, d1, d2, d3, A[l * 4 + 0], A[l * 4 + 1], A[l * 4 + 2], A[l * 4 + 3], B[l * 2 + 0], B[l * 2 + 1]);
  D[l * 4 + 0] = d0; D[l * 4 + 1] = d1; D[l * 4 + 2] = d2; D[l * 4 + 3] = d3;
}
__global__ void k_mma_s8(const uint32_t* A, const uint32_t* B, int* D) {
  const int l = threadIdx.x;
  int d0 = 1, d1 = 2, d2 = 3, d3 = 4;
  yskn_hip_mma::m16n8k32_s8(d0, d1, d2, d3, A[l * 4 + 0], A[l * 4 + 1], A[l * 4 + 2], A[l * 4 + 3], B[l * 2 + 0], B[l * 2 + 1]);
  D[l * 4 + 0] = d0; D[l * 4 + 1] = d1; D[l * 4 + 2] = d2; D[l * 4 + 3] = d3;
}
__global__ void k_ks_s8(const uint32_t* A, const uint32_t* B, int* D, int nc) {
  const int l = threadIdx.x;
  const unsigned a[4] = {A[l * 4 + 0], A[l * 4 + 1], A[l * 4 + 2], A[l * 4 + 3]};
  const uint2 b = make_uint2(B[l * 2 + 0], B[l * 2 + 1]);
  yskn_hip_mma::KsAcc8 acc; yskn_hip_mma::ks_zero(acc);
  yskn_hip_mma::ks_mma(acc, a, b, nc);
  yskn_hip_mma::ks_mma(acc, a, b, nc);
  int d[4]; yskn_hip_mma::ks_take(acc, d, nc);
  D[l * 4 + 0] = d[0]; D[l * 4 + 1] = d[1]; D[l * 4 + 2] = d[2]; D[l * 4 + 3] = d[3];
}
__global__ void k_mma_tf32(const uint32_t* A, const uint32_t* B, float* D) {
  const int l = threadIdx.x;
  float d0 = 1.f, d1 = 2.f, d2 = 3.f, d3 = 4.f;
  yskn_hip_mma::m16n8k8_tf32(d0, d1, d2, d3, A[l * 4 + 0], A[l * 4 + 1], A[l * 4 + 2], A[l * 4 + 3], B[l * 2 + 0], B[l * 2 + 1]);
  D[l * 4 + 0] = d0; D[l * 4 + 1] = d1; D[l * 4 + 2] = d2; D[l * 4 + 3] = d3;
}
__global__ void k_cvt(float* fp4, float* fp8, uint8_t* back8, uint8_t* back4) {
  const int i = threadIdx.x + blockIdx.x * blockDim.x;  // 0..255
  if (i < 16) {
    __half2 h = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<uint8_t>(i | (i << 4)), __NV_E2M1));
    fp4[i] = __half2float(__low2half(h));
    back4[i] = __nv_cvt_float2_to_fp4x2(make_float2(fp4[i], 0.f), __NV_E2M1, cudaRoundNearest);
  }
  __half h8 = __half(__nv_cvt_fp8_to_halfraw(static_cast<uint8_t>(i), __NV_E4M3));
  fp8[i] = __half2float(h8);
  back8[i] = __nv_cvt_float_to_fp8(fp8[i], __NV_SATFINITE, __NV_E4M3);
}

static float e2m1_ref(int n) { static const float v[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6}; return (n & 8 ? -1 : 1) * v[n & 7]; }
static float e4m3_ref(int b) {
  int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  if (e == 15 && m == 7) return NAN;
  float v = e == 0 ? m / 512.f : std::ldexp(1.f + m / 8.f, e - 7);
  return s ? -v : v;
}

int main() {
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> U(-2.f, 2.f);
  int fails = 0;
  uint32_t *dA, *dB; float* dD; int* dI;
  CK(hipMalloc(&dA, 32 * 4 * 4)); CK(hipMalloc(&dB, 32 * 2 * 4)); CK(hipMalloc(&dD, 32 * 4 * 4)); CK(hipMalloc(&dI, 32 * 4 * 4));

  for (int which = 0; which < 2; ++which) {  // bf16, f16
    float Am[16][16], Bm[16][8];
    for (auto& r : Am) for (float& x : r) x = U(rng);
    for (auto& r : Bm) for (float& x : r) x = U(rng);
    std::vector<uint32_t> A(128), B(64);
    auto enc = [&](float f, float& q) -> uint16_t {
      if (which == 0) { uint16_t b = f2bf(f); q = bf2f(b); return b; }
      __half h = __float2half(f); q = __half2float(h); uint16_t u; memcpy(&u, &h, 2); return u;
    };
    for (int l = 0; l < 32; ++l) for (int r = 0; r < 4; ++r) {
      uint32_t w = 0;
      for (int h = 0; h < 2; ++h) { int row, k; a_pos16(l, r, h, row, k); float q; w |= uint32_t(enc(Am[row][k], q)) << (16 * h); Am[row][k] = q; }
      A[l * 4 + r] = w;
    }
    for (int l = 0; l < 32; ++l) for (int r = 0; r < 2; ++r) {
      uint32_t w = 0;
      for (int h = 0; h < 2; ++h) { int k, col; b_pos16(l, r, h, k, col); float q; w |= uint32_t(enc(Bm[k][col], q)) << (16 * h); Bm[k][col] = q; }
      B[l * 2 + r] = w;
    }
    CK(hipMemcpy(dA, A.data(), 512, hipMemcpyHostToDevice)); CK(hipMemcpy(dB, B.data(), 256, hipMemcpyHostToDevice));
    if (which == 0) hipLaunchKernelGGL(k_mma16<true>, 1, 32, 0, 0, dA, dB, dD);
    else hipLaunchKernelGGL(k_mma16<false>, 1, 32, 0, 0, dA, dB, dD);
    float D[128]; CK(hipMemcpy(D, dD, 512, hipMemcpyDeviceToHost));
    double maxerr = 0;
    for (int l = 0; l < 32; ++l) for (int i = 0; i < 4; ++i) {
      int row, col; c_pos(l, i, row, col);
      double ref = 1.0 + i;
      for (int k = 0; k < 16; ++k) ref += double(Am[row][k]) * Bm[k][col];
      maxerr = std::fmax(maxerr, std::fabs(ref - D[l * 4 + i]));
    }
    printf("mma m16n8k16 %s: max abs err %.2e %s\n", which ? "f16 " : "bf16", maxerr, maxerr < 1e-3 ? "OK" : "FAIL");
    fails += maxerr >= 1e-3;
  }

  {  // s8 m16n8k32: A reg r: rows g/g+8 (r&1), k = 4t + (r&2 ? 16 : 0) + byte; B reg r: k = 4t + (r ? 16 : 0) + byte, col g
    int Am[16][32], Bm[32][8];
    std::uniform_int_distribution<int> I(-128, 127);
    for (auto& r : Am) for (int& x : r) x = I(rng);
    for (auto& r : Bm) for (int& x : r) x = I(rng);
    std::vector<uint32_t> A(128), B(64);
    for (int l = 0; l < 32; ++l) {
      const int g = l >> 2, t = l & 3;
      for (int r = 0; r < 4; ++r) { uint32_t w = 0; for (int b = 0; b < 4; ++b) w |= uint32_t(uint8_t(Am[g + ((r & 1) ? 8 : 0)][4 * t + ((r & 2) ? 16 : 0) + b])) << (8 * b); A[l * 4 + r] = w; }
      for (int r = 0; r < 2; ++r) { uint32_t w = 0; for (int b = 0; b < 4; ++b) w |= uint32_t(uint8_t(Bm[4 * t + (r ? 16 : 0) + b][g])) << (8 * b); B[l * 2 + r] = w; }
    }
    CK(hipMemcpy(dA, A.data(), 512, hipMemcpyHostToDevice)); CK(hipMemcpy(dB, B.data(), 256, hipMemcpyHostToDevice));
    hipLaunchKernelGGL(k_mma_s8, 1, 32, 0, 0, dA, dB, dI);
    int D[128]; CK(hipMemcpy(D, dI, 512, hipMemcpyDeviceToHost));
    int bad = 0;
    for (int l = 0; l < 32; ++l) for (int i = 0; i < 4; ++i) {
      int row, col; c_pos(l, i, row, col);
      int ref = 1 + i; for (int k = 0; k < 32; ++k) ref += Am[row][k] * Bm[k][col];
      bad += ref != D[l * 4 + i];
    }
    printf("mma m16n8k32 s8  : %d mismatches %s\n", bad, bad ? "FAIL" : "OK");
    fails += bad != 0;
    for (int nc : {1, 3, 8}) {  // deferred k-slice accumulator: two mma steps, live columns < nc, others 0
      hipLaunchKernelGGL(k_ks_s8, 1, 32, 0, 0, dA, dB, dI, nc);
      CK(hipMemcpy(D, dI, 512, hipMemcpyDeviceToHost));
      int kbad = 0;
      for (int l = 0; l < 32; ++l) for (int i = 0; i < 4; ++i) {
        int row, col; c_pos(l, i, row, col);
        int ref = 0; if (col < nc) for (int k = 0; k < 32; ++k) ref += 2 * Am[row][k] * Bm[k][col];
        kbad += ref != D[l * 4 + i];
      }
      printf("k-slice s8 nc=%d  : %d mismatches %s\n", nc, kbad, kbad ? "FAIL" : "OK");
      fails += kbad != 0;
    }
  }

  {  // tf32 m16n8k8: a0 (g,t) a1 (g+8,t) a2 (g,t+4) a3 (g+8,t+4); b0 (t,g) b1 (t+4,g)
    float Am[16][8], Bm[8][8];
    auto tf = [](float f) { uint32_t u; memcpy(&u, &f, 4); u &= 0xFFFFE000u; memcpy(&f, &u, 4); return f; };
    for (auto& r : Am) for (float& x : r) x = tf(U(rng));
    for (auto& r : Bm) for (float& x : r) x = tf(U(rng));
    std::vector<uint32_t> A(128), B(64);
    for (int l = 0; l < 32; ++l) {
      const int g = l >> 2, t = l & 3;
      float a[4] = {Am[g][t], Am[g + 8][t], Am[g][t + 4], Am[g + 8][t + 4]};
      float b[2] = {Bm[t][g], Bm[t + 4][g]};
      memcpy(&A[l * 4], a, 16); memcpy(&B[l * 2], b, 8);
    }
    CK(hipMemcpy(dA, A.data(), 512, hipMemcpyHostToDevice)); CK(hipMemcpy(dB, B.data(), 256, hipMemcpyHostToDevice));
    hipLaunchKernelGGL(k_mma_tf32, 1, 32, 0, 0, dA, dB, dD);
    float D[128]; CK(hipMemcpy(D, dD, 512, hipMemcpyDeviceToHost));
    double maxerr = 0;
    for (int l = 0; l < 32; ++l) for (int i = 0; i < 4; ++i) {
      int row, col; c_pos(l, i, row, col);
      double ref = 1.0 + i; for (int k = 0; k < 8; ++k) ref += double(Am[row][k]) * Bm[k][col];
      maxerr = std::fmax(maxerr, std::fabs(ref - D[l * 4 + i]));
    }
    printf("mma m16n8k8 tf32 : max abs err %.2e %s\n", maxerr, maxerr < 1e-4 ? "OK" : "FAIL");
    fails += maxerr >= 1e-4;
  }

  {  // conversions
    float *d4, *d8; uint8_t *b8, *b4;
    CK(hipMalloc(&d4, 64)); CK(hipMalloc(&d8, 1024)); CK(hipMalloc(&b8, 256)); CK(hipMalloc(&b4, 16));
    hipLaunchKernelGGL(k_cvt, 1, 256, 0, 0, d4, d8, b8, b4);
    float h4[16], h8[256]; uint8_t r8[256], r4[16];
    CK(hipMemcpy(h4, d4, 64, hipMemcpyDeviceToHost)); CK(hipMemcpy(h8, d8, 1024, hipMemcpyDeviceToHost));
    CK(hipMemcpy(r8, b8, 256, hipMemcpyDeviceToHost)); CK(hipMemcpy(r4, b4, 16, hipMemcpyDeviceToHost));
    int bad4 = 0, bad8 = 0, rt8 = 0, rt4 = 0;
    for (int i = 0; i < 16; ++i) { bad4 += h4[i] != e2m1_ref(i); rt4 += (r4[i] & 15) != i && !(i == 8 && (r4[i] & 15) == 0); }
    for (int i = 0; i < 256; ++i) {
      float r = e4m3_ref(i);
      if (std::isnan(r)) continue;
      bad8 += h8[i] != r;
      rt8 += r8[i] != i && !(i == 0x80 && r8[i] == 0);
    }
    printf("e2m1->half %d bad, half->e2m1 round trip %d bad; e4m3->half %d bad, round trip %d bad %s\n",
           bad4, rt4, bad8, rt8, (bad4 | rt4 | bad8 | rt8) ? "FAIL" : "OK");
    fails += (bad4 | rt4 | bad8 | rt8) != 0;
  }
  printf(fails ? "FAILED (%d)\n" : "all OK\n", fails);
  return fails != 0;
}
