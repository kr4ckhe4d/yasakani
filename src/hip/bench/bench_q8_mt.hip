// Phase 1 probe (docs/hip-roadmap.md): does the current RDNA4 M=2..8 Q8_32 GEMV (k_hip_q8_mt_rows, q4_linear_moe.cu)
// already stream weights near the memory limit at T=8? Standalone copy of its MODE-0 body, synthetic data, real shapes.
//   hipcc --offload-arch=gfx1201 -O3 src/hip/bench/bench_q8_mt.hip -o build_hip_q4/bench_q8_mt && ./build_hip_q4/bench_q8_mt
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <vector>
#include <algorithm>

__device__ __forceinline__ int sdot4(int a, int b, int c) { return __builtin_amdgcn_sudot4(true, a, true, b, c, false); }
typedef int v4i __attribute__((ext_vector_type(4)));
__device__ __forceinline__ int4 ldnt(const int4* p) { v4i v = __builtin_nontemporal_load(reinterpret_cast<const v4i*>(p)); return make_int4(v.x, v.y, v.z, v.w); }
__device__ __forceinline__ int quad_xor1(int v) { return __shfl_xor(v, 1, 32); }

template <bool NT, int U = 1>
__global__ void __launch_bounds__(256) k_q8_mt(const int4* __restrict__ W, const __half* __restrict__ Ws, const int4* qx,
                                               const float* xsc, float* __restrict__ Y, int N, int K, int T) {
  extern __shared__ int4 s_x[];
  const int k16 = K >> 4, blks = K >> 5;
  float* s_xs = reinterpret_cast<float*>(s_x + T * k16);
  for (int i = threadIdx.x; i < T * k16; i += blockDim.x) s_x[i] = qx[i];
  for (int i = threadIdx.x; i < T * blks; i += blockDim.x) s_xs[i] = xsc[i];
  __syncthreads();
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5, nwv = blockDim.x >> 5;
  const int bl = (lane & 1) ? (16 + (lane >> 1)) : (lane >> 1);
  for (int row = blockIdx.x * nwv + wv; row < N; row += gridDim.x * nwv) {
    const int4* wr = W + size_t(row) * k16;
    const __half* sr = Ws + size_t(row) * blks;
    float acc[8];
    #pragma unroll
    for (int n = 0; n < 8; ++n) acc[n] = 0.0f;
    for (int c0 = 0; c0 < blks; c0 += 32 * U) {
      int4 WA[U], WB[U]; float WS[U];
      #pragma unroll
      for (int u = 0; u < U; ++u) {
        const int c = c0 + 32 * u;
        if (c < blks) {
          if constexpr (NT) { WA[u] = ldnt(wr + 2 * c + lane); WB[u] = ldnt(wr + 2 * c + 32 + lane); }
          else { WA[u] = wr[2 * c + lane]; WB[u] = wr[2 * c + 32 + lane]; }
          WS[u] = __half2float(sr[c + bl]);
        }
      }
      #pragma unroll
      for (int u = 0; u < U; ++u) {
      const int c = c0 + 32 * u;
      if (c >= blks) break;
      const int4 wa = WA[u], wb = WB[u]; const float ws = WS[u];
      #pragma unroll
      for (int n = 0; n < 8; ++n) {
        if (n < T) {
          const int4 xa = s_x[n * k16 + 2 * c + lane], xb = s_x[n * k16 + 2 * c + 32 + lane];
          int da = sdot4(wa.x, xa.x, 0); da = sdot4(wa.y, xa.y, da); da = sdot4(wa.z, xa.z, da); da = sdot4(wa.w, xa.w, da);
          int db = sdot4(wb.x, xb.x, 0); db = sdot4(wb.y, xb.y, db); db = sdot4(wb.z, xb.z, db); db = sdot4(wb.w, xb.w, db);
          da += quad_xor1(da); db += quad_xor1(db);
          const int d = (lane & 1) ? db : da;
          acc[n] = fmaf(static_cast<float>(d), ws * s_xs[n * blks + c + bl], acc[n]);
        }
      }
      }
    }
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
      if (n < T) {
        float v = acc[n];
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor(v, m, 32);
        if (lane == n) Y[size_t(n) * N + row] = v;
      }
    }
  }
}

int main() {
  hipDeviceProp_t p; hipGetDeviceProperties(&p, 0);
  printf("device: %s, %d CUs\n", p.name, p.multiProcessorCount);
  struct S { const char* name; int N, K; } shapes[] = {{"gdn.qkvz", 12288, 2048}, {"gdn.out", 2048, 4096}, {"lm_head", 248320, 2048}};
  for (auto& s : shapes) {
    const size_t wbytes = size_t(s.N) * s.K, sbytes = size_t(s.N) * (s.K / 32) * 2;
    int4* W; __half* Ws; int4* qx; float *xs, *Y;
    hipMalloc(&W, wbytes); hipMalloc(&Ws, sbytes); hipMalloc(&qx, 8 * s.K); hipMalloc(&xs, 8 * (s.K / 32) * 4); hipMalloc(&Y, 8 * size_t(s.N) * 4);
    hipMemset(W, 1, wbytes); hipMemset(Ws, 0, sbytes); hipMemset(qx, 1, 8 * s.K); hipMemset(xs, 0, 8 * (s.K / 32) * 4);
    // a 512 MB buffer to sweep so the weights are not in the 64 MB Infinity Cache between reps
    void* flush; hipMalloc(&flush, 512 << 20);
    for (int nt = 1; nt < 4; ++nt) for (int T : {1, 8}) {
      const int block = 256, wpb = block / 32;
      const int grid = std::max(1, std::min((s.N + wpb - 1) / wpb, 4 * p.multiProcessorCount));
      const size_t smem = size_t(T) * (s.K >> 4) * 16 + size_t(T) * (s.K >> 5) * 4;
      hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
      std::vector<float> ms;
      for (int r = 0; r < 12; ++r) {
        hipMemsetAsync(flush, r, 512 << 20);
        hipEventRecord(a);
        if (nt == 2) k_q8_mt<true, 2><<<grid, block, smem>>>(W, Ws, qx, xs, Y, s.N, s.K, T);
        else if (nt == 3) k_q8_mt<true, 4><<<grid, block, smem>>>(W, Ws, qx, xs, Y, s.N, s.K, T);
        else if (nt) k_q8_mt<true><<<grid, block, smem>>>(W, Ws, qx, xs, Y, s.N, s.K, T);
        else k_q8_mt<false><<<grid, block, smem>>>(W, Ws, qx, xs, Y, s.N, s.K, T);
        hipEventRecord(b); hipEventSynchronize(b);
        float t; hipEventElapsedTime(&t, a, b); if (r >= 2) ms.push_back(t);
      }
      std::sort(ms.begin(), ms.end());
      const double t = ms[ms.size() / 2];
      printf("%-9s N=%6d K=%d T=%d %s: %8.1f us  %6.0f GB/s (weights+scales)\n", s.name, s.N, s.K, T, nt == 1 ? "NT, 1 step  " : nt == 2 ? "NT, 2 steps " : "NT, 4 steps ",
             t * 1e3, (wbytes + sbytes) / (t * 1e-3) / 1e9);
    }
    hipFree(W); hipFree(Ws); hipFree(qx); hipFree(xs); hipFree(Y); hipFree(flush);
  }
}
