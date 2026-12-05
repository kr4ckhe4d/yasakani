// HIP port parity checks on the residual stream (row of d_H_ after every layer) and the final hidden state.
//   MODE=m1m8 (default): M=1 decode of toks[ROW] vs M=8 verify row ROW
//   MODE=m1m1 / m8m8: same path twice (determinism)
//   MODE=pfm1: prefill(prompt + toks[0]) last row vs M=1 decode of toks[0]
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <string>
#include "engine_qwen4.hpp"
using namespace yskn_q4;
static void cmp(const char* tag, const std::vector<float>& a, const std::vector<float>& b) {
  const size_t nl = std::min(a.size(), b.size()) / 8192;
  std::printf("%s:", tag);
  for (size_t l = 0; l < nl; ++l) {
    double nrm = 0, dn = 0;
    for (int k = 0; k < 8192; ++k) { const double x = a[l * 8192 + k], y = b[l * 8192 + k]; nrm += x * x; dn += (x - y) * (x - y); }
    std::printf(" %zu:%.1e", l, std::sqrt(dn / std::max(nrm, 1e-30)));
  }
  std::printf("\n");
}
int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: qwen4_dbg model.yskn ple [prompt_len=300]\n"); return 1; }
  const int P = argc > 3 ? std::atoi(argv[3]) : 300;
  const char* mode = std::getenv("MODE") ? std::getenv("MODE") : "m1m8";
  const int row = std::getenv("DBG_ROW") ? std::atoi(std::getenv("DBG_ROW")) : 0;
  EngineQwen4 eng(argv[1], argv[2], 8192, true, "", 3);
  std::vector<int32_t> prompt(P);
  uint32_t r = 12345;
  for (int i = 0; i < P; ++i) { r = r * 1664525u + 1013904223u; prompt[i] = 1000 + int((r >> 8) % 60000); }
  // greedy reference tokens
  eng.reset();
  std::vector<int32_t> toks(9); toks[0] = eng.prefill(prompt);
  for (int i = 0; i < 8; ++i) toks[i + 1] = eng.decode_one(toks[i], false, false);
  auto run_m1 = [&](std::vector<float>& d) {
    eng.reset(); eng.prefill(prompt);
    for (int i = 0; i <= row; ++i) {
      if (i == row) eng.debug_set_layer_dump(&d, 0);
      eng.decode_one(toks[i], false, false);
      eng.debug_set_layer_dump(nullptr, 0);
    }
  };
  auto run_m8 = [&](std::vector<float>& d) {
    eng.reset(); eng.prefill(prompt);
    std::vector<float> h(8 * 2048); int32_t am[8];
    eng.debug_set_layer_dump(&d, row);
    eng.debug_verify8(toks.data(), h.data(), am);
    eng.debug_set_layer_dump(nullptr, 0);
  };
  std::vector<float> a, b;
  if (!std::strcmp(mode, "m1m1")) { run_m1(a); run_m1(b); }
  else if (!std::strcmp(mode, "m8m8")) { run_m8(a); run_m8(b); }
  else if (!std::strcmp(mode, "pfm1")) {
    run_m1(a);  // row must be 0
    eng.reset();
    std::vector<int32_t> p2 = prompt; p2.push_back(toks[0]);
    eng.debug_set_layer_dump(&b, 1 << 30);  // last row of the final prefill chunk
    eng.prefill(p2);
    eng.debug_set_layer_dump(nullptr, 0);
    if (b.size() > a.size()) b.erase(b.begin(), b.begin() + (b.size() - a.size()));  // keep the last chunk's 40 layers
  } else { run_m1(a); run_m8(b); }
  cmp(mode, a, b);
  return 0;
}
