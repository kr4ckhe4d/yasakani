# HIP roadmap: YASAKANI Qwen4 (and Inkling-2) on the Radeon AI PRO R9700

Written 2026-12-06. Branches: `hip-qwen4` (Qwen4 port, pushed to the fork `kr4ckhe4d/yasakani`), `hip-inkling2`
(Inkling-2 Mini port, local). Card: R9700, gfx1201 (RDNA4), 32 GB, ~640 GB/s, 64 KB LDS per workgroup, wave32,
WMMA 16x16x16 (bf16, f16, iu8, iu4, fp8/bf8). ROCm 7.2.4 (pinned).

## Where things stand

| | now | reference |
|---|---|---|
| Decode, no draft | 126-129 tok/s (7.76 ms/token) | RTX 5090 275; roofline here ~180-210 (estimate) |
| Decode, DFlash2 | 187 tok/s (4-prompt bench) | RTX 5090 562 (2.04x its no-draft); here 1.48x |
| Prefill | 950 tok/s at 12.6K, 804 at 97.6K | llama.cpp Q6 3,755 at 17K, 2,242 at 124K |
| Quality | greedy agent-eval in progress; temp 1.0 run queued | llama.cpp Q6 50/63, 0 false claims |

What limits each:

* **Decode, no draft:** the big GEMVs already stream at 590-630 GB/s. The rest of the 7.76 ms is launch gaps
  (~2.3 µs per dependent launch, no PDL on AMD), small latency-bound kernels (HC mixing, quantisation, router, GDN
  conv/state/norm) and the LNORD expert kernels (~400 GB/s effective).
* **Draft:** the M=8 verify round runs every matrix product on the shuffle stand-in of `mma.sync`
  (`src/hip/compat/q4_hip_mma.h`); RDNA4's WMMA is unused. Measured 15.8 ms a round on 2026-12-05, about 2x an M=1
  step. Part of that is inherent: 8 tokens touch up to 64 distinct experts per layer instead of 8.
* **Prefill:** compute-bound and also on the stand-ins. The chunk-64 WY GDN prefill (`q4_gdn_chunk64.cuh`,
  87,040 B of fp32 shared memory) is off on HIP, so GDN prefill runs the slower fallback.

## Ground rules for every step

1. **One switch per change**, `YSKN_HIP_<NAME>=0` falls back to the old path (as for the six M=1 fusions).
2. **Correctness gate.**
   - Changes meant to be bit-identical (fusions, launch changes): `cmprun.sh` 4 prompts x 600 tokens, greedy, draft
     off, identical text and token hash.
   - Changes that reorder float sums (WMMA, new GEMM tiling): teacher-forced comparison against the current build on
     fixed text (qwen4_dbg parity / verify8 hooks): top-1 agreement >= 99% over >= 2,000 positions, mean |NLL diff|
     <= 0.01, none flipped where the reference was sure by >= 2 nats (the thresholds of `yasakani selfcheck`). Then
     greedy text of the 4 bench prompts read by eye, then `code-quality-test.py` (temp 0) within 2 checks of the
     current run.
3. **Speed gate.** `yasakani bench` 4 prompts x 2 runs (draft on and off), plus the real-code depth run
   (12.6K / 51.8K / 97.6K) for anything touching attention or prefill. Keep a change only if it is faster outside
   noise (draft-on numbers move ±15% with acceptance: compare tokens/pass and ms/round, not only tok/s).
4. **Profile before and after** with the LD_PRELOAD roctracer tool (`ktrace`), per-kernel µs/step, so each step's
   gain is attributed.
5. GPU hygiene: one model at a time, router stopped and restarted (`switch-model.sh router nothink`), long runs
   detached with an EXIT trap, MemAvailable watchdog.
6. Commit on the branch after each kept step, with the measured numbers in the message. Push to `fork` only when the
   user asks; never to `origin`.

---

## Phase 0: measure the ceilings (half a day)

Know the targets before optimising.

* **0.1 Bytes per token, exactly.** From the `.yskn` tensor table: every weight read in an M=1 step (dense Q8_32
  trunk, LM head, HC, router, shared expert, 8 routed LNORD experts x 40 layers, KV at a given depth). Roofline =
  bytes / 640 GB/s. Also measure achievable bandwidth with a plain streaming kernel (non-temporal loads) to replace
  the 640 nominal.
* **0.2 Verify-round roofline.** Log the number of distinct experts the 8 rows of a verify round route to, per
  layer, over the bench prompts. Bytes per round = trunk + head + distinct experts. This sets how far WMMA can take the
  verify path; the rest is the drafter's acceptance.
* **0.3 Current M=8 and prefill profiles.** ktrace of draft-on decode (per-kernel µs per round) and of a 16K prefill
  (per-kernel ms), saved next to `ktrace-m1.txt`.
* **0.4 WMMA layout notes.** A unit test that checks the gfx12 fragment layouts of
  `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12` and `..._i32_16x16x16_iu8_w32_gfx12` (which lane holds which A/B/C
  element) against a scalar reference, in `src/hip/test_q4_hip_compat.cpp`. Everything later depends on this.

**Done 2026-12-06:**
* 0.1 (`tools/hip/q4_bytes_per_token.py`): **3.03 GB of weights per M=1 step** (max-quality v2): gdn.qkvz 755 MB,
  lm_head 509 + 32 MB, routed experts 503 MB (w13 336 + w2 168), gdn.out 252, qsa.qkv 189, HC down/up x2 336, shared
  expert 126, qsa.o 84, the rest small. Ceiling 4.73 ms (211 tok/s) at 640 GB/s, 5.05 ms (198) at 600. Now 7.76 ms =
  61-65% of it: ~2.7-3.0 ms a token of overhead to find.
* 0.4 (`src/hip/test_wmma_layout.hip`): the gfx12 wave32 layouts above hold for bf16->f32 (max rel err 7e-7) and
  signed iu8->i32 (exact).

* 0.3 (drafted decode, `benchmarks/yasakani/hip-port-2026-12-06/ktrace-m8-draft.txt` in local-llm-benchmarks; the
  tracer needs `LD_PRELOAD="/opt/rocm/lib/libamdhip64.so .../libktrace.so"` under Python): ~626 verify passes,
  **~19 ms GPU per pass = 2.4x an M=1 step** (21 ms wall). Per pass:

  | kernel group | ms / pass | bytes / pass | at 600 GB/s | gap |
  |---|---:|---:|---:|---:|
  | LNORD MoE w13 + w2 (direct, M=8) | 4.32 | ~41 experts x 1.57 MB x 40 layers? (0.2 will count) | ~4.3 if 41 | likely ~0 |
  | dense Q8 `k_hip_q8_mt_rows<0>` (qkvz/qkv/out/o, 80 calls) | 3.03 | 1.38 GB | 2.3 | 0.7 |
  | **bf16 `k_linear_tc_gemm<2>` (qsa.idx_qk x10, L1 ple key/val proj; mma stand-in, rows/64 CTAs)** | **1.61** | 68 MB | 0.11 | **1.5** |
  | **HC up/down M=8 (`k_dt_hc_pre_*_tc_m8`, 162 calls)** | **1.93** | 336 MB | 0.56 | **1.4** |
  | split-K `k_hip_q8_mt_rows<1>` (40 calls, 25.7 µs each) | 1.03 | small | ~0.2 | 0.8 |
  | LM head verify `k_hip_q8_mt_rows<2>` | 0.98 | 540 MB | 0.90 | ~0 |
  | DFlash2 LM head top-16 | 0.87 | 540 MB | 0.90 | ~0 (inherent: 2nd head read) |
  | router, bf16 small linears, linear_tc_m8_fast, GDN state, quant, ... | ~3 | | | launch-bound |

* Phase 1.1 as first planned (WMMA for dense Q8 M=8) is **not** the lever: on the RX 9070 XT the current M=8 kernel
  costs ~the same at T=8 as at T=1 (`src/hip/bench/bench_q8_mt.hip`), so it is load-bound, not arithmetic-bound.
  Non-temporal loads gave 1.7x there for 25 MB matrices but **nothing on the R9700 in the real decode** (21.0 vs 21.1
  ms per pass, `YSKN_HIP_Q8MT_NT`, kept on as harmless). **New Phase 1 order:** (a) bf16 M=8 linears: a row-per-wave
  bf16 GEMV like `k_hip_q8_mt_rows` (or bf16 WMMA), ~1.5 ms/pass; (b) HC up/down M=8 to M=1-like efficiency,
  ~1.4 ms; (c) split-K MODE 1 overhead, ~0.8 ms; (d) dense mt_rows<0> 74% -> 90% of bandwidth, ~0.7 ms. Together
  ~4.4 ms of ~19: draft-on ~187 -> ~230 tok/s. MoE WMMA only if 0.2 shows it is below bandwidth.

**Phase 1 progress** (A/B by ms per verify pass = time / passes, `bench --runs 2` twice per arm, alternating, so
draft acceptance differences between runs do not count; parity = `qwen4_dbg` MODE=m1m8 residual differences):

| step | switch | ms / pass before | after | parity |
|---|---|---:|---:|---|
| 1(a) bf16 M=2..8 linears: `k_hip_bf16_mt_rows`, a wave per row, activations as bf16 in LDS | `YSKN_HIP_BF16MT` | 19.37 | **17.95** (-1.42) | final-layer M=1 vs M=8 gap 0.11 (was 0.19) |
| 1(b) HC_pre M=2..8: `k_hip_hc_down_m8<4>` (4 rows x full K a CTA, x of all tokens in registers, reduce-scatter) + `k_hip_hc_up_m8` (a wave per column, lanes = 4 streams x 8 blocks); no ring buffer or atomics | `YSKN_HIP_HC8` | 17.56 | **16.70** (-0.86) | final-layer gap 0.13 (was 0.21) |

Together 1(a)+(b): 19.37 -> ~16.7 ms a pass (-14%); `bench` mean ~200 -> ~220 tok/s draft on.

Output: a table "kernel group: current µs, roofline µs, gap" for M=1, M=8 and prefill. Reorder the phases below
if it says something else is bigger.

## Phase 1: WMMA for the M=8 verify path (largest lever for drafted decode, 2-4 days)

Goal: verify round from ~2x to <= 1.3x an M=1 step plus the extra-expert bytes; draft-on bench 187 -> 230-260 tok/s.

* **1.1 Dense Q8 M=8 GEMV/GEMM** (qkvz, out, shared expert, HC, router): today row-per-wave with activations in
  LDS. New kernel: 8 activation rows padded to a 16-row WMMA tile (rows 8-15 zero or a second token batch), int8
  weights as the B operand, `iu8` WMMA with K=16 per instruction, per-32 fp16 scales applied to the i32 partials per
  32-wide K block (two WMMAs per scale block), fp32 accumulate. Weight loads stay non-temporal and coalesced; this
  stays memory-bound, the point is that the arithmetic stops costing more than the loads.
* **1.2 LNORD MoE M=8** (`k_q4_moe_lnord_*` M8 / direct paths): decode the codebook to int8 in registers (as the
  `sdot4` M=1 path does), then `iu8` WMMA instead of the shuffle `m16n8k32`. Group the 8 rows by expert first (rows
  routed to the same expert share one weight read); the deferred k-slice accumulator from 2026-12-05 maps onto WMMA
  accumulators directly.
* **1.3 LM head M=8** (`dense LNORD MT=8`, `LNORD M8 head`): same as 1.2.
* **1.4 Attention in verify** (QSA split + combine for 8 queries): bf16 WMMA for QK^T and PV where the tile is big
  enough; check at 12K and 98K depth.
* **1.5 Re-tune** draft depth (`--draft-depth`) and the hybrid-lookup thresholds once a round is cheaper: the best
  depth on a 5090-like cost ratio may be larger.

Risk: WMMA reorders sums, so drafted output changes in the last bits (already the case: float atomics in the verify
path). Use the parity gate (rule 2), not bit-identity.

## Phase 2: prefill (2-4 days)

Goal: 950 -> 2,000+ tok/s at 12K, 1,500+ at 98K.

* **2.1 Chunked GDN prefill under 64 KB of LDS.** Options, in order of preference:
  1. chunk-64 with the K/V/attention tiles stored as bf16 in LDS (87 KB -> ~44 KB), fp32 in registers. WY maths in
     bf16 WMMA with fp32 accumulators, the same precision class as the CUDA TF32 path (TF32 has a 10-bit mantissa,
     bf16 7, so check the parity gate carefully over long prompts, where GDN state errors compound);
  2. chunk-32 in fp32 (~43 KB), more chunks, scalar or f16 WMMA;
  3. split the 136-wide tiles across two workgroups of a WGP.
  Port the TF32 `mma.sync m16n8k8` calls of the chunk-64 file to WMMA either way.
* **2.2 Prefill GEMMs on WMMA:** dense Q8 GEMM (`iu8`), LNORD expert GEMM (codebook decode into LDS tiles, then
  `iu8`), LM head only for the last row. Tiles of 64x64 or 128x64 per workgroup, double-buffered global->LDS loads
  (real async copies do not exist on RDNA4; use plain loads issued one tile ahead).
* **2.3 QSA indexer and sparse attention at depth:** profile at 98K; bf16 WMMA for the indexer scores.
* **2.4 PLE / Engram lookups:** the table is read from the SSD at random rows (`--ple-mode mmap`). Measure how much
  prefill time is page faults; if large, try `--ple-mode` RAM (`.ple4` 10.6 GB fits in RAM next to everything
  else? check MemAvailable first) or a prefetch thread that touches the rows of the next chunk.

## Phase 3: plain decode, fewer launches (1-3 days, then a stretch goal)

Goal: 129 -> 140-150 tok/s; stretch 160+.

* **3.1 Remaining chains into one launch each** (spin-on-counter, as the four done on 2026-12-06):
  GDN conv + state + norm_gate; out projection + MoE combine + HC norm; the attention prep + split + combine on the
  10 QSA layers.
* **3.2 Quantisation into the consumer** everywhere it is still a separate kernel (`k_dt_quant_q8_fast` was 90
  calls a step before the f32-in GEMV; count what is left).
* **3.3 LNORD expert kernels from ~400 to ~600 GB/s:** wider loads per lane, codebook LUT in registers or LDS
  instead of global, check occupancy with `--save-temps` ISA dumps.
* **3.4 Stretch: one persistent kernel per layer.** All of a layer's stages in one launch with device-scope
  barriers between them; removes ~15 launch gaps a layer (~1.4 ms a token). Large and fragile (needs every stage to
  run with one grid shape); only after 3.1-3.3 show how much is left.

## Phase 4: Inkling-2 Mini (after its smoke test)

The port builds (`build_hip_ink2`, `YSKN_HIP_INK2=ON`); first GPU run is `run-inkling-hip-smoke.sh`.

* **4.1 Correctness:** `selfcheck` standard path (`--fast off`) and fast path (`--fast on`) against the RTX 5090
  reference. Debug whatever fails before any speed work.
* **4.2 Speed baseline:** `yasakani bench` draft on/off, ktrace M=1. Compare with llama.cpp 54 / 62 tok/s and
  Strata 68.
* **4.3 The same levers:** the M=1 tricks of Phase 3 (sdot4, f32-in GEMV, launch fusion), then WMMA for its
  flash-attention TC path, packed prefill and drafter verify (Phases 1-2).
* **4.4 Quality:** agent-eval at Inkling's own sampling (temperature 1.0, top-p 1.0) against Inkling Q8 on
  llama.cpp, 47/63.

## Order and checkpoints

1. Phase 0 (all of it), then decide with its table.
2. Phase 1.1 + 1.2 first (largest share of a verify round), checkpoint: bench draft on.
3. Phase 2.1 (prefill GDN), checkpoint: depth run.
4. Phase 4.1-4.2 (Inkling correctness + baseline) when a GPU slot is free between long runs.
5. Phase 1.3-1.5, 2.2-2.4, 3.x as Phase 0's table orders them.

At each checkpoint: update `benchmarks/yasakani/` in local-llm-benchmarks with the raw output, the write-up
`yasakani.md`, and the site (build.py, deploy.sh, screenshot).
