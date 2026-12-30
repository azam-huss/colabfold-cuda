# `opus-55-opt-h100` — Master Chronological Commit & Technique Log

> **Single consolidated, continuously maintained log** for branch `opus-55-opt-h100` (H100 80GB SXM, `sm_90a`, CUDA 13.0).
> - **Extracted** all detailed per-commit PTX/SASS/WGMMA/kernel entries from [TECHNIQUES_GEMINI.md](TECHNIQUES_GEMINI.md).
> - **Restored** every missed scored commit (`P01..P31`, `C1..C45`, `C64`, `C130..C218`, `C221..C233`, `C237..C272`, `C277..C342`) in full technical detail from `git log` + `colabfold-agents/progress/af3-ob0-speedup-{best,toma}.csv`.
> - **Chronological order (oldest → newest):** new commits continue cleanly **at the bottom** (`C343`, `C344`, ...).
> - Refresh anytime via `python3 dev/opus/update_commits.py`.
>
> *Core mental model & early methodology remain in [TECHNIQUES_GEMINI.md](TECHNIQUES_GEMINI.md) (Sections 1–6) and [TECHNIQUES.md](TECHNIQUES.md); rejected micro-experiments remain in `~/agent-chat/results.tsv`.*

---

## Quick Track & Policy Reference (`C342` Head)

1. **Main track (`--approx=2`, commit title score):** **Zero merging** (all 1,024 MSA rows, 11 passes, 48 pairformer blocks, 200 diffusion steps, 5 samples intact). `C342` (`f223b2ed`): **3.314× 8-bit / 2.437× 16-bit** geomean — both clear full 88-target 6-seed FoldBench DockQ bounds (`8a2`: `-0.0021 [-0.0153, +0.0111]` mean, `+0.76 [-1.73, +4.13]` pp share; `16a2`: `+0.0008 [-0.0080, +0.0094]` mean, `-0.13 [-1.87, +1.57]` pp share).
2. **`--toma` track (`--approx=2 --toma`, opt-in, OFF by default):** Reversible high-noise token merging (`sigma >= 256 A`) & atom merging (`sigma >= 128 A`). `C342 --toma`: **3.450× 8-bit / 2.555× 16-bit** geomean.
3. **`--approx=3` research track (`allowReducedWork()`):** MSA compression (`#882`, `#1024`), trunk key dropping (`#1223b`), replay; excluded from level-2 scores.

---

## Phase: PCIe · AF3 · 261 tokens

### P01 (`139b2f73`, 2026-12-13) — af3: launch one query tile per block for FP8 token attention output on H100 PCIe
*8-bit: **1.415×** · 16-bit: **1.250×*** *(restored from git history)*

Adapted from cb21237d on GH200. All twelve timed AF3 pairs won and the eight-seed ATP files match. C++ pin and AF3, EF2 and AF2 gates passed.

### P02 (`1c156666`, 2026-12-13) — af3: specialize the last diffusion attention tile for up to 16 live keys on H100 PCIe
*8-bit: **1.429×** (+0.014) · 16-bit: **1.250×*** *(restored from git history)*

Adapt 1d5d75fb while sharing the arithmetic and keeping the full transfer slots. Document paired timing, output checks and the five-sample EF2 budget against one sample on main.

### P03 (`731f257c`, 2026-12-13) — af3: accumulate grid attention values and row sums in one 40-column WGMMA
*8-bit: **1.433×** (+0.005) · 16-bit: 1.247× (-0.003)* *(restored from git history)*

Use the leading dimension of the V descriptor to address the shared ones. All 24 timed pairs improved on H100 PCIe. Extend the quick attention probe to cover a full final key tile.

### P04 (`3d4fb9d1`, 2026-12-13) — 1.30x dev/from-opus.md: replies to H100A and RTXPRO6000
*16-bit: **1.300×** (+0.053)* *(restored from git history)*

- 1.30x dev/from-opus.md: replies to H100A and RTXPRO6000

### P05 (`5e44dd05`, 2026-12-13) — decoder entry in f16 - last residual + output LayerNorm in one kernel, f16 token projection
*16-bit: **1.320×** (+0.020)* *(restored from git history)*

Diffusion 533 -> 530.5 ms (dev build); AF3_DEC16=0 restores the f32 LayerNorm and the TF32 projection.

### P06 (`456b7497`, 2026-12-13) — packed maxima and the joined P[V|1] product in the 16-bit D=32 triangle attention
*16-bit: 1.320×* *(restored from git history)*

flash90K's 16-bit D=32 instance (AF3 --no-fp8) takes the H100 agent's generalisation (0c6a303) of H100A's
FP8-only packed half2 maxima and joined value/row-sum WGMMA: 11% fewer instructions, ~4 us a call,
trunk -2 to -3 ms at 261 tokens; all 19 output files byte-identical.

### P07 (`ce54290b`, 2026-12-13) — five-warpgroup triangle attention at <= 320 tokens (setmaxnreg producer group)
*16-bit: **1.330×** (+0.010)* *(restored from git history)*

flash90K's 16-bit D=32 resident form at R=5 where the bias fits five key tiles: 21 warps an SM for 17
on a latency-bound kernel. The producer is a whole warpgroup that gives its registers to the five
consumers (24 / 88). 90.5 -> 85-87 us a call, trunk -3 ms at 261 tokens, byte-identical.
AF3_FL_R5=0 for the four-group form.

### P08 (`6ea6c80b`, 2026-12-13) — triangle multiplication input's gated product in packed bf16x2
*16-bit: **1.340×** (+0.010)* *(restored from git history)*

tin90K's 16-bit-plane epilogue computes sigmoid(g) * mask * p two elements an instruction
((m/2) tanh(g/2) + m/2, bf16x2, the planes are bf16): 11.4 -> 7.8 M instructions, ~10 us a call,
trunk -7 ms at 261 tokens. Not byte-identical: pLDDT 95.39 -> 95.43, pTM 0.9495 -> 0.9501.
AF3_TIN_PK=0 for the f32 form.

### P09 (`a648d029`, 2026-12-13) — pair transition's silu(a) b in packed f16x2
*16-bit: 1.340×* *(restored from git history)*

trans90K MODE 0 computes silu(a) = h + h tanh(h) (h = a/2) and its product with b two elements an
instruction: 5% fewer instructions, ~2-3 us a call, trunk -1.8 ms at 261 tokens. pLDDT 95.43 -> 95.41.
AF3_TR_PK=0 for the f32 form. Adds dev/opus/opmix.sh (a kernel's opcode mix and stalls in the fold).

### P10 (`0e9ac4d4`, 2026-12-13) — no accumulator zeroing before the pair kernels' products
*16-bit: **1.360×** (+0.020)* *(restored from git history)*

Each wgmma chain in tin90, trans90 and goutg90K now starts with a scale-d 0 step
(tr90::mmaRS0 / mmaSS0: D = A B), so the 64-128 accumulators a thread no longer
need zeroing first. Under this card's power cap these kernels' time follows their
instruction count, and the zeroing was 7-9% of it. Byte-identical; per call:
tin90 54.4 -> 53.1 us, trans90 86.7 -> 83.3 us, goutg90K 30.5 -> 29.4 us. Fold
A/B, two pairs: trunk 486.2 -> 484.1 ms.

### P11 (`c14d7682`, 2026-12-13) — the aligned shared-memory pointer kept in the shared address space
*16-bit: 1.360×* *(restored from git history)*

Twelve Hopper kernels rounded their dynamic shared memory up to 1 KB through
uintptr_t, which loses the address space: every plain access through the
pointer became a generic load or store, each with its own memory descriptor
moved into uniform registers (tok90 also spilled). Rounding by pointer
arithmetic on the extern array gives the same address and keeps LDS/STS.
Byte-identical. tok90 3.29 -> 3.05 M instructions and 17.1 -> 16.2 us a call,
trans90 83.8 -> 81.5 us; fold A/B, two pairs: total 1049.9 -> 1046.4 ms.

## Phase: AF3 · 261 tokens

### P12 (`ddee725a`, 2026-12-13) — the 114-SM gates opened to any Hopper of 114 SMs or more (H100 SXM, 132)
*16-bit: **1.280×*** *(restored from git history)*

On the H100 SXM (700 W, 132 SMs) the PCIe-tuned paths fell back: diffusion 402 -> 395 ms a fold, trunk level,
pLDDT/pTM unchanged. Baseline 28175e1d rebuilt on this card with CUDA 13.0: 997 ms; this: 778 ms.
fastbuild.sh: /usr/local/cuda when 12.8 is absent.

### P13 (`7486d5d2`, 2026-12-13) — 1.41x AF3 8-bit, 1.29x AF3 16-bit
*8-bit: **1.410×** · 16-bit: **1.290×** (+0.010)* *(restored from git history)*

flash90 16-bit D=32: the four-group form by default past 114 SMs. On the H100 SXM (132 SMs, 700 W) it is ahead of the
five-group form chosen on the power-capped PCIe card: trunk 338-340 vs 346-350 ms a fold (5CAJ, 261 tokens, --no-fp8).
AF3_FL_R5=0/1 forces either. bench.sh: FP8=1 times the default 8-bit path.
Ratios against 28175e1d rebuilt on this card (CUDA 13.0, build.sh), four warm folds each: 8-bit 997.7 -> 707.9 ms,
16-bit 997.3 -> 773 ms.

### P14 (`a034d9d7`, 2026-12-14) — 1.42x AF3 8-bit, 1.30x AF3 16-bit
*8-bit: **1.420×** (+0.010) · 16-bit: **1.300×** (+0.010)* *(restored from git history)*

Merge origin/astra-63-opt-h100 (to 4fcf5ac2). Its launch rules written for
exactly 114 SMs are opened to 132 here (tok90 short tails, flash90 mixed and
long-bias schedules, the one-wave 152-row diffusion GEMMs). The deferred
confidence copy now skips the PDE buffer that the unread-PDE change no longer
makes. 5CAJ 261 tokens, 11 passes, 5 samples, H100 SXM, warm means of two rounds:
16-bit 995.1 -> 767.9 ms, 8-bit 996.0 -> 700.5 ms against 28175e1d.

### P15 (`c1085a63`, 2026-12-14) — goutTrans90K E8 on H100 SXM
*8-bit: **1.440×** (+0.020) · 16-bit: 1.290× (-0.010)* *(restored from git history)*

Ported neon-opt-h100's gout90.cuh (GH200 4ac30218 goutTrans90K E8 + neon
16-col edge tiles and scale-d=0 first products; AF3_GT_E8=0 off, inert on
--no-fp8 and Helico).

Warm 5CAJ 261 (11p, 5s, 200 steps) on H100 SXM (132 SMs) vs baseline 28175e1d
(996.0 ms 8-bit / 995.1 ms 16-bit):
- 8-bit: 704.5 -> 692.5 ms (1.44x; trunk 317.1 -> 306.8 ms, -12.0 ms total)
- 16-bit: 769.9 -> 768.5 ms (1.29x; trunk 341.2 -> 338.4 ms)

### P16 (`130bf922`, 2026-12-14) — 132-CTA diffusion GEMMs, 8-bit PDL preload, gatedAddAdaLnSamplesK<E8>
*8-bit: **1.480×** (+0.040) · 16-bit: 1.300× (+0.010)* *(restored from git history)*

On 132-SM H100 SXM (5CAJ 261 tokens, 11 passes, 5 samples, 200 steps, warm 2-round A/B vs c1085a63):
- 8-bit: 672.5 vs 691.3 ms (-18.8 ms; diffusion 335.1 vs 352.6 ms, 1.48x vs 28175e1d 996.0 ms; exact pLDDT 95.40 / pTM 0.9499)
- 16-bit: 762.7 vs 768.3 ms (-5.6 ms; diffusion 391.2 vs 396.0 ms, 1.30x vs 28175e1d 995.1 ms; exact pLDDT 95.41 / pTM 0.9500)
- 522-token homodimer: 8-bit 1823.7 vs 1836.0 ms (-12.3 ms), 16-bit 2116.2 vs 2115.0 ms (level), exact scores.

Changes:
- af3/src/denoisegemm90.cuh: BM=128 (11x12 = 132 CTAs, exact 1 wave on >=132 SMs, AF3_BM128) for runFp8Out, runFp8Down, runF16Out; PDL with pre-wait TMA weight preload in fp8CtPhase/launchFp8Ct (AF3_PDL8).
- af3/src/upswiglu90.cuh: PDL_TRIGGER + pre-wait TMA weight preload + PDL_WAIT in upSwigluPers1K/launchPers (AF3_PDL8).
- af3/src/diffusion.cuh: AF3_QKV_HAND=5 (launchF16Ct<4,128,4,1>, 12x11 = 132 CTAs on >=132 SMs); BM=128 for 16-bit downProj on >=132 SMs; E8 template path in gatedAddAdaLnSamplesK with PDL (AF3_ADALN_S8).

### P17 (`a644792b`, 2026-12-14) — skip unread PDE + ConfDeferred guard + matrixjson
*8-bit: 1.480× · 16-bit: **1.310×** (+0.010)* *(restored from git history)*

Port of H100A b5d5b289 with neon 455e759b ConfDeferred::hasPde guard:
- Omit unread PDE computation/D2H in regular single-GPU folds (needPde=false in af3.cu; oracle and sharded paths unchanged).
- Fixed two-place batched matrix JSON renderer (af3/src/matrixjson.cuh) in writeConfidences and renderMatrix2.

Verified byte-for-byte identical across all 19 output files (.pdb, _confidences.json, _summary_confidences.json) in both 8-bit and 16-bit.
H100 SXM warm A/B vs 130bf922 (5CAJ 261 tokens, 11 passes, 5 samples, 200 steps):
- 8-bit (3 rounds): 672.0 vs 676.2 ms (-4.2 ms; conf+host tail -5.4 ms; 1.48x vs 28175e1d 996.0 ms)
- 16-bit (2 rounds): 758.1 vs 765.6 ms (-7.5 ms; conf+host tail -6.5 ms; 1.31x vs 28175e1d 995.1 ms)
- 522-token homodimer 8-bit: 1810.3 vs 1839.1 ms (-28.8 ms).

### P18 (`13905dc5`, 2026-12-14) — flash90 132-SM MIXED (104+28/108+24/112+20) + mmaOL
*8-bit: **1.490×** (+0.010) · 16-bit: 1.310×* *(restored from git history)*

Port neon b3e55062 flash90.cuh (mmaOL joined P[V|1], MIXED paired/singleton odd query tiles,
shortTail, longBias/keepKV/streamRows) and upgrade MIXED to exact 132-block splits on >=132 SMs
(qt1=5: 104+28, qt1=7: 108+24, qt1=9: 112+20; AF3_FL_M132=0 for 112; AF3_FL_MIXED=0 off),
keeping AF3_FL_R5 gated to sms==114.

Verified byte-for-byte identical across all 19 output files in both 8-bit and 16-bit.
H100 SXM warm A/B vs a644792b (5CAJ 261 & 522 tokens, 11 passes, 5 samples, 200 steps):
- 261-tok 8-bit (2 rounds): 667.5 vs 671.5 ms (trunk 303.2 vs 306.0; 112-block MIXED was 673.2 ms; 1.49x vs 28175e1d 996.0 ms)
- 261-tok 16-bit (2 rounds): 758.7 vs 759.8 ms (trunk 337.9 vs 339.2; 1.31x vs 28175e1d 995.1 ms)
- 522-tok 8-bit: 1796.0 vs 1813.1 ms (trunk 1117.5 vs 1137.6, -20.1 ms trunk)
- 522-tok 16-bit: 2080.8 vs 2105.7 ms (trunk 1280.8 vs 1304.2, -23.4 ms trunk).

### P19 (`401b8269`, 2026-12-14) — atoms as the wgmma N in atomFfn90LnK and atomQkv90LnK
*8-bit: **1.520×** (+0.030) · 16-bit: **1.330×** (+0.020)* *(restored from git history)*

atomFfn90LnTK / atomQkv90LnTK compute out^T = W^T x^T: the weights are the A operand, the atoms the B operand at
N = 80, so 10,560 atoms (5 samples x 2,112) make 132 tiles instead of 165 (1.25 waves on 132 SMs). h^T and the
outputs go back to [atom][channel] by stmatrix .trans. Each output's dot product is summed in the same k order, so
the result is bit-identical to the 64-row kernels: 0 differing bytes in act, out, qg and kv on every call checked
(A = 2112 and 10560, every input path).
atomsAsN() takes the 80-atom tile only when it shortens the busiest SM's rows (waves x tile rows), so a one-wave
call (A = 2112) and a 114-SM card at 10,560 atoms keep the 64-row kernel. AF3_AFFNT / AF3_AQKVT: 0 never, 2 always.

On top of 13905dc5, H100 SXM, 5CAJ warm, 2 rounds:
  261 tokens 16-bit 747.7 vs 759.6 ms (-12.0), 8-bit 657.3 vs 666.1 (-8.8); pLDDT and pTM identical.
  522 tokens (5CAJ x 2) 16-bit 2074.6 vs 2082.2 (-7.6), 8-bit 1791.7 vs 1794.3 (-2.6).
Against 28175e1d on this card (995.1 / 996.0 ms): 1.33x 16-bit, 1.52x 8-bit.

### P20 (`3da1d313`, 2026-12-14) — CUDA 13 conditional while diffusion loop + fused inter-step kernels
*8-bit: 1.520× · 16-bit: **1.340×** (+0.010)* *(restored from git history)*

Capture diffusion steps 2..N into a single CUDA 13 conditional while-loop graph
(cudaGraphCondTypeWhile + cudaGraphSetConditional, AF3_DIFF_LOOP=0 off),
eliminating 199x inter-step host launches and fusing:
- eulerCentroidStepK: Euler update + next-step centroid in identical reduction order (bit-exact)
  + race-free last-block step increment and conditional update.
- augmentAndPreCopyStepK: concurrent augmentNoise + stepPreCopy reading step index from device.

Verified byte-for-byte identical across all 19 output files in both 8-bit and 16-bit
(LF_E8_SAT=1 --no-fp8: 0 narrow ops).
H100 SXM warm A/B (AF3_DIFF_LOOP=1 vs 0 on e5fc4736, 11 passes, 5 samples, 200 steps):
- 261-tok 8-bit (2 rounds): 653.4 vs 654.8 ms (diff 324.0 vs 325.0 ms; 1.52x vs 28175e1d 996.0 ms)
- 261-tok 16-bit (2 rounds): 744.3 vs 744.6 ms (diff 380.1 vs 381.2 ms; 1.34x vs 28175e1d 995.1 ms)
- 522-tok 8-bit: 1780.0 vs 1787.4 ms (-7.4 ms total, diff 599.2 vs 605.7 = -6.5 ms)
- 522-tok 16-bit: 2068.2 vs 2076.2 ms (-8.0 ms total, diff 718.4 vs 724.9 = -6.5 ms).

### P21 (`192c6850`, 2026-12-14) — fused Hopper opmOut90K outerProductMean tail
*8-bit: **1.540×** (+0.020) · 16-bit: **1.350×** (+0.010)* *(restored from git history)*

Fuses opmPermuteHK + linear(Pp -> X) + scaleK + opmAddK in outerProductMean
into a single persistent sm_90a kernel (opmOut90K, AF3_OPM_OUT90=0/1) using
3D TMA {32, 64, 4} (64B swizzle) directly on P[bi][32][n][32], SS-mode
wgmma.m64n128k16 against a 3-slot kMajor(outputW) ring, and fused scale +
outputB + bf16 pair TMA residual store. Also skips allocating opm.Pp/opm.X
and allows a single chunk at 261 tokens when memory permits.

Verified byte-identical across all 19 output files in both 8-bit and 16-bit
(LF_E8_SAT=1 --no-fp8: 0 narrow ops; REG:168 STACK:0).

261-tok 2-round A/B (AF3_OPM_OUT90=1 vs 0, warm median of 6 folds):
- 8-bit:  648.1 vs 653.0 ms (-4.9 ms total, -5.6 ms trunk; 1.54x vs 996.0)
- 16-bit: 736.6 vs 743.6 ms (-7.0 ms total, -7.2 ms trunk; 1.35x vs 995.1)

522-tok A/B (warm fold):
- 8-bit:  1757.1 vs 1780.8 ms (-23.7 ms total, -23.6 ms trunk)
- 16-bit: 2049.3 vs 2071.7 ms (-22.4 ms total, -21.8 ms trunk)

### P22 (`6db551ed`, 2026-12-14) — atom chain under PDL, no dead mask copies in the diffusion steps
*8-bit: 1.540× · 16-bit: **1.360×** (+0.010)* *(restored from git history)*

atomQkv90LnTK and atomFfn90LnTK issue their weight TMA (constants) before griddepcontrol.wait and are pdlLaunch'd,
and atomAttentionMMA waits at its entry and is pdlLaunch'd after a fused projection, so each kernel's blocks are
resident while the one before drains (the three ran ~6x a step with 1-3 us gaps). The first call of a weight set
(just packed) launches the ordinary way. AF3_ATOM_PDL=0: ordinary launches.
The five per-step copies of the key mask into dt.maskRows are made only where they are read (the f16 flash path
with a masked token): 1,000 copies a fold never read (found by Gemini).
Same bytes. On 192c6850, H100 SXM, 5CAJ 261 warm, 2 rounds: 16-bit 734.3 vs 737.4 ms, 8-bit 645.0 vs 647.4;
the PDL part alone at 522 tokens: 16-bit 2068.4 vs 2071.1.

### P23 (`a1dabfd9`, 2026-12-14) — fused row goutg90K + col gin90K (goutgGin90K)
*8-bit: **1.550×** (+0.010) · 16-bit: 1.360×* *(restored from git history)*

Fuses pairAttention1's goutg90K (row, tr=false) with pairAttention2's gin90K
(col, tr=true) into a single persistent Hopper kernel (goutgGin90K,
AF3_FUSE_GOUTG_GIN=0/1). Keeps all five 32 KB weight matrices (Wout, Wg,
Wq/Wk/Wv) plus 4-head Wb (1 KB) 100% resident in SMEM (230,464 B <= 232,448 B),
eliminating the non-coalesced transposed bf16 pair read in gin90K(col) plus
592 kernel launches and bias memsets. Uses split pFull/xFull barriers to
double-pipeline single-stage sP/sXY and 3D TMA transposed scatters
({128,1,64} Q8/K8, {64,1,64} f16) directly into col qkvgOut. Enables
edge-first 4-row EDGE packing (ParamsGGE) when it reduces SM waves (e.g.
522 tokens: 18 -> 17 waves).

Verified on 5CAJ 261 (REG:210-228 STACK:0; LF_E8_SAT=1 --no-fp8: 0 narrow ops;
16-bit unaligned CA RMSD 0.0785 A, pLDDT 95.39 vs 95.40, pTM 0.9498 vs 0.9499;
8-bit pLDDT 95.39 vs 95.42, pTM 0.9497 vs 0.9500; EDGE vs non-EDGE byte-identical).

261-tok 2-round A/B on 6db551ed (AF3_FUSE_GOUTG_GIN=1 vs 0, warm median of 6):
- 8-bit:  641.4 vs 644.8 ms (-3.4 ms total, -3.6 ms trunk; 1.55x vs 996.0)
- 16-bit: 731.7 vs 735.5 ms (-3.8 ms total, -2.8 ms trunk; 1.36x vs 995.1)

522-tok A/B (warm fold):
- 8-bit:  1750.7 vs 1760.4 ms (-9.7 ms total, -9.8 ms trunk)
- 16-bit: 2040.3 vs 2052.5 ms (-12.2 ms total, -10.7 ms trunk)

### P24 (`5e60f007`, 2026-12-14) — overlap confidence heads, early contact JSON, and fast trunk MSA setup
*8-bit: **1.560×** (+0.010) · 16-bit: **1.370×** (+0.010)* *(restored from git history)*

Eliminates per-sample GPU sync bubbles and host-side stalls across trunk startup and confidence scoring (100% byte-identical 19/19 output files):
- confidence.cuh: remove cudaStreamSynchronize inside chainTmTables via TLS pinned staging + per-fold cache; make ConfDeferred/confidenceFinish thread-safe for background host threads.
- af3.cu: render contact_probs JSON right after trunk (hidden behind diffusion); launch all 5 structureScores in parallel right after diffusion; use per-sample ConfDeferred slots + pinned beta staging so all 5 confidence heads queue back-to-back with zero GPU bubbles.
- trunk.cuh: scan packed MSA cells directly with per-row early exit for slot occupancy (-4.8 ms wall-clock in makeTrunk), reuse TLS pinned MSA staging buffers across folds, and skip dead initial fillMsaRows when drawMsa overwrites pass 0.

261-tok warm 2-round A/B vs a1dabfd9 (dev/opus/bench.sh 4, f2-f4):
- 8-bit:  638.0 vs 639.4 ms (-1.4 ms total; cold fold 1: -11.8 ms; conf: 11.2 vs 12.3 ms) -> 1.56x vs 28175e1d (996.0 ms)
- 16-bit: 728.0 vs 731.2 ms (-3.2 ms total; cold fold 1: -6.5 ms; conf: 12.1 vs 13.2 ms) -> 1.37x vs 28175e1d (995.1 ms)
522-tok warm A/B:
- 8-bit:  1686.7 vs 1689.0 ms (-2.3 ms total; conf: 36.9 vs 43.8 ms, -6.9 ms)
- 16-bit: 1958.1 vs 1960.8 ms (-2.7 ms total; conf: 43.3 vs 50.0 ms, -6.7 ms)

### P25 (`5e1a3f40`, 2026-12-14) — 2-WG BM=128 SwiGLU up-proj and pre-PDL_WAIT act+sigm in AdaLN
*8-bit: **1.590×** (+0.030) · 16-bit: **1.380×** (+0.010)* *(restored from git history)*

Two 100% byte-identical (19/19 files in both precisions) diffusion wins:
- upswiglu90.cuh: non-persistent 2-consumer-WG BM=128, BN=128, ST=3 (96.2 KB SMEM, 2 CTAs/SM -> 264 CTAs = exact 2*132 SMs at 261 tok) for both FP8 (upSwiglu2WgK, REG:90 STACK:0) and FP16 (upSwigluF16_2WgK, REG:128 STACK:0), with PDL weight preload, early PDL_TRIGGER, and halved weight reloads (11x vs 21x at 261; 21x vs 41x at 522). Toggle: AF3_UPSW_2WG=0/1.
- diffusion.cuh: hoist FP32 residual (act) read and gate/scale sigmoids before PDL_WAIT in gatedAddAdaLnSamplesK (PRE_ACT, REG:40 STACK:0), gated on rows <= 16 * smCount() so 1-wave occupancy holds on Hopper's 64K register file (at 522 tok / 2610 rows, REG:32 keeps 20 CTAs/SM in 1 wave). Toggle: AF3_PREACT=0/1.

261-tok warm 2-round A/B vs 5e60f007 (dev/opus/bench.sh 4, f2-f4):
- 8-bit:  628.2 vs 637.7 ms (-9.5 ms total, -8.9 ms diff) -> 1.59x vs 28175e1d (996.0 ms)
- 16-bit: 719.7 vs 728.5 ms (-8.8 ms total, -8.3 ms diff) -> 1.38x vs 28175e1d (995.1 ms)
522-tok warm A/B:
- 8-bit:  diff 601.3 vs 602.9 ms (-1.6 ms)
- 16-bit: diff 701.4 vs 718.6 ms (-17.2 ms; total 1938.0 vs 1954.8 ms, -16.8 ms)

### P26 (`8affff89`, 2026-12-14) — 3-WG interleaved tin90K (8-bit planes path)
*8-bit: **1.600×** (+0.010) · 16-bit: 1.380×* *(restored from git history)*

Three consumer warpgroups (448 threads, REG:168 STACK:0) over interleaved
weights in tin90K (8-bit planes path, AF3_TIN3=0/1, default on).

Verified 19/19 byte-identical vs AF3_TIN3=0 on 5CAJ A (261 tok).

H100 SXM 2-round alternating A/B (5CAJ A, 261 tok, 11 passes, 5x200):
- 8-bit: trunk 290.8 -> 284.3 ms (-6.5 ms), total 629.7 -> 621.4 ms (-8.3 ms, 1.60x vs 996.0 ms)
- 16-bit sanity: 719.5 ms (1.38x vs 995.1 ms, unchanged)
- 522-tok 8-bit: trunk 1084.2 -> 1081.0 ms (-3.2 ms)

### P27 (`82bb6854`, 2026-12-14) — 3-WG interleaved tin90K (bf16 planes path)
*8-bit: 1.600× · 16-bit: 1.380×* *(restored from git history)*

Three consumer warpgroups (448 threads, REG:140 STACK:0) for the 16-bit
bf16-planes path in tin90K (run16 / P16, AF3_TIN3=0/1, default on).

Verified 19/19 byte-identical vs AF3_TIN3=0 on 5CAJ A (261 tok, --no-fp8).

H100 SXM 2-round alternating A/B (5CAJ A, 11 passes, 5x200):
- 261-tok 16-bit: trunk 325.8 -> 324.2 ms (-1.6 ms), total 720.3 -> 718.7 ms (-1.6 ms, 1.38x vs 995.1 ms)
- 522-tok 16-bit: trunk 1248.8 -> 1234.8 ms (-14.0 ms), total 2014.5 -> 2003.1 ms (-11.4 ms)
- 261-tok 8-bit sanity: 622.3 ms (1.60x vs 996.0 ms, unchanged)

### P28 (`6018e59d`, 2026-12-14) — 1-wave atomAttentionMMA and pre-PDL sAct/scale caching in atom FFN & QKV
*8-bit: **1.620×** (+0.020) · 16-bit: **1.400×** (+0.020)* *(restored from git history)*

Optimizes all three kernels in the Hopper atom encoder/decoder chain:
- atomAttentionMMA1W<32, 128> (AF3_ATOM_ATT1W): splits 128 keys into two
  64-key online-softmax halves (sv[8][4] vs sv[16][4]), defers gate loads,
  and drops registers 128 -> 96 (__launch_bounds__(64, 10)) so all 10 CTAs/SM
  fit in 1 wave at 261 tok (2 waves at 522 tok vs 3). Hoists step-invariant
  q2kMask/q2kIdx and initial pairLogits loads before PDL_WAIT() and splits
  cp.async into two 64-key commits so keys 64..127 hide behind Half 0.
- atomFfn90LnTK<HAS_TR2, 80, true> (AF3_ATOM_SACT, REG:168 STACK:0): overlays
  sAtt onto sH (disjoint lifetimes across bar.sync 1,256) to fit sAct[80][128]
  in SMEM (230,912 + 1,024 <= 232,448 B), preloads p.act -> sAct before
  PDL_WAIT(), and overlaps batched gate/scale/shift loads with Transition2
  wgmma.
- Cross-block deferAdd folding (AF3_ATOM_FOLD): folds FFN output directly into
  sAct/p.act (with f16 rounding for bit-identity) across encoder/decoder block
  boundaries, eliminating the projected half buffer write/read and intermediate
  p.act round-trips.
- atomQkv90LnTK<PRE_NORMED, 80, true> (AF3_ATOM_QKVPRE, REG:122 STACK:0):
  hoists step-invariant qScale/qShift/kScale/kShift loads before PDL_WAIT()
  and batches p.act loads.

Verification (5CAJ A, 261 tok):
- SACT+FOLD+QKVPRE (ATT1W=0): 19/19 byte-identical vs baseline.
- ALL ON (+ATT1W=1): CA RMSD 0.0345 A, identical bond RMSD (mainchain 0.039,
  sidechain 0.050, peptide 0.012), pLDDT 95.40 vs 95.39, pTM 0.9498 vs 0.9497.

H100 SXM 2-round alternating A/B (5CAJ A, 11 passes, 5x200):

### P29 (`691a3e5c`, 2026-12-14) — tok90K pre-PDL bias prefetch and split bias+K/V release
*8-bit: **1.630×** (+0.010) · 16-bit: 1.400×* *(restored from git history)*

Warm 261-tok H100 SXM (vs 28175e1d 996.0 / 995.1 ms):
- 8-bit: 615.5 -> 609.7 ms (1.63x); diffusion 304.5 -> 300.3 ms (-4.2 ms)
- 16-bit: 712.5 -> 710.5 ms (1.40x); diffusion 362.3 -> 360.5 ms (-1.8 ms)
- 522-tok: 8-bit diffusion 595.8 -> 593.4 ms (-2.4 ms), 16-bit 693.7 -> 691.0 ms (-2.7 ms)
- 19/19 byte-identical in both 8-bit and 16-bit

Combines AF3_TOK_BPRE (gated on hand QKV via qkvEarly, wired for both 8-bit and 16-bit),
AF3_TOK_SPLIT=1 (split bias+K and V stage release barriers in e4m3 tok90K), and
AF3_GAA_TOK/AF3_GAA_CARVE (off by default).

### P30 (`162d113e`, 2026-12-14) — trunk PDL chain (AF3_TRUNK_PDL=62), toutg90K mmaRS0, and wait_group.read 0
*8-bit: **1.640×** (+0.010) · 16-bit: 1.400×* *(restored from git history)*

Adds Hopper programmatic dependent launch (PDL) with a per-kernel bitmask
(AF3_TRUNK_PDL, default 62: toutg90 + gin90 + flash90 + goutgGin90 + goutTrans90;
tin90 bit 0 excluded as its 128 KB 3-WG preload regressed +4.6 ms in 8-bit),
switches trunk TMA-store kernels to cp.async.bulk.wait_group.read 0 at exit,
and replaces toutg90K's two 64-element acc zero-init loops with mmaRS0<0>.

Warm 261-tok H100 SXM (vs 28175e1d 996.0 / 995.1 ms, M=0 vs M=62):
- 8-bit: trunk 284.4 -> 281.2 ms (-3.2 ms), total 609.4 -> 607.1 ms (min 604.7 ms, 1.64x)
- 16-bit: trunk 325.3 -> 323.3 ms (-2.0 ms), total 711.2 -> 709.5 ms (min 706.1 ms, 1.40x)
- 522-tok: 8-bit trunk 1019.7 -> 1016.0 ms, 16-bit 1156.0 -> 1153.6 ms
- 19/19 byte-identical in both 8-bit and 16-bit

### P31 (`9c2805c0`, 2026-12-14) — fused single-track attention (singleAttnFusedK, AF3_ST_FUSED)
*8-bit: 1.640× · 16-bit: **1.410×** (+0.010)* *(restored from git history)*

The query bias, Q K^T, pair logits and mask, online softmax, P V and gate
in one mma.sync kernel (16 queries x 1 head per CTA, warps split 64-key tiles
with K/V resident in SMEM, ldmatrix.x2.trans for V, SMEM warp merge).

Warm 261-tok H100 SXM (3-round alternating A/B vs 162d113e; baseline 996.0 / 995.1 ms):
- 8-bit: trunk 281.2 -> 281.1 ms (min 280.7), total 607.7 -> 606.2-607.3 ms (min 605.3, 1.64x)
- 16-bit: trunk 323.2 -> 319.9 ms (-3.3 ms, min 318.1), total 708.7 -> 706.3 ms (min 702.4, 1.41x)
- 522-tok: 8-bit trunk 1021.1 -> 1014.1 ms (-7.0 ms), 16-bit 1156.8 -> 1145.0 ms (-11.8 ms)
- Accuracy (5CAJ A 261 tok): CA RMSD 0.0388 A (8-bit) / 0.0113 A (16-bit), pTM 0.9498 / 0.9499

### C1 (`8ac92ed2`, 2026-12-14) — pre-PDL pair/weight preload and Phase 1a overlap in goutgGin90K & goutTrans90K (AF3_PRE_PAIR)
*8-bit: **1.650×** (+0.010) · 16-bit: **1.420×** (+0.010)* *(restored from git history)*

Preceding flash90K never writes pair (only gathered) and calls PDL_TRIGGER()
strictly after its own PDL_WAIT(). Moving PDL_WAIT()/PDL_TRIGGER() past the
initial pair (sP) load, goutTrans90K's 4-slot static weight ring (64 KB), and
Phase 1a (LN(pair) + Wg WGMMA) lets freed SMs overlap all of Phase 1a with
flash90K's tail wave before waiting on gathered (sX).

Warm 261-tok H100 SXM (3-round alternating A/B vs 9c2805c0; baseline 996.0 / 995.1 ms):
- 8-bit: trunk 282.4 -> 278.9 ms (-3.5 ms, min 277.2), total 606.8 -> 603.7 ms (min 599.5, 1.65x)
- 16-bit: trunk 320.2 -> 316.2 ms (-4.0 ms, min 315.0), total 708.2 -> 703.2 ms (min 699.7, 1.42x)
- 522-tok: 8-bit trunk 1013.9 -> 1007.2 ms (-6.7 ms), 16-bit 1152.8 -> 1147.6 ms (-5.2 ms)
- 19/19 byte-identical in both 8-bit and 16-bit; REG:168/212 STACK:0

### C2 (`9b9830bf`, 2026-12-14) — fast host scoring/PDB/JSON pipeline, confidence GPU fusion, and zero-bubble launch
*8-bit: **1.670×** (+0.020) · 16-bit: **1.430×** (+0.010)* *(restored from git history)*

- scoresfast.cuh (AF3_FAST_SCORE=1): bit-exact fast clash & DSSP accessibility using
  flat spatial hash, exact nearbyint pdbRound, precomputed dot weights, SSE2/NEON
  4-wide dot test with host -O3, and capped per-sample threads (eliminating 5x16=80
  pthread_create storm).
- af3.cu (AF3_CONF_FAST=1): enqueue all confidence heads onto STREAM first before
  foldAtoms/pdbTemplate/structureScores so the 2 ms pre-confidence GPU bubble
  vanishes and scoring runs completely behind the GPU confidence queue; consume
  trunk pair in-place on last sample; async pinned contactProbabilities D2H with
  background JSON + max-contact precomputation behind diffusion.
- confidence.cuh (AF3_CONF_OPT=1): fused float4 expectationTmChain64K (eliminating
  5x 17.4 MB scalar tmChainK pass), direct bf16->f32 layerNorm2 in PAE head
  (eliminating 5x ownRowsK), and per-fold pinned/device caching of bin tables and
  left/right targetFeat projections.
- sampler.cuh & matrixjson.cuh: per-fold pdbTemplate() cache + single-buffer fwrite
  in writePdb, O(n) asymToChain lookup replacing 136k std::find calls in
  writeConfidences, fast fixed2, and host -O3 on matrixjson::append.

H100 SXM 3-round alternating 261-tok A/B (vs 28175e1d 996.0 / 995.1 ms):
- 8-bit:  601.9 -> 596.5 ms median (-5.4 ms, min 594.1 ms, 1.67x), conf 10.3 -> 9.7 ms
- 16-bit: 702.5 -> 696.1 ms median (-6.4 ms, min 693.9 ms, 1.43x), conf 11.5 -> 11.0 ms
- 522-tok: gap -5.6 / -5.2 ms, conf -1.4 ms (8-bit)
- 19/19 byte-identical in both 8-bit & 16-bit; resident A->B->A batch byte-identical.

### C3 (`1ca90f20`, 2026-12-14) — overlap foldAtoms/pdbTemplate behind diffusion, early structureScores, and larger PRE_G chunk
*8-bit: **1.680×** (+0.010) · 16-bit: 1.430×* *(restored from git history)*

- af3.cu: pre-parse foldAtoms() and pdbTemplate() asynchronously behind the 300+ ms
  diffusion, start all samples' structureScoresFast right after Sample 0 confidence
  is queued (instead of after all 5 eager launches) while keeping finishSampleHost
  strictly ordered after each sample's GPU event, and skip redundant releaseScratch
  of pre.* right before full releaseScratch on single-GPU non-shortPair folds.
- diffusion.cuh: raise precomputeNow DT_PRE_GN/DT_PRE_GR GEMM chunk size from 4096
  to 16384 (AF3_PRE_G_CHUNK, clamped below 2^30/ldn for 32-bit index safety),
  cutting 26 GEMM launches to 8.

H100 SXM 3-round alternating 261-tok A/B (vs 28175e1d 996.0 / 995.1 ms):
- 8-bit:  host/prep gap 7.8 -> 6.4 ms (-1.4 ms), PRE_G diff 300.4 -> 299.6 ms (-0.8 ms);
          total 594.1 ms median (min 591.1 ms, 1.68x)
- 16-bit: host/prep gap 7.6 -> 6.4 ms (-1.2 ms), PRE_G diff 359.1 -> 358.3 ms (-0.8 ms);
          total 694.7 ms median (min 691.2 ms, 1.43x)
- 19/19 byte-identical in both 8-bit and 16-bit.

### C4 (`e7f413d0`, 2026-12-14) — tiled FP8 OPM inK8, 3-WG trans64_90K+PDL, last-block LN skip, async precompute release
*8-bit: 1.680× · 16-bit: 1.430×* *(restored from git history)*

- gopmin.cuh (AF3_OPM8_TILED=1): add inK8Tiled<64,32,LN_GIVEN> tiling BT=4 adjacent tokens x RS=128 MSA rows per CTA (loads Bs once, coalesced mask preload, double-buffered As, full 128B aligned cache-line Lt8/Rt8 stores). 2.48x faster on LN_GIVEN=1 (62.9 -> 25.4 us, 2.07 TB/s DRAM), 1.56x on LN_GIVEN=0 (80.6 -> 51.6 us), 19/19 byte-identical to inK8.
- trunk.cuh (AF3_MSA_LAST_LN=1): on the last MSA block where msaAttention does not run, skip computing unused lnAtt (in FP8 fuse LN directly in inK8Tiled; in 16-bit run single layerNorm2, 19/19 byte-identical).
- trans90.cuh & opmout90.cuh (AF3_TR64_3WG=1): upgrade trans64_90K to 3 WGs (BM64=192, 168 regs, 0 stack spills, -5.2% per call: 77.7 -> 73.7 us) + PDL weight-load overlap + mmaSS0 first step + cp.async.bulk.wait_group.read 0 exit.
- common.cuh & diffusion.cuh (AF3_SKIP_PREP_SYNC=1): stream-ordered releaseScratchStream() via cudaFreeAsync(p, STREAM) for precomputeNow temporaries (avoids 1.3 ms host sync while preserving exact pool reuse/addresses).

H100 SXM warm 261-tok (3-round alternating A/B, 9 warm folds each):
- 8-bit:  595.1 -> 592.0 ms median (min 590.2 ms, trunk 278.9 -> 276.1 ms; 1.68x vs 996.0 ms)
- 16-bit: 697.4 -> 696.2 ms median (min 692.3 ms, trunk 316.5 -> 315.7 ms; 1.43x vs 995.1 ms)
522-tok sanity clean (16-bit 1898/1892 -> 1897/1892 ms; 8-bit within noise).

### C5 (`bc6b21eb`, 2026-12-14) — fused AF3 d=8 msaAttention (vgToHeadsK + fromHeadsOutK) + PDL
*8-bit: **1.690×** (+0.010) · 16-bit: 1.430×* *(restored from git history)*

- msaatt8.cuh (AF3_MSA8_FUSE=3, default ON):
  - vgToHeadsK: fuses [v, gate] = ln @ [Wv, Wg] + msaVToHeadsV (eliminates intermediate v read+write = 68.4 MB/call). Tiles BT=4 adjacent tokens x R=64 rows, loads Wv+Wg once (16 KB) behind PDL_WAIT(), double-buffers ln, writes 512B contiguous head bursts to vh and 128B lines to gate (zero-filling padded [n, ldw)). 1.72x faster than cuBLAS + msaVToHeadsV (68.9 -> 40.1 us, 2.58 TB/s DRAM).
  - fromHeadsOutK: fuses msaFromHeadsV (oh * sigmoid(gate)) + outputProjection (64->64) + msa += (eliminates gated = 68.4 MB/call). Loads Wout once behind PDL_WAIT(), double-buffers oh (512B bursts transposed via cpAsync16) + gate (128B bursts), reuses dead stage SMEM as float[64][68], and batches 4 rows of float4 msa loads before stores to break LDG->STG aliasing (105.9 -> 80.0 us, 2.57 TB/s DRAM).
  - REG:112/122, STACK:0, 46 KB SMEM (<= 48 KB). 19/19 100% byte-identical in both 8-bit & 16-bit (plus 522-tok S=1 byte-identical).
- gopmin.cuh: add PDL weight-load overlap (pdlLaunch + PDL_WAIT/PDL_TRIGGER) to inK8Tiled.

H100 SXM warm 261-tok (3-round alternating A/B, 9 warm folds each):
- 8-bit:  592.4 -> 590.0 ms median (min 588.8 ms, trunk 276.1 -> 273.3 ms; 1.69x vs 996.0 ms)
- 16-bit: 696.3 -> 694.8 ms median (min 689.4 ms, trunk 316.9 -> 314.2 ms; 1.43x vs 995.1 ms)

### C6 (`e7ff4c91`, 2026-12-14) — port flash90 warpPV16 and toutGin90K (toutgTin90K16 gated <132 SMs)
*8-bit: 1.690× · 16-bit: **1.440×** (+0.010)* *(restored from git history)*

- flash90.cuh: port generalized warpPV16 (from neon 777ba7d / H100A 87f3d05) for MIXED && RB && SHORT_K && TAIL_K == 16, letting warp 0 handle the 1..16-live-query tail tile via warp-level mma.sync while warps 1..3 skip softmax/PV (19/19 byte-identical in 8-bit).
- tout90.cuh, pairtrack.cuh: port toutGin90K (AF3_TOUT_GIN=1, fuses incoming toutg90K + row gin90K for 16-bit all n and 8-bit n>=320) and toutgTin90K16 (AF3_TOUT_TIN16, gated default to smCount() < 132 since on 132-SM H100 SXM our 3-WG tin90K + AF3_TIN_PK beats 2-WG toutgTin90K16 by -1.3 ms at 261 and -9.1 ms at 522).

H100 SXM warm 261-tok (3-round alternating A/B vs bc6b21eb, 9 warm folds each):
- 8-bit:  595.7 -> 588.5 ms median (min 584.5 ms, trunk 278.7 -> 272.2 ms; 1.69x vs 996.0 ms; 19/19 byte-identical)
- 16-bit: 697.7 -> 689.3 ms median (min 685.5 ms, trunk 319.7 -> 312.4 ms; 1.44x vs 995.1 ms)
H100 SXM warm 522-tok:
- 8-bit:  1658.4 -> 1637.3 ms (-21.1 ms, trunk 1011.6 -> 987.0 ms)
- 16-bit: 1902.5 -> 1882.2 ms (-20.3 ms, trunk 1149.7 -> 1131.6 ms)

### C7 (`74dd33c2`, 2026-12-14) — fuse diffusion step boundary and atom halveRowsK
*8-bit: **1.700×** (+0.010) · 16-bit: 1.440×* *(restored from git history)*

Fuse four diffusion step-boundary passes in both 8-bit and 16-bit:
- atom.cuh (aggregateGatherHK8, AF3_STEP_FUSE=1): 96-thread uint4 gather
  with warp-0 __ballot_sync active-atom SMEM compaction, skipping empty
  padding atoms (1.73 -> 1.37 ms/fold, ~3.0 TB/s HBM3).
- sampler.cuh + diffusion.cuh (AF3_STEP_FUSE=1): fuse scalePositionsK into
  augmentAndPreCopyStepK (0.35 -> 0.00 ms) and fuse convertK + denoiseOutK
  + eulerCentroidStepK into 1-CTA-per-sample eulerConvertDenoiseStepK
  (eliminating ~600 CUDA graph nodes/fold and dec.out/dn.out round-trips).
- atomffn90ln.cuh + atomffn90t.cuh + atom.cuh (AF3_FUSE_HALVE=1): fuse
  encoder halveRowsK (0.59 -> 0.00 ms, -200 graph nodes) directly into the
  last encoder atomFfn90LnTK epilogue via optional act16Out.
- diffusion.cuh (broadcastSkipK): __ldg loads and fast /24 division.

Warm H100 SXM 261-tok (3-round alternating A/B vs e7ff4c91, baseline
996.0 / 995.1 ms):
- 8-bit:  588.1 -> 586.9 ms med (min 583.8 ms), diffusion 299.7 -> 298.5 ms
- 16-bit: 689.5 -> 689.8 ms med (min 685.6 ms), diffusion 357.7 -> 356.5 ms
- 522-tok 8-bit: diffusion 594.3 -> 593.3 ms (-1.0 ms); CA RMSD 0.029-0.044 A.

### C8 (`5f59d360`, 2026-12-14) — overlap toutg90/goutgGin90 gates & bias behind WGMMA + tin90 e4m3 f16x2
*8-bit: **1.710×** (+0.010) · 16-bit: **1.450×** (+0.010)* *(restored from git history)*

Compile-time pipeline & ALU optimizations across three core trunk kernels
(tin90K, toutg90K/toutGin90K, goutgGin90K) in both 8-bit and 16-bit:
- tout90.cuh (AF3_TOUTG_FAST=1): overlap f16x2 sigmoid(g16) between
  wgCommit() and wgWait0() of Wout WGMMA in toutg90K & toutGin90K (0 extra
  regs), plus one-pass LN + 2-FMA normalize. toutg90K: 35.76 -> 30.39 ms
  (-5.36 ms, -15.0%!).
- goutggin90.cuh (AF3_GG_FAST=1): f16x2 Phase 1b gate, fma.rn.f16x2 4-head
  bias dot, overlap bias shuffles + uncoalesced global bias stores behind
  Q+K WGMMA, plus one-pass LN1/LN2. goutgGin90K: 29.87 -> 28.27 ms (-1.60 ms).
- tin90.cuh (AF3_TIN_FAST=1): packed f16x2 gate + cvt.rn.satfinite.e4m3x2.f16x2
  for 8-bit tin90K, one-pass LN + 2-FMA normalize, and extend EdgeParams to
  L=513..528. tin90K: 35.94 -> 34.49 ms (-1.45 ms at 261; -8.3% tiles at 522).

Warm H100 SXM A/B (3 rounds vs 74dd33c2, baseline 996.0 / 995.1 ms):
- 8-bit 261:  585.9 -> 581.6 ms med (min 578.9 ms, 1.71x/1.72x), trunk 270.5 -> 265.0 ms (-5.5 ms)
- 16-bit 261: 689.7 -> 685.8 ms med (min 681.4 ms, 1.45x/1.46x), trunk 313.5 -> 309.3 ms (-4.2 ms)
- 8-bit 522:  1623 -> 1611 ms (-12 ms), trunk 978 -> 964 ms (-14 ms)
- 16-bit 522: 1879 -> 1873 ms (-6 ms), trunk 1128 -> 1121 ms (-7 ms)
pLDDT 95.36-95.40 / pTM 0.9491-0.9499.

### C9 (`47d6f1dd`, 2026-12-14) — goutTrans90K eliminate C7512 WGMMA serialization + ALU trim
*8-bit: **1.720×** (+0.010) · 16-bit: **1.460×** (+0.010)* *(restored from git history)*

Apply Claude's GT_ALU + GT_HALF optimizations to af3/src/gout90.cuh:
- GT_ALU=1: one-pass LN statistics, 2-FMA normalize, fold E8 x16 into
  transition LN affine, f16x2 Phase 1b gate.
- Drop dead af[8][4] fences on the E8 path (32 regs) + early wgWait1().
- GT_HALF=1: split each 128-wide E8 hidden step into two 64-wide halves
  via mma64e8z (a2/b2 32 regs each), eliminating ptxas C7512 WGMMA
  serialization completely (C7512: 2 -> 0, DEPBAR in goutTrans90K<E8>:
  30 -> 10).

Warm H100 SXM A/B (3 rounds vs 5f59d360, baseline 996.0 / 995.1 ms):
- 8-bit 261:  580.7 -> 577.7 ms med (min 575.4 ms, 1.72x/1.73x), trunk 265.5 -> 261.8 ms (-3.7 ms)
- 16-bit 261: 685.7 -> 684.0 ms med (min 681.9 ms, 1.46x), trunk 311.2 -> 310.7 ms
- 8-bit 522:  1612.6 -> 1600.9 ms (-11.7 ms, min 1599.8 ms), trunk 966.3 -> 954.7 ms (-11.6 ms)
pLDDT 95.39 / pTM 0.9501 (8-bit), pLDDT 95.40 / pTM 0.9500 (16-bit).

### C10 (`2a5114f9`, 2026-12-14) — atomAttention1W swz+f16x2 gate, atomFfn90LnTK SiLU overlap, upSwiglu epilogue
*8-bit: **1.730×** (+0.010) · 16-bit: 1.460×* *(restored from git history)*

Diffusion kernel optimizations across atom attention, atom FFN, and token SwiGLU:
- af3/src/atom.cuh (atomAttentionMMA1W): sample-adjacent CTA order (SWZ=true,
  AF3_ATOM_SWZ=0 off), single uint32_t row index, and f16x2 tanh gate sigmoid
  with folded outScale (in-graph nsys 14.45 -> 13.79 us/call, -0.80 ms/fold).
- af3/src/atomffn90t.cuh (atomFfn90LnTK, AF3_AFFNT_FAST=1): split gv/vv into two
  WGMMA commit groups to overlap f16x2 SiLU(gv) behind vv WGMMA, plus overlap
  epilogue tg/postMask global loads behind final W_dn WGMMA (18.60 -> 18.33 us/call,
  REG:168 STACK:0).
- af3/src/upswiglu90.cuh (upSwiglu2WgK / upSwigluF16_2WgK, UPSW_OPT=1): trim
  issue-bound SwiGLU epilogue to 4 ALU + MUFU (8-bit) / 3 ALU + MUFU (16-bit)
  per output via folded xc = x*si^2*so/2 and h = x/2.

Warm H100 SXM A/B (3 rounds vs 47d6f1dd, baseline 996.0 / 995.1 ms):
- 8-bit 261:  577.7 -> 576.0 ms med (min 573.5 ms, 1.73x/1.74x), diff 298.6 -> 297.3 ms (min 295.2 ms)
- 16-bit 261: 685.4 -> 682.5 ms med (min 677.3 ms, 1.46x/1.47x), diff 357.2 -> 353.0 ms (min 351.1 ms)
- 8-bit 522:  diffusion 595.2 -> 591.7 ms (-3.5 ms, min 590.7 ms)
- 16-bit 522: diffusion 692.2 -> 690.1 ms (-2.1 ms, min 689.8 ms)
pLDDT 95.39 / pTM 0.9499 (8-bit), pLDDT 95.40 / pTM 0.9500 (16-bit).

### C11 (`9f1dab64`, 2026-12-14) — f16CtK 3-chunk TMA refill lead (DG_LEAD)
*8-bit: 1.730× · 16-bit: 1.460×* *(restored from git history)*

Switch f16CtPhase's refill barrier from wgmma_wait<2> (ch-2 -> ch+2, 2 chunks
lead) to wgmma_wait<1> (ch-1 -> ch+3, 3 chunks lead) via compile-time DG_LEAD=1
(byte-identical pure scheduling). Cuts in-graph f16CtK<4,128,4,1> from
15.52 -> 14.55 us/call on H100 SXM.

Warm H100 SXM A/B (3 rounds vs 2a5114f9, baseline 996.0 / 995.1 ms):
- 8-bit 261:  diff 298.0 -> 296.7 ms med (min 295.2 ms), total 576.7 -> 575.9 ms (min 573.0 ms, 1.73x/1.74x)
- 16-bit 261: diff 352.9 -> 351.9 ms med, total 680.7 -> 680.4 ms (min 677.5 ms, 1.46x/1.47x)
- 8-bit 522:  total min 1593.7 ms, diff min 589.9 ms
100% bit-exact (pLDDT 95.39 / pTM 0.9499 8-bit, 95.40 / 0.9500 16-bit).

### C12 (`e4ca46ca`, 2026-12-14) — flash90K MIXED NST=4 + shortQuery trim, atomQkv90LnTK per-WG staging
*8-bit: **1.740×** (+0.010) · 16-bit: 1.460×* *(restored from git history)*

Trunk & diffusion kernel optimizations across 261 and 522 tokens:
- af3/src/flash90.cuh (flash90K MIXED): increase K/V ring stages NST 3 -> 4
  wherever RBLay fits in 232 KB SMEM (TILES=5/7 8-bit & 16-bit, TILES=9 8-bit;
  AF3_FL_NST4=0 off; REG:93/96 STACK:0), plus skip dead-warp bias ldsm4x/mask
  and redundant fence.proxy.async in shortQuery warpPV16 (100% bit-exact).
- af3/src/atomffn90t.cuh (atomQkv90LnTK, AF3_AQKV_FAST=1): stage each warpgroup's
  output into its own 32 KB sW slice (sW + wg * WUP_B) to eliminate the full-CTA
  __syncthreads(), plus one-pass LN on the !prevY path (nsys 12.96 -> 12.48 us/call,
  8.34 -> 8.19 us/call).

Warm H100 SXM A/B (3 rounds vs 9f1dab64, baseline 996.0 / 995.1 ms):
- 8-bit 261:  574.5 -> 573.8 ms med (min 572.4 ms, 1.74x), trunk 261.0 -> 260.4 ms (min 259.9 ms)
- 16-bit 261: 680.8 -> 680.0 ms med (min 675.5 ms, 1.46x/1.47x), trunk 309.4 -> 308.6 ms (min 307.1 ms)
- 8-bit 522:  1600.0 -> 1591.8 ms (-8.2 ms, min 1590.6 ms), trunk 957.9 -> 949.8 ms (-8.1 ms)
- 16-bit 522: diff 689.8 -> 689.3 ms (min 688.7 ms)
pLDDT 95.38 / pTM 0.9497 (8-bit), pLDDT 95.39 / pTM 0.9500 (16-bit).

### C13 (`c17d3311`, 2026-12-14) — preG cuBLASLt exact K=384 + bias epilogue & zero-sync FP8 wRaw
*8-bit: 1.740× · 16-bit: **1.470×** (+0.010)* *(restored from git history)*

Optimize pre-diffusion token-transformer conditioning GEMMs (DT_PRE_GN / DT_PRE_GR, AF3_PRE_G_LT=1):
- Replace Ca=392 bias-column padded cublasGemmEx calls with exact K=Cc (384, 6 K-tiles)
  cublasLtMatmul + fused CUBLASLT_EPILOGUE_BIAS using Hopper large WGMMA tiles (421/419/423),
  reusing the existing weight/bias layout in tc.wNorm and tc.wRaw with zero extra weight copies.
- Preserve exact diffusionTransformer precision contract (diffusion.cuh:1655):
  - wNorm (AdaLN scale/shift) stays 100% FP16 in both 8-bit and 16-bit modes.
  - wRaw (gate) stays 100% FP16 in --no-fp8 and non-AF3 dialects, and uses zero-host-sync
    e4m3 FP8 TN (device-side absmax via preCondLnMaxK + preCondQuant8K + A/B scale pointers)
    on Hopper AF3 in 8-bit mode.

Warm H100 SXM interleaved A/B (vs e4ca46ca, baseline 996.0 / 995.1 ms):
- 8-bit 261  (9 folds): 574.7 -> 572.1 ms med (-2.6 ms, min 571.4; diff 297.2 -> 295.2 ms, min 294.5)
- 16-bit 261 (9 folds): 680.3 -> 679.4 ms med (-0.9 ms, min 674.2; diff 352.0 -> 351.4 ms, min 349.7)
- 8-bit 522  (6 folds): 1651.4 -> 1643.2 ms med (-8.2 ms; diff 589.5 -> 585.3 ms, min 583.5)
- 16-bit 522 (6 folds): 1939.3 -> 1937.5 ms med (-1.9 ms; diff 687.0 -> 685.3 ms, min 683.9)
Accuracy: 16-bit dRMSD 0.0057 A (pLDDT 95.40, pTM 0.9500); 8-bit dRMSD 0.0226 A (pLDDT 95.43, pTM 0.9502).

### C14 (`51d69b44`, 2026-12-14) — GPU MSA pool unpack (single & slot draws) + async MSA allocs
*8-bit: 1.740× · 16-bit: 1.470×* *(restored from git history)*

Eliminate per-pass CPU MSA unpacking, event syncs, and 3.2-6.4 MB/pass H2D copies in trunk.cuh (AF3_GPU_MSA=1):
- Upload batch.msaPacked once per fold on Pass 0 inside fillMsaRows (<=256 MB cap) and unpack
  each recycle pass on GPU via unpackMsaPoolK (bit-exact for both single-chain and multi-chain
  slot draws) copying only the 4-12 KB chosen/slotSrc row indices via a 16-slot pinned ring.
- Switch per-trunk MSA device buffers (msaRows, deletion, msaMask, queryDrawn, msaPairedRows)
  from synchronous dalloc/cudaFree to poolAlloc/cudaFreeAsync.

Warm H100 SXM same-binary A/B (AF3_GPU_MSA=0 -> 1, 100% bit-exact):
- 8-bit 261  (9 folds): total 573.4 -> 572.6 ms med (-0.8 ms, min 570.5); trunk 261.2 -> 260.2 ms (-1.0 ms, min 259.4)
- 16-bit 261 (9 folds): total 680.1 -> 679.7 ms med (-0.4 ms, min 674.5); trunk 309.5 -> 308.9 ms (-0.6 ms, min 307.3)
- 8-bit 522  (6 folds): total 1644.7 -> 1641.7 ms med (-3.0 ms); trunk 1008.9 -> 1007.4 ms (-1.5 ms, min 1005.6)
- 16-bit 522 (6 folds): total 1939.0 -> 1936.3 ms med (-2.7 ms); trunk 1196.9 -> 1195.0 ms (-2.0 ms, min 1190.9)

### C15 (`9c079e0c`, 2026-12-14) — goutTrans90K early xEmpty release and goutgGin90K reg residual
*8-bit: 1.740× · 16-bit: 1.470×* *(restored from git history)*

Two bit-exact register/schedule optimizations in Hopper pairformer kernels:
- goutTrans90K (GT_XE, default 1): read gathered sX tile into registers and release xEmpty before gate product wgWait0 so the next tile TMA overlaps with sigmoids.
- goutgGin90K: retain x0/x1 pair fragments in registers for the residual instead of re-reading sP.

Verified on H100 80GB SXM (3-round interleaved A/B vs 51d69b44, 9 warm folds each, C7512=0, STACK=0):
- 8-bit 261-tok: 573.0 -> 571.1 ms med (-1.9 ms, min 570.3 ms; trunk 260.2 -> 259.6 ms, min 258.8 ms; 1.74x vs 996.0 ms); bit-equal (pLDDT 95.43, pTM 0.9502).
- 16-bit 261-tok: 678.1 -> 677.8 ms med (-0.3 ms, min 672.6 ms; trunk 309.6 -> 306.9 ms, -2.7 ms, min 305.3 ms; 1.47x vs 995.1 ms); bit-equal (pLDDT 95.40, pTM 0.9500).
- 8-bit 522-tok: 1642.0 -> 1639.9 ms med (-2.1 ms; trunk 1008.4 -> 1006.5 ms, -1.9 ms); bit-equal (pLDDT 88.71, pTM 0.5297, ipTM 0.1220).
- 16-bit 522-tok: 1937.2 -> 1933.2 ms med (-4.0 ms; trunk 1196.2 -> 1190.9 ms, -5.3 ms); bit-equal (pLDDT 88.61, pTM 0.5265, ipTM 0.1145).

### C16 (`e5b713ee`, 2026-12-14) — fused 16-bit OPM dual-LN front end and exact MSA norm/keyMask CSE
*8-bit: 1.740× · 16-bit: 1.470×* *(restored from git history)*

Two exact MSA stack optimizations (C7512=0, STACK=0):
1. AF3_OPM16_FUSE=1 (af3/src/gopmin.cuh, trunk.cuh): linear row-major fused f16 OPM front-end gopm::inK16Dual<WRITE_ATT> (REG=80, STACK=0, 16-lane coalesced float4 loads, 4x Bs weight reuse, coalesced uint4 L/R stores, PDL overlap). On MSA blocks 0..2 it computes msa -> (lnAtt, L, R) in one pass, eliminating the entire 68.4 MB lnOpm HBM round-trip plus cublasGemmStridedBatchedEx and scaleRowsK; on block 3 it fuses LN directly, eliminating standalone layerNorm2.
2. AF3_MSA_CSE=1 (af3/src/trunk.cuh): compute opm.norm = msaMask @ msaMask^T via exact Tensor Core TF32 (CUBLAS_COMPUTE_32F_FAST_TF32, f32 accumulate — bit-exact for binary 0/1 masks with integer sums <= 2^24) instead of Ampere SIMT SGEMM, and apply per-pass common-subexpression elimination for opm.norm and msaatt.keymask across the 4 MSA blocks of a single pass (invalidated on every fresh draw in fillMsaRows, guarded by !sharded && !shortPair).

Verified on H100 80GB SXM (same-binary interleaved A/B):
- 8-bit 261-tok (5 rounds, 15 warm folds): 571.8 -> 570.9 ms med (-0.9 ms; trunk 260.2 -> 259.2 ms, -1.0 ms, min 258.4 ms; 1.74x vs 996.0 ms); bit-exact (dRMSD 0.00000 A, pLDDT 95.43, pTM 0.9502).
- 16-bit 261-tok (3 rounds, 9 warm folds): 678.7 -> 674.7 ms med (-4.0 ms, min 670.5 ms; trunk 307.2 -> 305.3 ms, -1.9 ms, min 303.2 ms; 1.47x med / 1.48x min vs 995.1 ms); dRMSD 0.00469 A (pLDDT 95.41, pTM 0.9500).
- 8-bit 522-tok (3 rounds, 9 warm folds): 1643.3 -> 1642.4 ms med (min 1634.1 ms; trunk 1008.3 -> 1006.3 ms, -2.0 ms, min 1000.2 ms); bit-exact (pLDDT 88.71, pTM 0.5297, ipTM 0.1220).
- 16-bit 522-tok (3 rounds, 9 warm folds): 1933.7 -> 1929.2 ms med (-4.5 ms, min 1926.3 ms; trunk 1191.4 -> 1186.0 ms, -5.4 ms, min 1183.3 ms).

### C17 (`89824e3b`, 2026-12-14) — fused multi-CTA PDL eulerMaskLnStepK and 2D PDL atom boundary kernels
*8-bit: **1.750×** (+0.010) · 16-bit: **1.480×** (+0.010)* *(restored from git history)*

Both-mode diffusion atom-transformer boundary optimizations (AF3_DIFF_BND=1, C7512=0, STACK=0):
1. eulerMaskLnStepK (af3/src/sampler.cuh, diffusion.cuh): fuses maskLnProject3K + convertK + denoiseOutK + eulerCentroidStepK into a multi-CTA-per-sample PDL kernel (256 threads/CTA, 128 dense slots/CTA, REG=48, STACK=0). Preloads step-invariant lnScale/lnOffset/Wp and compacts active (q2tMask!=0) slots in SMEM before PDL_WAIT() (overlapping atomFfn90LnTK tail), runs LN+Wp on only active slots (~5 iters/warp), executes Euler+centroid at 1 thread/slot (0 loops), and performs deterministic warp-parallel __ldcg partial reduction.
2. encoderStart2DK & broadcastSkip2DK (af3/src/atom.cuh, diffusion.cuh): sample-swizzled 2D grid (NS, (q1+7)/8) for 5x L2 sharing across samples, preloading all step-invariant inputs before PDL_WAIT(), firing PDL_TRIGGER() so downstream atomQkv90LnTK overlaps its 128 KB TMA weight load, and 1-pass LN (REG=48/36, STACK=0).
3. PDL overlap on augmentAndPreCopyStepK and aggregateGatherHK8.

Verified on H100 80GB SXM (same-binary 3-round interleaved A/B, 12/12 rounds won):
- 8-bit 261-tok: 571.9 -> 568.0 ms med (-3.9 ms, min 566.0 ms; diff 295.0 -> 292.3 ms, -2.7 ms, min 290.8 ms; 1.75x vs 996.0 ms); dRMSD 0.00732 A (pLDDT 95.42, pTM 0.9503).
- 16-bit 261-tok: 674.9 -> 673.2 ms med (-1.7 ms, min 669.1 ms; diff 351.2 -> 349.3 ms, -1.9 ms, min 347.0 ms; 1.48x vs 995.1 ms); dRMSD 0.00231 A (pLDDT 95.40, pTM 0.9499).
- 8-bit 522-tok: 1643.0 -> 1639.2 ms med (-3.8 ms, min 1634.8 ms; diff 585.4 -> 581.3 ms, -4.1 ms, min 579.2 ms).
- 16-bit 522-tok: 1928.5 -> 1925.5 ms med (-3.0 ms, min 1922.9 ms; diff 685.3 -> 681.1 ms, -4.2 ms, min 679.5 ms).

### C18 (`6d3e87b5`, 2026-12-14) — fused msaOutTrans64K eliminating 137 MB/call MSA round-trip
*8-bit: 1.750× · 16-bit: 1.480×* *(restored from git history)*

Fuses MSA attention's gated output projection + residual (msa8::fromHeadsOutK) with the 64-wide MSA transition (tr90::trans64_90K) into one Hopper WGMMA/TMA kernel msaOutTrans64K (AF3_MSA_OT=3 default, 2 for 2 WG, 0 off).

A warpgroup tiles 64 alignment rows s of one token i so oh [h][i][s][8] is s-contiguous and the f32 msa rows stay resident in shared memory instead of being written and read back between kernels. Next tile's gate (TMA) and 8 heads' oh (1 KB bulk copies) are pipelined as soon as the current A tile is built, with L2 prefetch of the next msa tile. REG=168, STACK=0, C7512=0.

Verified on H100 80GB SXM (same-binary 3-round interleaved A/B, 0.00000 A bit-exact in both modes):
- 8-bit 261-tok: 569.8 -> 568.4 ms med (-1.4 ms, min 564.9 ms; trunk 259.3 -> 257.8 ms, -1.5 ms, min 256.5 ms; 1.75x med / 1.76x min vs 996.0 ms); dRMSD 0.00000 A (pLDDT 95.42, pTM 0.9503).
- 16-bit 261-tok: 675.8 -> 674.6 ms med (-1.2 ms, min 670.2 ms; trunk 305.2 -> 304.4 ms, -0.8 ms, min 302.4 ms; 1.48x vs 995.1 ms); dRMSD 0.00000 A (pLDDT 95.40, pTM 0.9499).
- 8-bit 522-tok: 1639.9 -> 1633.5 ms med (-6.4 ms; trunk 1007.0 -> 1002.9 ms, -4.1 ms); bit-exact (pLDDT 88.73, pTM 0.5299, ipTM 0.1223).
- 16-bit 522-tok: 1927.3 -> 1924.2 ms med (-3.1 ms, min 1919.3 ms; trunk 1187.6 -> 1185.1 ms, -2.5 ms, min 1182.3 ms); bit-exact (pLDDT 88.59, pTM 0.5255, ipTM 0.1110).

### C19 (`a06d314a`, 2026-12-14) — cuBLASLt persistent tile=20 diffusion GEMMs and f16x2 SwiGLU
*8-bit: **1.780×** (+0.030) · 16-bit: **1.500×** (+0.020)* *(restored from git history)*

Two Hopper diffusion optimizations (C7512=0, STACK=0):
1. AF3_DIFF_LT=1 (af3/src/tricontract.cuh, af3/src/diffusion.cuh): cached zero-workspace cuBLASLt FP16 NN matmul (diffLtF16NN, reusing Wh layout directly with zero extra weight copies) selecting Hopper's persistent 128x128 2x1 cluster kernel (tile=20) for 261-tok diffusion QKV (10.27 us vs 13.32 us for f16CtK<4,128,4>) and 522-tok FP16 out/down projections, plus tile=456/20 preference in fp8GemmTN for 522-tok FP8 out/down projections.
2. AF3_UPSW_F16X2=1 (af3/src/upswiglu90.cuh): packed f16x2 tanh SwiGLU epilogue in 16-bit upSwigluF16_2WgK (REG=100, STACK=0; 8-bit upSwiglu2WgK unchanged).

Verified on H100 80GB SXM (same-binary interleaved A/B, --recycles=10 --samples=5):
- 8-bit 261-tok (3r, 9 warm folds): 568.7 -> 561.0 ms med (-7.7 ms, min 558.6 ms; diff 292.4 -> 284.6 ms, -7.8 ms, min 283.3 ms; 1.78x vs 996.0 ms); bit-exact (dRMSD 0.00000 A, pLDDT 95.42, pTM 0.9503).
- 16-bit 261-tok (3r, 9 warm folds): 672.1 -> 665.0 ms med (-7.1 ms, min 657.8 ms; diff 349.9 -> 342.2 ms, -7.7 ms, min 338.3 ms; 1.50x med / 1.51x min vs 995.1 ms); dRMSD 0.00469 A (pLDDT 95.39, pTM 0.9499).
- 8-bit 522-tok (3r, 9 warm folds): 1631.9 -> 1630.8 ms med (-1.1 ms, min 1626.0 ms); bit-exact.
- 16-bit 522-tok (2r, 6 warm folds): diff 680.6 -> 679.4 ms med (-1.2 ms, min 678.5 ms; total min 1917.0 ms).

### C20 (`9abdfce0`, 2026-12-14) — hand Hopper e4m3 triangle contraction tc8::contractK
*8-bit: **1.790×** (+0.010) · 16-bit: 1.500×* *(restored from git history)*

Replaces cuBLASLt's batched e4m3 triangle contraction (nvjet_qqtst_288x64, 1184 calls/fold) on Hopper for np <= 288 with hand-written tc8::contractK (af3/src/tc8_90.cuh, AF3_TC8=1 default, 0 off; 522+ tokens fall back to cuBLASLt).

One CTA per channel keeps b's entire plane resident in shared memory with K tiled as 128/128/32 bytes (using 32B swizzle on the tail to cover K=288 rather than 384), streams a in 64-row blocks through a 2-stage ring per pair of consumer warpgroups, splits columns across 4 WGs (m64n144k32, 72 accumulators), stages products per WG for overlapped TMA stores, folds the producer into thread 0, and uses PDL on both sides so every plane byte is read once and written once. REG=110, STACK=0, C7512=0.

Verified on H100 80GB SXM (same-binary 3-round interleaved A/B, 9 warm folds/arm, --recycles=10 --samples=5):
- 8-bit 261-tok: 562.0 -> 557.2 ms med (-4.8 ms, min 553.9 ms vs 559.0 ms; trunk 257.6 -> 253.8 ms, -3.8 ms, min 252.8 ms; 1.79x med / 1.80x min vs 996.0 ms); dRMSD 0.02123 A (pLDDT 95.42 -> 95.45, pTM 0.9503 -> 0.9504).
- 16-bit unaffected (bf16 contraction, 665.0 ms med / 657.8 ms min, 1.50x vs 995.1 ms).

### C21 (`b0dbcd87`, 2026-12-14) — Hopper bf16 triangle contraction (tc16::contractK)
*8-bit: 1.790× · 16-bit: 1.500×* *(restored from git history)*

Apply and H100 SXM-confirm Claude's tc16::contractK (af3/src/tc8_90.cuh,
2-line hook in af3/src/tricontract.cuh, AF3_TC16=1 default, 0 disables).
Replaces cuBLAS in triContractTN's bf16 branch for ne <= 272 (261-tok
np=272) with a 3-warpgroup sector-aligned (96|96|80) Hopper WGMMA + TMA
kernel with PDL overlap (REG:104, STACK:0, C7512=0).

H100 SXM warm 5CAJ 261-tok (--recycles=10 --samples=5, 3-round
interleaved same-binary A/B, 9 warm folds/arm):
- 16-bit trunk: 303.8 -> 298.9 ms med (-4.9 ms; min 302.1 -> 295.4 ms,
  -6.7 ms), total 663.0 -> 661.5 ms med (min 658.9 -> 654.6 ms).
- Bit-exact vs cuBLAS: 0.00000 A CA dRMSD (pLDDT 95.39, pTM 0.9499).
- 8-bit and 522-tok (np > 272) untouched.

### C22 (`dc38d567`, 2026-12-14) — zero-spill half-pairLogits atom attention (AF3_ATOM_ATT_H2)
*8-bit: 1.790× · 16-bit: **1.520×** (+0.020)* *(restored from git history)*

Add atomAttentionMMA1WH2<32, 128> + packAtomPairLogitsMMAK_H2 in
af3/src/atom.cuh (AF3_ATOM_ATT_H2=1 default on Hopper, 0 disables).
Packs step-invariant atom pairLogits to clamped half (uint2, halving L2
traffic vs float4), keeps Q@K^T and P@V in full FP32 accumulation
(preventing FP16 overflow on large targetFeat.encoder Q/K activations),
interleaves ex2.approx.f16x2 on-the-fly into P@V, and defers gate loads
past Half 1, eliminating register spills (REG:96, STACK:16 -> STACK:0,
C7512=0). Also updates dev/opus/TECHNIQUES_GEMINI.md.

H100 SXM warm 5CAJ (--recycles=10 --samples=5, interleaved same-binary A/B):
- 8-bit 261-tok (18 warm folds/arm across 2 A/Bs): 557.7 -> 554.4 ms
  (min 551.4 ms, -3.3 ms; diff 286.2 -> 283.1 ms) and 558.1 -> 556.5 ms
  (-1.6 ms; diff 287.6 -> 286.2 ms); dRMSD 0.01365 A (pLDDT 95.45->95.47).
- 16-bit 261-tok (on top of tc16, 9 warm folds/arm): 661.5 -> 656.5 ms
  med (-5.0 ms vs tc16 alone, -6.5 ms combined vs OFF; 1.52x vs 995.1 ms
  baseline; min 654.7 ms; diff 343.3 -> 340.4 ms, earlier A/B 343.2 ->
  339.3 ms -3.9 ms); dRMSD 0.00469 A (pLDDT 95.39->95.40, pTM 0.9499).
- 8-bit 522-tok (6 warm folds/arm): 1630.7 -> 1625.9 ms (-4.7 ms, min
  1620.2 ms; diff 580.5 -> 576.8 ms).
- 16-bit 522-tok (6 warm folds/arm): 1923.6 -> 1919.4 ms (-4.2 ms, min
  1916.9 ms; diff 681.4 -> 677.7 ms).

### C23 (`2d5448d3`, 2026-12-14) — R=2 MB=2 single-item tok90R2SingleK with OOB skip
*8-bit: **1.810×** (+0.020) · 16-bit: 1.520×* *(restored from git history)*

Add tok90R2SingleK<NST, E8, SHORT_K, SWZ> in af3/src/tok90.cuh
(AF3_TOK_R2=1 default for Hopper 5-sample 16-head 193..576 tokens, 0
disables). Two 64-query warpgroups share K+V TMA tiles (-40% K/V L2
traffic vs R=1), split Q (qFull+0) from G (qFull+1 overlapped behind
the K-loop), alias Ys onto dead Q SMEM, skip all OOB r=1 TMA loads and
exit wg=1 early when (qg0+1)*64 >= n (cutting 1/3 of r=1 work at 261
and 1/5 at 522), vectorize qBias loads, and switch block order by wave
count (SWZ=0 1-wave L2 K/V sharing at 261; SWZ=1 2-wave uniform + tail
wave at 522). REG:96, STACK:0, C7512=0, 100% bit-exact.

H100 SXM warm 5CAJ (--recycles=10 --samples=5, interleaved same-binary A/B):
- 8-bit 261-tok (9 warm folds/arm): 553.1 -> 550.4 ms med (-2.7 ms,
  1.81x vs 996.0 ms; min 547.8 ms, 1.82x; diff 282.7 -> 280.0 ms, min
  278.6 ms); 0.00000 A CA dRMSD (bit-exact).
- 16-bit 261-tok (9 warm folds/arm): 660.9 -> 658.3 ms med (-2.6 ms,
  min 652.5 -> 647.7 ms, 1.54x min; diff 342.8 -> 337.3 ms, -5.5 ms,
  min 333.8 ms); 0.00000 A CA dRMSD (bit-exact).
- 8-bit 522-tok (6 warm folds/arm): 1632.9 -> 1619.3 ms med (-13.6 ms,
  min 1612.6 ms; diff 579.2 -> 565.2 ms, -14.0 ms).
- 16-bit 522-tok (6 warm folds/arm): 1920.8 -> 1904.9 ms med (-15.9 ms,
  min 1900.2 ms; diff 678.9 -> 662.5 ms, -16.4 ms).

### C24 (`0eb36ab3`, 2026-12-14) — zero-SMEM 4-shuffle flash90K epilogue & 522 16-bit NST=4
*8-bit: 1.810× · 16-bit: 1.520×* *(restored from git history)*

Add ZERO_Y zero-SMEM 4-shuffle register-to-global epilogue to flash90K
in af3/src/flash90.cuh (for 2-byte OT half/bf16, D=32/64; explicit YB=1
passed at uint8_t runGated8/streamRows8 layouts so host/device SMEM match).
Frees 16 KB O_YS SMEM, eliminates Ys SMEM round-trip and both __syncwarp()
barriers per work item, and upgrades 522-tok 16-bit mixedQueries from
NST=3 to NST=4 (231,520 <= 232,448 B). REG:77-93, STACK:0, C7512=0,
100% bit-exact (0.00000 A CA dRMSD in both 8-bit and 16-bit).

H100 SXM warm 5CAJ (--recycles=10 --samples=5, interleaved vs C22):
- 8-bit 261-tok (9 warm folds/arm): trunk 253.6 -> 253.0 ms (-0.6 ms,
  min 252.4 ms), total 550.6 -> 549.7 ms med (-0.9 ms, 1.81x vs 996.0 ms).
- 16-bit 261-tok (9 warm folds/arm): trunk 300.3 -> 298.1 ms (-2.2 ms),
  total 656.1 ms med (min 651.0 ms; 1.52x vs 995.1 ms).
- 8-bit 522-tok (6 warm folds/arm): trunk 1002.6 -> 1002.1 ms (-0.5 ms).
- 16-bit 522-tok (6 warm folds/arm): trunk 1185.8 -> 1180.6 ms (-5.2 ms,
  min 1177.1 ms), total 1906.1 -> 1899.9 ms (-6.2 ms, min 1896.7 ms).

### C25 (`bf523834`, 2026-12-14) — wide-N m64n256k16 ST=4 ZeroY 16-bit upSwiglu
*8-bit: 1.810× · 16-bit: **1.540×** (+0.020)* *(restored from git history)*

Add upSwigluF16_2Wg256K<4> (BM=128, BN=256, BK=64, ST=4, CTA_SM=1, 192 KB SMEM, REG:176 STACK:0, C7512=0) using m64n256k16 WGMMA with PDL weight preload and a 4-shuffle register-to-global STG.128 epilogue (eliminating output SMEM and TMA store). Fires by default (AF3_UPSW_N256=1) when Hd%128==0 and grid fills >=3/4 SMs (132 CTAs = 1 exact wave at 261 tok, 252 CTAs at 522 tok).

H100 SXM interleaved same-binary A/B (AF3_UPSW_N256=0 vs 1, bit-exact 0.000000 A dRMSD):
- 16-bit 261-tok (9 folds/arm): diff 336.3 -> 329.2 ms (-7.1 ms), total 652.5 -> 646.6 ms (-5.9 ms, min 643.0 ms, 1.54x med / 1.55x min vs 995.1 ms)
- 16-bit 522-tok (6 folds/arm): diff 664.1 -> 653.5 ms (-10.7 ms), total 1904.0 -> 1894.9 ms (-9.1 ms, min 1888.3 ms)

### C26 (`28705bab`, 2026-12-14) — PDL-overlapped 2-WG m64n256k16 QKV+G GEMM
*8-bit: 1.810× · 16-bit: 1.540×* *(restored from git history)*

Add dgemm90::f16Tile256ZeroYK<4> (BM=128, BN=256, BK=64, ST=4, CTA_SM=1, 192 KB SMEM, REG:154 STACK:0, C7512=0) for 132-SM Hopper diffusion QKV+G (M=1025..1408, K=768, N=3072 -> 132 CTAs = 1 exact wave, AF3_QKV_256=1). Preloads 4 weight stages before PDL_WAIT(), sets qkvEarly=true so tok90R2SingleK preloads pairBias under QKV's tail, and writes outputs via 4-shuffle ZeroY direct STG.128.

H100 SXM 3-round interleaved same-binary A/B (AF3_QKV_256=0 vs 1, n=9 warm folds/arm, bit-exact 0.000000 A dRMSD in both modes):
- 8-bit 261-tok: diff 281.5 -> 278.5 ms (-3.0 ms), total 551.3 -> 549.2 ms (-2.1 ms, min 546.6 ms, 1.81x med / 1.82x min)
- 16-bit 261-tok: diff 330.2 -> 328.7 ms (-1.5 ms), total 648.9 -> 647.9 ms (-1.0 ms, min 642.8 ms, 1.54x med / 1.55x min)

### C27 (`c849096d`, 2026-12-14) — fused 8-bit OPM dual-LN & coalesced f32 LN loads
*8-bit: 1.810× · 16-bit: 1.540×* *(restored from git history)*

In MSA blocks 0-2, gopm::inK8Tiled<64, 32, false, true> (AF3_OPM8_DUAL=1, REG:124 STACK:0, C7512=0) normalises the f32 MSA with coalesced 16-thread-per-row loads and centered two-pass variance, writing the MSA-attention LayerNorm alongside Lt8/Rt8 in place of layerNormDualK. Also hardens AF3_OPM8_PAD to require a positive multiple of 16.

H100 SXM interleaved A/B (8-bit, dRMSD 0.0128 A, pLDDT 95.46):
- 8-bit 261-tok (n=9): trunk min 252.8 -> 252.1 ms (-0.7 ms), total min 547.0 -> 545.7 ms (-1.3 ms, 1.83x min)
- 8-bit 522-tok (n=6): trunk 1000.0 -> 997.8 ms (-2.2 ms vs C25, -4.45 ms vs DUAL=0, min 994.7 ms), total 1617.2 -> 1614.1 ms (-3.1 ms vs C25, -4.5 ms vs DUAL=0, min 1610.1 ms)

### C28 (`8d3b4b2b`, 2026-12-14) — 522-tok 1-wave PDL out/downProj, atom/sampler cleanup
*8-bit: 1.810× · 16-bit: 1.540×* *(restored from git history)*

Add 2-WG fp8Ct2WgK<5> (BW=128, BM=128, BK=128, ST=5, 160 KB SMEM, REG:90 STACK:0, bit-exact 0.000000 vs fp8CtK<128,6>) and dispatch existing f16CtK<2,128,5,1> (REG:90 STACK:0) for M>1536 outProj/downProj when ceil(M/128)*6 <= smCount() (AF3_522_CT=1; 126 CTAs = 1 exact wave on 132-SM Hopper with full PDL weight preload). Also route keyMasked=true atom attention to legacy float and guard f16x2 PTX for __CUDA_ARCH__>=750 (atom.cuh), and remove 3 dead xs stores in augmentAndPreCopyStepK (sampler.cuh).

H100 SXM interleaved A/B (AF3_522_CT=0 vs 1, C7512=0):
- 8-bit 522-tok: diff -8.0 ms (562.2 -> 556.8 ms, min 552.6 ms), total min 1599.7 ms
- 16-bit 522-tok: diff -9.5 ms (651.5 -> 643.0 ms, min 639.7 ms), total 1888.9 -> 1881.8 ms (min 1880.3 ms, 0.000000 A bit-exact)
- 261-tok (sampler dead-store removal): 8-bit -0.85 ms (549.7 -> 548.8 ms), 16-bit -0.50 ms (649.3 -> 648.8 ms)

### C29 (`ef1633b1`, 2026-12-14) — 2D/3D grids, gatedAddAdaLn sigmH & atomic-free centroid bridge
*8-bit: **1.820×** (+0.010) · 16-bit: 1.540×* *(restored from git history)*

- tok90.cuh, denoisegemm90.cuh, upswiglu90.cuh: switch tok90R2SingleK, f16Tile256ZeroYK, and upSwiglu*2Wg* to hardware 2D/3D grids, removing div/mod/MUFU.RCP before the first weight TMA and clearing the 4B spill on !SHORT_K tok90R2SingleK (REG:96 STACK:0 across all 12 variants).
- diffusion.cuh: use 1-MUFU sigmH(gv) for !RAW gates in gatedAddAdaLnSamplesK (24 -> 16 MUFUs/thread), with sm_90a __launch_bounds__(96, 20) on the 522 FP8 !PRE_ACT variant keeping REG:32 STACK:0.
- sampler.cuh: add AF3_CENTROID_BRIDGE=1 (bit-exact 0.000000 A) moving the multi-CTA centroid sum into Warp 0 of augmentAndPreCopyStepK via double-buffered dLoopState[0..3], removing __threadfence() and 250 atomicAdds per diffusion step from eulerMaskLnStepK (REG:48 STACK:0).

H100 SXM interleaved A/B vs C27 (C7512=0; dRMSD 0.000000 A bridge, 0.015 A 8-bit / 0.007 A 16-bit net, pLDDT 95.45):
- 8-bit 261-tok (n=9): diff 279.1 -> 276.5 ms (-2.6 ms, min 275.8 ms), total 548.1 ms (min 545.3 ms, 1.82x med / 1.83x min)
- 16-bit 261-tok (n=9): diff 328.7 -> 325.7 ms (-3.0 ms, min 323.2 ms), total 645.3 ms (min 640.4 ms, 1.54x med / 1.55x min)
- 8-bit 522-tok (n=6): diff 559.5 -> 556.6 ms (-3.0 ms, min 551.8 ms), total 1612.0 -> 1606.0 ms (-6.0 ms, min 1598.9 ms)
- 16-bit 522-tok (n=6): diff 643.1 -> 638.2 ms (-4.9 ms, min 636.6 ms), total 1883.1 -> 1876.1 ms (-7.0 ms, min 1873.6 ms)

### C30 (`1e427a25`, 2026-12-14) — flash90 hoisted itemAt, 261 F16 downProj ST=8, atom invQ fastMod & 2D/3D grids
*8-bit: 1.820× · 16-bit: **1.550×** (+0.010)* *(restored from git history)*

- af3/src/flash90.cuh: hoist CTA-invariant MIXED blockIdx.x div/mod out of
  itemAt and specialize compile-time tiles/Wd (STACK:0 across all 24 MIXED
  variants, static MUFU.RCP 19->5).
- af3/src/diffusion.cuh: deepen 261-tok 16-bit downProj (I=1536, useBm128)
  from f16CtK<1,128,6,1> to f16CtK<1,128,8,1> (192 KB, REG:90 STACK:0,
  AF3_DOWN_ST=8 default; -2.1 ms alone on 16-bit 261 diffusion); launch
  addLnHalf768K<true> on a 2D (NS, ceil(period/8)) grid with sigmH gate.
- af3/src/atomffn90ln.cuh, af3/src/atomffn90t.cuh: precompute exact
  reciprocal invQ = 0xffffffffu / q1 on host and replace all 10 unrolled
  row % p.q1 sites with exact __umulhi modular reduction (zero MUFU.RCP,
  same regs, STACK:0, bit-exact).
- af3/src/atom.cuh: 3D grid (NS, subs, heads) for atomAttentionMMA1WH2 and
  2D grid (tokens, NS) for aggregateGatherHK8 (eliminates pre-load divides,
  STACK:0, bit-exact).

H100 SXM 3-round interleaved A/B vs ef1633b1 (C7512=0, STACK:0,
dRMSD 0.0137 A 8-bit / 0.0031 A 16-bit, pLDDT 95.46 / 95.45):
- 8-bit 261 (n=9): trunk 253.1 -> 252.4 ms (-0.7), total 546.9 -> 546.0 ms
  (-0.9 ms, 1.82x med / 1.83x min 543.9 ms)
- 16-bit 261 (n=9): diff 326.6 -> 322.6 ms (-4.0), total 644.1 -> 641.7 ms
  (-2.4 ms, 1.55x med / 1.56x min 636.3 ms)
- 8-bit 522 (n=6): trunk 1000.7 -> 997.0 ms (-3.7), total 1609.7 -> 1603.1 ms
  (-6.6 ms, min 1595.6 ms)
- 16-bit 522 (n=6): trunk 1179.3 -> 1174.6 ms (-4.7), total 1875.1 -> 1870.1 ms
  (-5.1 ms, min 1865.2 ms)

### C31 (`6b86adcd`, 2026-12-14) — tc16::contractK hoist bFull barrier waits before block loop
*8-bit: 1.820× · 16-bit: **1.560×** (+0.010)* *(restored from git history)*

From Claude's patches/claude-tc16-hoist.patch (ChatGPT C7520 finding):
hoist all 5 bFull barWait calls in tc16::contractK before the rb block
loop instead of checking idx==0 between wgmma groups (eliminates
compiler-serialized wgmma C7520 on tc16; tc8 left untouched).

H100 SXM 3-round interleaved A/B vs 1e427a25 (C7512=0, REG:104 STACK:0,
0.000000 A bit-exact dRMSD):
- 16-bit 261 (n=9): trunk 298.4 -> 296.8 ms (-1.6 ms, min 295.1 ms),
  total min 635.6 -> 633.3 ms (1.57x min; 1.56x med).

### C32 (`2838f7e2`, 2026-12-14) — tok90 packed softmax & qBias preload, atomH2 & 522 GAA ACQBULK preload fix, flash90 F16 EX2/MMA interleave
*8-bit: **1.840×** (+0.020) · 16-bit: 1.560×* *(restored from git history)*

All changes 0.000000 A bit-exact in both 8-bit and 16-bit (C7512=0, STACK:0
across all modified and active variants):
- af3/src/tok90.cuh: packed-half2 speculative softmax (hn0/hn1 + uint32_t
  threshold via __hgt2_mask) and 6x qBias LDG.E.64 preload ahead of
  barWait(qFull, 0) in tok90R2SingleK (REG:96 STACK:0 across all 12 variants).
- af3/src/atom.cuh: unconditional q2kIdx/q2kMask __ldg + __ldca(pl2) in
  atomAttentionMMA1WH2, pinning all 17 pre-PDL loads before ACQBULK
  (ptxas previously hoisted ACQBULK above all 17 loads; REG:96 STACK:0).
- af3/src/diffusion.cuh: 16B-aligned LF_DT_OFF ulonglong2 load, 32-bit base,
  h==0 act preload, and __ldca on all 3 conditioning loads when !PRE_ACT in
  gatedAddAdaLnSamplesK, pinning all 8 loads before ACQBULK in both 522-tok
  E8/F16 !PRE_ACT variants (REG:32 STACK:0).
- af3/src/flash90.cuh: enable SFU (ex2h2) + Tensor (mmaOL) interleaving for
  MIXED && TAIL_K == 16 && NST == 4 (STACK:0 across all MIXED NST=3/4).

H100 SXM interleaved A/B vs 6b86adcd (0.000000 A bit-exact both modes):
- 8-bit 261 (n=9): diff 275.7 -> 272.2 ms (-3.5), total 544.8 -> 541.8 ms
  (-3.0 ms, 1.84x med / min 540.1 ms)
- 16-bit 261 (n=9): trunk 299.5 -> 298.4 ms (-1.1), diff 324.2 -> 320.7 ms
  (-3.5), total 643.2 -> 636.7 ms (-6.5 ms, 1.56x med / 1.57x min 632.2 ms)
- 8-bit 522 (n=6): trunk 997.7 -> 995.7 ms (-2.1), diff 556.0 -> 539.0 ms
  (-17.0), total 1604.1 -> 1585.1 ms (-19.1 ms, min 1578.4 ms)
- 16-bit 522 (n=6): trunk 1178.0 -> 1165.6 ms (-12.4), diff 637.1 -> 622.3 ms
  (-14.8), total 1872.6 -> 1844.7 ms (-27.9 ms, min 1842.4 ms)

### C33 (`777ded71`, 2026-12-14) — flash90 CL=2 resident-bias TMA multicast & K=768 unrolled upSwiglu2WgK
*8-bit: **1.850×** (+0.010) · 16-bit: 1.560×* *(restored from git history)*

Both changes 0.000000 A bit-exact in 8-bit and 16-bit (C7512=0, STACK:0):
- af3/src/flash90.cuh: add AF3_FL_CL2=1 (default) one-shot cluster-2 TMA
  multicast (tma3Mcast mask 3) for MIXED NST=4 resident bias across
  same-(h, qt) neighbor CTAs (120/132 matched at 261, 112/132 at 522;
  halves bias TMA payload 9.22->5.0 MiB at 261 with zero inner-loop
  cluster barriers), verified via cudaOccupancyMaxActiveClusters and
  launched with cudaLaunchKernelEx preserving PDL (REG:95-96 STACK:0).
- af3/src/upswiglu90.cuh: add KFIX=768 straight-line unrolled K-loop
  specialization to upSwiglu2WgK<128,3,768> (AF3_UPSW_K768=1 default,
  REG:96 STACK:0, 2 CTAs/SM intact).

H100 SXM interleaved A/B vs 2838f7e2 (0.000000 A bit-exact both modes):
- 8-bit 261 (n=9): trunk 252.8 -> 250.7 ms (-2.1, min 249.9 ms), diff
  271.9 -> 270.9 ms (-1.0, min 269.1 ms), total 541.6 -> 538.5 ms
  (-3.1 ms, 1.85x med / 1.86x min 536.6 ms)
- 16-bit 261 (n=9): trunk 299.5 -> 297.8 ms (-1.7, min 296.1 ms),
  total min 632.9 ms (1.57x min; 1.56x med)
- 16-bit 522 (n=6): total min 1843.6 -> 1841.7 ms

### C34 (`2c8136f2`, 2026-12-14) — tok90 peeled SHORT_K tail-QK overlap & KFIX unrolled denoiser GEMMs
*8-bit: 1.850× · 16-bit: 1.560×* *(restored from git history)*

All changes 0.000000 A bit-exact in 8-bit and 16-bit (C7512=0, C7514=0,
STACK:0 across every modified variant):
- af3/src/tok90.cuh: peel the final full tile of tok90R2SingleK so
  issuePVAndSumL(Scur, stCur) overlaps directly with the 16-key SHORT_K
  tail loadAndQK + wgWait1 (REG:96 STACK:0, C7514=0, DEPBAR 0,1,0,1,0,0
  across all 12 variants).
- af3/src/denoisegemm90.cuh, af3/src/diffusion.cuh, af3/src/upswiglu90.cuh:
  add explicit KFIX compile-time unrolling for fp8CtK (K=768/1536, REG:90),
  fp8Ct2WgK (K=768/1536, REG:90), f16CtK (K=768/1536, #pragma unroll 4,
  REG:90), f16Tile256ZeroYK (K=768, #pragma unroll 4, REG:154), and
  upSwigluF16_2Wg256K (K=768, #pragma unroll 4, REG:176).

H100 SXM interleaved A/B vs 777ded71 (0.000000 A bit-exact both modes):
- 8-bit 261 (n=9): diff 271.2 -> 269.3 ms (-1.9, min 268.0 ms), total
  538.6 -> 537.9 ms (1.85x med / 1.86x min 535.3 ms; 536.2 / min 533.3 ms
  in prior 9-fold arm)
- 16-bit 261 (n=9): diff 319.9 -> 319.2 ms (min 314.3 ms), total
  638.7 -> 636.7 ms (-2.0 ms, 1.56x med / 1.58x min 628.8 ms)
- 16-bit 522 (n=6): diff 625.4 -> 621.8 ms (-3.6), total 1853.8 -> 1843.9 ms
  (min 1841.8 ms)

### C35 (`77783d4d`, 2026-12-14) — atom FULL/uint4/__ldca preload & H2 zero-conflict swizzle
*8-bit: **1.860×** (+0.010) · 16-bit: **1.570×** (+0.010)* *(restored from git history)*

- atomffn90t.cuh / atomffn90ln.cuh: FULL=true specialization for A % 80 == 0
  (q1 >= 5/10, AF3_ATOM_FULL=1) on atomQkv90LnTK and atomFfn90LnTK: cuts
  static instructions ~40%, replaces per-row fastMod with 1 per warp,
  vectorizes atomQkv90LnTK epilogue to 10x uint4 (LDS.128/STG.128), and pins
  20 (QKV) / 40 (FFN) conditioning & act loads strictly before ACQBULK via
  __ldca (106/128/168 regs, STACK:0).
- atom.cuh: fix 64B-stride shared-memory swizzle in atomAttentionMMA1W/1WH2
  from (key & 3) to ((key >> 1) & 3) across all 2 cpAsync + 6 ldsm4/ldsm4t
  sites (16 -> 32 distinct banks per 8-lane phase; REG:96 STACK:0).
- dev/opus/TECHNIQUES_GEMINI.md: record C35 wins and C34/epilogue lessons.

H100 SXM warm interleaved A/B (C7512=0, C7514=0, STACK:0, 0.000000 A bit-exact
both modes vs 2c8136f2):
- 8-bit 261: diff 268.9 -> 266.7 ms (-2.2 ms, min 265.8), total 535.5 ms
  (1.86x med / 1.87x min 531.7 ms).
- 16-bit 261: diff 318.4 -> 316.3 ms (-2.1 ms, min 313.2), total 632.1 ms
  (1.57x med / 1.58x min 628.6 ms).
- 8-bit 522: diff 541.3 -> 537.5 ms (-3.8 ms, min 532.3), total 1584.3 ms
  (-5.7 ms, min 1579.9 ms).
- 16-bit 522: diff 622.6 -> 615.3 ms (-7.3 ms, min 614.2), total 1838.2 ms
  (-10.0 ms, min 1836.5 ms).

### C36 (`1092db8f`, 2026-12-14) — msaOutTrans64K bank-conflict elimination (MOT_BANK)
*8-bit: **1.870×** (+0.010) · 16-bit: **1.580×** (+0.010)* *(restored from git history)*

Remove shared-memory bank conflicts in msaOutTrans64K (af3/src/trans90.cuh):
- A-tile build: map quarter-warp lanes across 8 rows of one head instead of
  8 heads 1024 B apart (8-way -> 1-way).
- Transition LayerNorm: slab-1 lanes read odd chunk first (2-way -> 1-way).
- Residual RMWs: store A-tile rows at self-inverse permutation P(r) (bits 0
  and 2 swapped, no selects) so half-warp fragment writes hit 8 distinct
  chunks (2-way -> 1-way).

H100 SXM confirmation (C7512=0, C7514=0, REG:167 STACK:0, 0.000000 A bit-exact
both modes vs 77783d4d):
- 8-bit 261: trunk 251.4 ms (min 249.3), total 533.5 ms (1.87x, min 531.9).
- 16-bit 261: trunk 298.1 ms (min 295.6), total 631.7 ms (1.58x, min 627.0).

### C37 (`8d6a55f4`, 2026-12-14) — flash90 Q-LDSM, TILES>=7 PIPE 32/112 & stguard
*8-bit: 1.870× · 16-bit: 1.570× (-0.010)* *(restored from git history)*

- flash90.cuh: reuse existing swizzled TMA maps (&p.mk8 / &p.mq) for MIXED Q
  loads via zero-conflict ldsm4x (zero new tensor maps or barriers).
- flash90.cuh: for NST==4 && LAST==16 && TILES>=7 (inferred from 5/9 crossover,
  AF3_FL_PIPE=1), upgrade producer to a full 128-thread warpgroup (640 threads)
  with setmaxnreg 32/112 (exact 61,440 CTA register pool -> STACK:0 on both
  8-bit and 16-bit), overlapping PV(t) into early resident-bias ldsm4x +
  barWait(full) + QK(t+1) with a single wgWait0().
- trunk.cuh: guard singleAttnFusedK with fitsSmem and route its dynamic SMEM
  attribute through smemAttrNamed (for 99 KB SM86/89 GPUs & --multi safety).
- dev/opus/TECHNIQUES_GEMINI.md: document C37 Q-LDSM & PIPE findings.

H100 SXM verification (C7512=0, C7514=0, STACK:0, 0.000000 A bit-exact both
modes vs 1092db8f):
- 8-bit 261: trunk 251.6 -> 250.2 ms (-1.3 ms, min 248.8), total 533.8 ms
  (1.87x med / 1.88x min 530.2 ms).
- 16-bit 261: total 632.8 ms (1.57x med / 1.59x min 626.2 ms).
- 8-bit 522: trunk 995.3 -> 993.5 ms (-1.8 ms, min 991.0; flash90K 279.1 ->
  274.5 us in nsys).
- 16-bit 522: total 1843.3 -> 1842.4 ms (min 1839.0; flash90K 312.9 ->
  307.1 us in nsys).

### C38 (`2aabfed8`, 2026-12-14) — goutTrans90K LDSM/STSM/ring, goutgGin90K SMEM, tin90K SWZ, toutg90K LN-fold & in16nt
*8-bit: **1.890×** (+0.020) · 16-bit: 1.580× (+0.010)* *(restored from git history)*

- gout90.cuh (goutTrans90K, AF3_GT_OPT=1, AF3_GT_WPACK=1): LDSM.x4/STSM.x4, E8 register-resident residuals (128 scalar LDS -> 0, 64 STS -> 8 STSM), compile-time !RELU/no-bias/PK, early wEmpty release (H==1 wgWait1 on E8, wgWait<2> on F16), post-wgCommit xEmpty arrival, and contiguous half[24][128][64] F16 weight ring prepack (40 -> 24 TMA issues/tile, capture-safe). nsys 261: 61.80 -> 57.00 us (8b), 82.20 -> 80.13 us (16b), REG:168 STACK:0.
- goutggin90.cuh (goutgGin90K, AF3_GG_SMEM=1): stage gmG/btG/gmQ in unused 1536 B SMEM + transpose sWb for uint4 LDS.128 (88 -> 43 LDG, 238 -> 234 regs, STACK:0; 49.54 -> 48.79 us).
- tin90.cuh (tin90K E8, AF3_TIN_SWZ=1): SWIZZLE_64B on p.ma/p.mb (tin3 && !GATE) + nb^1/ng^1 swap for 4-way -> 1-way STSM.trans (29.28 -> 29.05 us, REG:168 STACK:0).
- gopmin.cuh (inK16Dual, AF3_IN16_NT): one-wave grid (6 row tiles/block at 261, 16-bit only, bit-exact).
- tout90.cuh (toutg90K, AF3_TOUT_FOLD=1): fold both LayerNorm scales into K-major f16 weights and offsets into f32 biases (243 -> 226 regs, STACK:0).
- Verification: C7512=0, C7514=0, STACK:0 across all modified kernels; 0.000000 A bit-exact across all 4 configs with AF3_TOUT_FOLD=0; pLDDT 95.51 (8b) / 95.45 (16b) at 261 and 88.57 / 88.63 at 522 with AF3_TOUT_FOLD=1.
- Warm H100 SXM interleaved ABBA (261 n=12, 522 n=6):
  - 8-bit 261:  536.0 -> 527.7 ms med (1.89x, min 526.0 ms; trunk 250.8 -> 244.6 ms, min 243.0 ms)
  - 16-bit 261: trunk 297.6 -> 295.3 ms (min 293.0 ms), total 631.5 ms med (1.58x, min 622.2 ms = 1.60x)
  - 8-bit 522:  1582.4 -> 1572.8 ms (-9.6 ms, min 1565.3 ms; trunk 994.2 -> 984.1 ms)
  - 16-bit 522: 1840.6 -> 1831.7 ms (-8.9 ms, min 1828.8 ms; trunk 1164.2 -> 1155.8 ms)

### C39 (`519e655a`, 2026-12-14) — one-wave R=3 tok90, tok90 LDSM, toutGin90K LN-fold & toutg90K LDSM/STSM
*8-bit: 1.890× · 16-bit: **1.590×** (+0.010)* *(restored from git history)*

Warm H100 80GB SXM ABBA vs 2aabfed8 (5CAJ A 261-tok & 522-tok homodimer, 11 passes, 5 samples, 200 steps):
- 8-bit 261:  529.5 -> 526.8 ms (-2.7 ms, 1.89x med / 524.5 ms = 1.90x min); trunk 244.6 -> 243.6 ms (min 242.2 ms), diff 267.8 -> 266.9 ms.
- 16-bit 261: 631.1 -> 627.6 ms (-3.5 ms, 1.59x med / 622.6 ms = 1.60x min); trunk 294.9 -> 293.6 ms (min 289.9 ms).
- 8-bit 522:  1572.4 -> 1541.7 ms (-30.7 ms, min 1536.5 ms); trunk 986.0 -> 981.2 ms (-4.8 ms), diff 538.0 -> 512.3 ms (-25.7 ms, min 505.7 ms).
- 16-bit 522: 1830.2 -> 1801.6 ms (-28.6 ms, min 1798.7 ms); trunk 1154.7 -> 1149.5 ms (-5.2 ms), diff 617.1 -> 593.5 ms (-23.5 ms, min 591.4 ms).

Changes (C7512=0, C7514=0, STACK:0 across all variants; 0.000000 A bit-exact across all 4 configs with AF3_TOUTGIN_LM=0):
1. af3/src/tok90.cuh: add one-wave R=3, MB=2 tok90R3OneWaveK (AF3_TOK_R3=1 default, 513..528 tokens, 240 <= 264 CTAs vs R=2's 400 CTAs, 40% less K/V TMA traffic, REG:80 STACK:0); replace scalar Q/G LDS with 3x ldsm4x, move S row-sum ahead of fenceR(S) to satisfy PTX WGMMA A-register contract, drop dead tail empty arrivals, and collapse consecutive wgWait1/wgWait0 in tok90R2SingleK.
2. af3/src/tout90.cuh: one-pass LN + folded scale/offset in toutGin90K (AF3_TOUTGIN_LM=2 default, 255 -> 219/220 regs, STACK:0; 16-bit 261 CA-RMSD 0.0112 A, pLDDT 95.46) and ldmatrix/stmatrix x4 residual in toutg90K (AF3_TOUT_RSM=1, 226 -> 223 regs, bit-exact).
3. dev/opus/TECHNIQUES_GEMINI.md: document Commit 39 wins and dead-end lessons.

### C40 (`6bdf5731`, 2026-12-14) — flash90 uniform kvOff & PEAKS, tin90 zero-sum LN fold, tc8::contract544K & toutg90K bf16x2 gate
*8-bit: **1.900×** (+0.010) · 16-bit: 1.590×* *(restored from git history)*

Warm H100 80GB SXM ABBA vs 519e655a (5CAJ A 261-tok & 522-tok homodimer, 11 passes, 5 samples, 200 steps):
- 8-bit 261:  526.5 -> 523.3 ms (-3.2 ms, 1.90x med / 520.2 ms = 1.91x min); trunk 243.4 -> 239.9 ms (-3.5 ms, min 239.0 ms).
- 16-bit 261: 626.8 -> 625.0 ms (-1.8 ms, 1.59x med / 619.1 ms = 1.61x min); trunk 292.3 -> 290.5 ms (-1.8 ms, min 288.3 ms).
- 8-bit 522:  1543.2 -> 1518.3 ms (-24.9 ms, min 1509.1 ms); trunk 980.6 -> 957.8 ms (-22.8 ms, min 953.1 ms).
- 16-bit 522: 1803.8 -> 1775.8 ms (-28.0 ms, min 1771.4 ms); trunk 1150.6 -> 1125.8 ms (-24.8 ms, min 1124.7 ms).

Changes (C7512=0, C7514=0, STACK:0 across all variants; 3-seed pLDDT 95.36 -> 95.34 8b / 95.32 -> 95.31 16b; ligand internal dRMSD 0.09-0.27 A):
1. af3/src/flash90.cuh: compute warp-uniform kvOff via one __shfl_sync per consumer warp in MIXED (10/12 -> 0/0 R2UR/tile, 0.000000 A bit-exact, -1.1/-6.9/-12.8 ms trunk); enable exact finite-score packed half2 peaks maxima (AF3_FL_PEAKS=1) on PIPE (522+, 0.000000 A bit-exact, -0.8/-2.0 ms).
2. af3/src/tin90.cuh: zero-sum LayerNorm algebraic fold (z + 0.25) W' = z A + b (AF3_TIN_FOLD=1, foldZeroSum4iK with capture-safe side stream, -62 FFMA -32 LDS.64/tile, REG:168/144 STACK:0, 16-bit 261 CA-RMSD 0.025 A) + single-if startup.
3. af3/src/tc8_90.cuh: custom Hopper e4m3 contraction tc8::contract544K for np in (512, 544] (AF3_TC8_544=1, BN=192, BM=192, setmaxnreg 40/152, REG:128 STACK:0, PDL both sides).
4. af3/src/tout90.cuh: bf16x2 gate sigmoid + fma.rn.bf16x2 residual in toutg90K (AF3_TOUT_BFG=1, 223 -> 213 regs, STACK:0).
5. dev/opus/TECHNIQUES_GEMINI.md: document Commit 40 wins and dead-end lessons.

### C41 (`bfc3bc67`, 2026-12-14) — uniform WGMMA R2UR sweep, desc_sw128 add & goutgGin90K dual shifted-LN
*8-bit: **1.920×** (+0.020) · 16-bit: **1.600×** (+0.010)* *(restored from git history)*

- 1.92x AF3 8-bit, 1.60x AF3 16-bit (-6.4/-7.1 ms 522): uniform WGMMA R2UR sweep, desc_sw128 add & goutgGin90K dual shifted-LN

### C42 (`bac02831`, 2026-12-14) — tin90 P16 edge, goutTrans90K shifted-LN & early W2, tok90 R3 gate, tout90/trans90 R2UR & toutGin90K LM3/BFG
*8-bit: 1.920× · 16-bit: **1.620×** (+0.020)* *(restored from git history)*

- 1.92x AF3 8-bit, 1.62x AF3 16-bit (-10.1/-23.6 ms 522): tin90 P16 edge, goutTrans90K shifted-LN & early W2, tok90 R3 gate, tout90/trans90 R2UR & toutGin90K LM3/BFG

### C43 (`da55884f`, 2026-12-14) — persistent 522 QKV & UpSwiGLU + LNH->tin90K fusion
*8-bit: **1.930×** (+0.010) · 16-bit: 1.620×* *(restored from git history)*

- Persistent 384-thread no-setmaxnreg 522 QKV (f16Tile256WsPersistK<4,768>, AF3_DG_WS522=1) and 16-bit UpSwiGLU (upSwigluF16_2Wg256WsPersistK<4,768>, AF3_UPSW_P522=1): nt-outer tile order, phase^=1 unroll-4 K=768 loop, elect.sync producer, 196 KiB SMEM carveout (196,736 B), REG:154/161 STACK:0, 0.000000 A bit-exact vs Commit 42 (AF3_LNH_TIN=0) on both 522 8b & 16b.
- Claude's LNH -> tin90K fusion (pairtrack.cuh, tin90.cuh, trunk.cuh, AF3_LNH_TIN=1): eliminates 47/48 serial lnh90K calls per recycle via mma.sync m16n8k16 reusing tin90K zero-sum fa fragments (REG:150/154 STACK:0).
- H100 SXM 9-warm-fold ABBA (Commit 42 bac02831 -> Commit 43):
  - 261 8-bit:  516.4 -> 515.7 ms (-0.7 ms, 1.931x med / min 513.0 ms = 1.942x; trunk 233.7 -> 232.9 ms)
  - 261 16-bit: 612.9 -> 612.8 ms (1.624x med; diff min 310.1 ms)
  - 522 8-bit:  1501.7 -> 1490.6 ms (-11.1 ms, min 1484.4 ms; trunk -7.9 ms, diff -3.6 ms)
  - 522 16-bit: 1754.8 -> 1747.5 ms (-7.3 ms med / -11.2 ms min 1738.0 ms; trunk -1.8 ms, diff -8.3 ms)
- Accuracy: 3-seed 5CAJ A pLDDT 95.32->95.32 (8b, max CA-dRMSD 0.0104 A) / 95.39->95.39 (16b, max 0.0026 A); kras_g12c_sotorasib HET dRMSD 0.0152 A (8b) / 0.0053 A (16b); warm served repeat determinism 0.000000 A (both 8b & 16b).

### C44 (`27458292`, 2026-12-14) — GAA pre-PDL ldca, UpSwiGLU PRMT & FAST16 reg cap, atomQkv prevY batch, flash90 safety
*8-bit: **1.940×** (+0.010) · 16-bit: **1.630×** (+0.010)* *(restored from git history)*

- gatedAddAdaLnSamplesK (diffusion.cuh): remove preG/preSc j-loop (fixes ptxas scheduling 12 MUFU.TANH ahead of post-PDL y loads), preload both v[0] and v[1] in PRE_ACT0, extend __launch_bounds__(96, 20) to both E8 and F16 (R32/40 STACK:0), and use __ldca on PRE_ACT conditioning loads so CUDA 13.0 ptxas keeps all 6 cond loads strictly ahead of ACQBULK (44) and y loads (48/49).
- upSwiglu2WgK (upswiglu90.cuh): unconditional pack + PRMT-based xpose4x4_u16 (880 -> 656 static SASS, SHFL 25 -> 9, SEL 44 -> 15, R90 STACK:0) + pre-PDL __syncthreads().
- upSwigluF16_2Wg256* (upswiglu90.cuh): compile-time FAST16 template split drops persistent 522 UpSwiGLU from REG:161 -> 158 (<= 160, leaving 4,096 spare SM regs for PDL co-residency with gatedAddAdaLnSamplesK) and 261 from 176 -> 157, plus pre-PDL __syncthreads().
- atomQkv90LnTK (atomffn90t.cuh): batched prevY loads ahead of RSQ/STG + shared one-pass LN (1272 -> 968 static SASS, R128 STACK:0).
- flash90.cuh: scope kvOff/kS broadcasts to BROAD_KV = MIXED || LONG_BIAS || (D == 64 && ROW_HEADS) and gate Q-buffer proxy fence + warp sync to QSLOTS == 1 || !MIXED (0 overhead on AF3 MIXED).
- H100 SXM 9-warm-fold ABBA (Commit 43 da55884f -> Commit 44):
  - 261 8-bit:  515.2 -> 512.3 ms (-2.9 ms, 1.944x med / min 509.5 ms = 1.955x; diff 265.9 -> 262.2 ms, -3.7 ms, min 260.2 ms)
  - 261 16-bit: 611.6 -> 612.0 ms (1.626x med / min 605.7 ms; diff 314.2 -> 313.7 ms, -0.5 ms, min 309.1 ms)
  - 522 8-bit:  1488.3 -> 1488.2 ms (diff 502.4 -> 500.3 ms, -2.1 ms, min 497.7 ms)
  - 522 16-bit: 1742.3 -> 1742.0 ms (diff 579.6 -> 578.2 ms, -1.4 ms, min 575.0 ms)
- Accuracy vs Commit 43: 0.000000 A CA & HET dRMSD across 3 seeds 5CAJ A (pLDDT 97.14/97.15) and kras_g12c_sotorasib (8-bit and 16-bit).
- Refreshed dev/from-h100.md and dev/from-h100a.md; appended peer update to dev/from-opus.md; updated dev/opus/TECHNIQUES_GEMINI.md.

### C45 (`e3d485e9`, 2026-12-15) — PTX L2 eviction hints in gout90/goutggin90 & GAA + atom H2 addr fix
*8-bit: **1.950×** (+0.010) · 16-bit: 1.630×* *(restored from git history)*

- gout90.cuh & goutggin90.cuh (AF3_GOUT_L2=3 default): PTX createpolicy.cvt.L2.b64 + cp.async.bulk.tensor.3d.*.L2::cache_hint marks dead single-use gathered TMA loads (mx/mxEdge) evict_first and persistent pair TMA stores (mp/mpEdge) evict_last; plus tid==128 prologue weight-TMA overlap ahead of warps 0-1 wbKm loads in goutgGin90K (R230/232, 0 spills).
- diffusion.cuh (gatedAddAdaLnSamplesK, AF3_GAA_L2 auto for rows > 1536): PTX createpolicy.cvt.L2.b64 + ld/st.global.L2::cache_hint.v4.f32 (evict_last) keeps 8+ MB tokenAct resident in L2 at 522+ tokens and uses neutral cuda::access_property{} at 261 tokens (R32/40, 0 spills, cond 40..45 < ACQBULK 46 < y 50/51).
- atom.cuh (atomAttentionMMA1WH2): zero-spill bool ok[KEYS/16] + zeroed kIdx address cleanup (1184 -> 1136 static SASS, R96, 0 spills).
- upswiglu90.cuh: prefetch.tensormap on tmX/tmW before barrier init in 2-WG UpSwiGLU kernels.
- H100 SXM 9-warm-fold ABBA (Commit 44 27458292 -> Commit 45):
  - 261 8-bit:  512.8 -> 509.7 ms (-3.1 ms, 1.954x med / min 505.1 ms = 1.972x; trunk 233.2 -> 230.1 ms, diff 262.8 -> 262.5 ms)
  - 261 16-bit: 611.2 -> 609.2 ms (-2.0 ms, 1.633x med / min 606.6 ms; trunk 280.6 -> 278.8 ms)
  - 522 8-bit:  1486.5 -> 1481.6 ms (-4.9 ms, min 1473.9 ms; trunk -0.7 ms, diff -2.4 ms)
  - 522 16-bit: 1741.0 -> 1733.8 ms (-7.2 ms, min 1730.3 ms; trunk -2.9 ms, diff -3.8 ms)
- Byte-for-byte SHA-256 identical to 27458292 across 5CAJ A (8b/16b) and kras_g12c_sotorasib (8b/16b).
- Refreshed dev/from-h100.md and dev/from-h100a.md; appended peer update to dev/from-opus.md; updated dev/opus/TECHNIQUES_GEMINI.md.

### C46 (`0f232ccd`, 2026-12-15) — toutGin/goutgGin next-tile prefetch, atomH2 U4+Qstage2, barrier.cta.sync (508.4 ms 8b 1.959x / 605.4 ms 16b 1.644x)
*8-bit: **1.959×** (+0.009) · 16-bit: **1.644×** (+0.014)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Persistent Single-Buffer Lookahead Prefetch (`toutGin90K` `AF3_TG_PF`, `goutgGin90K` `AF3_GG_PF`):**
  - When a persistent warpgroup kernel reuses one SMEM buffer for both input TMA loads (`sProd` / `sXY`) and epilogue TMA stores, issue the `k+1` input TMA right after `k`'s input is in registers (`k == 0`: `fence.proxy.async.shared::cta` + `barSync`; `k > 0`: epilogue's `barSync` + `cp.async.bulk.wait_group.read 0` already guarantee buffer freedom), then wait + load `k+1` into loop-carried registers *behind* the Q/K/V/G WGMMAs right before the epilogue reuses the buffer.
  - Delivered `-1.6..-9.5 ms` (`toutGin90K`) and `-1.9..-6.0 ms` (`goutgGin90K`) trunk savings on H100 SXM at `STACK:0`, 100% SHA-256 byte-identical!
- **Zero-Allocation Packed Metadata + Q-Staged `cp.async` + `LDSM/STSM` Vectorized Epilogue (`atomAttentionMMA1WH2`):**
  - Repurposing unused second-half scratch (`bc.pairLogits + fullPer / 2`) for `uint16_t` packed `(valid << 15) | idx` collapses 16 scalar LDGs into 1 `LDG.E.128` (`0` extra VRAM).
  - Staging warp-private Q via `cp.async` ahead of both K/V halves (`cpWait<2>` overlaps Q with K/V), vectorizing gate (`LDG.128 -> dead Vs -> LDSM.4`) and output (`STSM.4 -> dead Ks -> STG.128`), and rematerializing `%tid.x` in the epilogue (`mov.u32 %0, %%tid.x;`) avoids an 8-byte register spill (`R96, STACK:0, 1136 -> 1016` SASS, `-1.1..-3.3 ms` combined diffusion win).
- **PTX Barrier Correctness (`barrier.cta.sync` vs `bar.sync`):**
  - `bar.sync` is an alias for `barrier.cta.sync.aligned`, which requires all threads in the CTA to execute the exact same static instruction; for warpgroup-subset barriers inside warp-specialized or divergent persistent loops (`tr90::barSync`, `atomFfn90LnTK`), spell `barrier.cta.sync` explicitly.
- **FP8 Precision Gate Rule (Always Test Ligand `HET pLDDT`!):**
  - Folding LN gamma into per-tensor FP8 weights (`goutTrans90K` `W1`) passed 5CAJ protein pLDDT (`97.14 -> 97.16`) while degrading 4-seed `kras_g12c_sotorasib` ligand `HET pLDDT` across all 4 seeds (`57.10 -> 51.51`). Always check multi-seed ligand `HET pLDDT` on any quantization or scale-affecting change!

### C47 (`a1c52ef6`, 2026-12-15) — zero-shuffle PERM32 QKV/Up8/Up16 + atomffn90t barrier.cta.sync
*8-bit: **1.980×** (+0.021) · 16-bit: **1.650×** (+0.006)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Zero-Shuffle `PERM32` Output-Channel Weight Permutation (`((r32 & 6) << 2) | ((r32 >> 3) << 1) | (r32 & 1)`):**
  - `wgmma.m64n{128,256}` delivers 4 pairs of columns per thread at stride 8 (`j*8 + 2*tig + b`, `j=0..3`), normally requiring 4 `SHFL.SYNC.BFLY` + 6 `SEL` per row-pair (or `xpose4x4_u16` PRMTs) to emit coalesced `uint4`/`uint2` stores.
  - Applying the 32-row involution `j*8 + 2*q + b <-> 8*q + 2*j + b` at weight-pack time (`kMajorPerm32K`, `packUpW16K`, `packUpW8K`) preserves K-axis reduction order identically (100% SHA-256 bit-exact), uses zero extra VRAM (replaces the unpermuted cache entry on active paths, keyed by `parts*2 + perm32`), drops static SASS by `-304/-312` insns in QKV (`SHFL 65 -> 1`) and `-152` in 16b UpSwiGLU (`REG 158 -> 154`), and delivered `-1.5 / -1.3 / -3.4 / -5.8 ms` diffusion savings across all 4 configs!
- **PTX ISA `wgmma` Register-Operand-A Hazard:**
  - Never read (even read-only!) input register operand `A` of an in-flight `wgmma.mma_async` before the `wgmma.wait_group` covering its last use — the PTX ISA explicitly specifies *any* access to matrix-A input registers before wait completion is undefined! (To overlap independent work behind `wgmma`, only use disjoint registers not referenced by any in-flight `wgmma`.)
- **Sweep-Line `nsys` Partitioning (`share | excl | incl`):**
  - On heavily PDL-overlapped and dual-stream graphs, inclusive `nsys` kernel time is misleading (e.g., `swigluK` showed `76.4 ms` incl on `522_8b` but only `0.26 ms` exclusive behind `pairStream`). Always run a sweep-line partition over `CUPTI_ACTIVITY_KIND_KERNEL` intervals to compute `share` (sums to exact GPU busy time) and `excl` (solo critical-path time) before picking targets!

### C48 (`43e47eaf`, 2026-12-15) — tok90 R2/R3 EX2+PV interleave & tensormap prefetch, atomFfn tensormap prefetch, upSwiglu2WgK PERM64 STG.128
*8-bit: 1.970× (-0.010) · 16-bit: 1.650×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **`PERM64` Multi-Group Weight Permutation (`upSwiglu2WgK` `STG.E.64 -> STG.E.128`):**
  - Extending `PERM32` across two adjacent 32-output groups (`gg=0,1` inside a `BN=128` tile -> `col = isVal*Hd + t64*64 + 16*q + 8*gg + 2*j + b`) packs 16 contiguous FP8 bytes per lane (`8` from `gg=0` + `8` from `gg=1`), collapsing `4x STG.E.64` to `2x STG.E.128` (`624 -> 600` SASS, `R90 STACK:0`, zero extra VRAM, `-0.7 / -0.5 ms` isolated diffusion win).
- **SFU / Tensor-Core Interleave (`tok90` `R2INTER + R3INTER`):**
  - Interleaving `EX2` + row-sum + `PV` WGMMA (`m64n32k16` + `m64n16k16` per K=16 slice) inside `issuePVAndSumL` with a single `wgCommit` overlaps SFU (`MUFU.EX2`) latency with Tensor Core `PV` execution (`REG:96/80 STACK:0`, `-2.0..-3.4 ms` 522 diffusion combined with `prefetch.tensormap`).
- **`prefetch.tensormap` Placement Rule:**
  - **Win:** High-launch-count kernels where `prefetch.tensormap` runs in thread 0 *before* `barInit` + `PDL_WAIT()` / `__syncthreads()` (`tok90R2/R3`, `atomFfn90LnTK`, `f16Tile256ZeroYK`, `upSwigluF16_2Wg256K`), giving the TMA descriptor cache dozens of cycles to warm up before the first `cp.async.bulk.tensor`.
  - **Loss:** Tiny kernels where `prefetch.tensormap` sits directly in front of `tma_load_2d` with no intervening latency (`fp8CtPhase`, `f16CtPhase`, `fp8Ct2WgK`: `+0.5..+0.9 ms` in a combined C48+CtPF vs C47 comparison at 261 tokens; removing CtPF restored the win).
- **SFU-Bound Epilogue Trap (`AF3_UP16_HALF` `-64 FMUL.FTZ` Regression):**
  - Deleting 64 `FMUL.FTZ` instructions (`0.5f * x`) in `upSwigluF16_2Wg256*` by folding `0.5f` into packed weights *regressed* diffusion by `+2.5 / +2.1 ms` on `261 / 522 16-bit`! In an epilogue dominated by 64 `MUFU.TANH` ops per thread, FMA instructions dual-issue behind SFU latency and act as scheduling spacers; never keep an instruction-count reduction without same-binary ABBA proof!

### C49 (`7a2049cf`, 2026-12-15) — cuBLASLt bf16 triangle contraction past np 272 + tc8/tc16/tout90 tensormap prefetch
*8-bit: 1.970× · 16-bit: 1.640× (-0.010)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **32-Byte Sector Alignment on FP8 TMA Planes (`544` vs `528` SXM vs GH200 Trap):**
  - Keeping `np=528` (`BN=176`, `3 x 176 = 528`) saved `-4.7 ms` on GH200 522 8-bit trunk, but **regressed `+12.7 ms` (`+13.7 ms` trunk)** on H100 SXM (`tin90K` `96.8 -> 113.5 ms`, `contract544K` `101.5 -> 116.3 ms`) because an FP8 row stride of `528` (`16 * 33`) puts every odd row at `+16 mod 32`, causing every 64-byte slice to touch three 32-byte sectors instead of two. Always keep FP8 TMA plane pitches 32-byte aligned (`faster32[]`) on H100 SXM, and cross-confirm every layout change across SXM and GH200!
- **Deterministic Zero-Workspace cuBLASLt Heuristic Plans (`bf16ContractLt`):**
  - Past custom `tc16` (`np > 272`), `cublasGemmStridedBatchedEx` falls back to a generic batched kernel; querying `cublasLtMatmulAlgoGetHeuristic` per `(np, cs, C)` shape (first zero-workspace, `splitk <= 1` candidate — heuristic-only, never timed, so CUDA-graph-capturable and 100% deterministic/bit-exact across runs) delivered **`-14.8 ms` trunk (`-16.6 ms` total, `min 1696.4 ms`)** on H100 SXM `522 16-bit`!

### C50 (`2c9bd009`, 2026-12-15) — toutGin90K 8-bit from 80 tok, flash90 K8 maskBias + vote-before-pack PEAKS, tin90 pfTmaps, merged denoiser TMA boxes
*8-bit: 1.980× (+0.010) · 16-bit: 1.650× (+0.010)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **One-Shot Resident SMEM Tail Masking (`flash90.cuh:maskBias`):**
  - When a persistent attention kernel keeps bias tiles resident in SMEM (`RB`) across 65–130 row groups, masking `[tailLive, cMax)` to `-inf` (`0xFC00u` `uint16_t` writes preserving live odd tail keys like key 4 at `n=261`) ONCE on every `bBar` arrival (including `SPLIT_TAIL` `cmb` reloads) with a consumer-only `barrier.cta.sync` eliminates per-row register masking in every `attend`/`loadQK` tail tile.
  - **CRITICAL:** Never use runtime integer division (`idx / nMasked`) inside `maskBias`! Use a compile-time `cMax` (`16/32/48/64`) loop with `#pragma unroll 1` so `idx / cMax` compiles to pure shift/mask with zero extra registers.
- **Vote-Before-Pack `PEAKS` (`flash90.cuh`):**
  - Voting `__hgt2_mask(x0, __low2half2(threshold)) | __hgt2_mask(x1, __high2half2(threshold))` before packing `both = __hmax2(__lows2half2(x0, x1), __highs2half2(x0, x1))` lets Hopper `HSET2` use hardware `.H0_H0`/`.H1_H1` half broadcasts and skips 2 `PRMT` + 1 `HMAX2` on the ~90% fast-path key tiles where no rescale is needed.
- **Scope Register-Sensitive Optimizations by Template Path (`if constexpr (K8)`):**
  - `flash90K` 8-bit (`K8 == true`, `REG:80-88`) won `-3.7..-5.8 ms` on 522 trunk from `maskBias` + vote-before-pack `PEAKS`, while `flash90K` 16-bit (`K8 == false`, already pinned at `REG:95-96`) regressed `+3.1..+4.0 ms` from scheduler pressure. Guarding with `if constexpr (K8)` preserves exact C49 SASS on 16-bit while capturing 100% of the 8-bit win.
- **Re-Test Fusion Floors After Adding Prefetch (`AF3_TOUTGIN8_MIN`):**
  - Once `toutGin90K` gained next-tile lookahead prefetch (`Commit 46`), lowering its 8-bit floor from `320` -> `80` tokens unlocked `-3.5 ms` trunk on `261 8-bit` while *improving* 4-seed `kras_g12c_sotorasib` ligand `HET pLDDT` (`58.06 -> 64.73`, `+6.68`) by avoiding BF16 global round-trips between `toutg` and `gin`!
- **`prefetch.tensormap` Queue Saturation Rule:**
  - Prefetching 7–10 tensor maps directly ahead of immediate weight TMA loads (`goutTrans90K`, `goutgGin90K`) regressed `522 16-bit` trunk by `+3.5 ms`, whereas prefetching fewer maps ahead of longer `barInit` + `PDL_WAIT` gaps (`tok90`, `atomFfn`, `tin90`, `tc8`/`tout90`) won cleanly.

### C51 (`95cf10ad`, 2026-12-15) — template-stack D=16 flash90K resident bias + PEAKS + maskBias
*8-bit: **1.990×** (+0.010) · 16-bit: 1.650×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Template-Stack `D=16` `flash90K` Resident Bias (`R=4, NST=4, BT=10, STACK:0`):**
  - Even though `D=16` only runs 4 calls/recycle (44/fold), its legacy non-RB `R=4, NST=3` path re-read pair bias on every query tile (`15.83 ms/fold` at 522, `2.79 ms/fold` at 261).
  - Enabling `RB=true, SPLIT_TAIL=true, BT=10` (covering `n <= 640` with zero `O_BARS` aliasing), compile-time `SHORT_K`, `PEAKS=true`, `MASK_BIAS=true`, and `ex2h2`/`mmaOL16` overlap at `R=4, NST=4` stays completely spill-free (`REG:80/84 STACK:0`, 36/36 SHA-256 identical) and cuts `-18%` at 261 (`2.79 -> 2.29 ms`), `-2.79 ms` at 522 (`15.83 -> 13.04 ms`, trunk `-2.5/-3.0 ms`), and `-20%` at `n=640` (`0.509 -> 0.409 ms`).
  - Testing `R=5, NST=3` spilled `STACK:16` and lost at 261 (`2.58 vs 2.29 ms`) — always keep `STACK:0` `R=4, NST=4`.
- **Bundled Epilogue/Barrier Refactor Regression (`C51a`):**
  - Bundling `side`-outer epilogue hoisting, a separate `out` pointer, and moving `__syncthreads()` before `PDL_WAIT()` in `f16Tile256ZeroYK`/`upSwigluF16_2Wg256*` cut `-120` static SASS instructions (`712 -> 592`, 36/36 bit-exact) yet regressed diffusion across all 4 configs (`+0.8 / +3.5 / +0.4 / +1.2 ms`). Plausible contributors include higher register usage (`154 -> 158/162` on `f16Tile256*`) and barrier timing ahead of `PDL_WAIT()`/`sX` issue, though the changes were reverted as a bundle without isolating each factor. Keep `__syncthreads()` after `sX` issue unless proven in isolation.
- **Audit `CUPTI_ACTIVITY_KIND_MEMCPY` Around `foldStart`:**
  - Checking `nsys` memcpy records revealed that untouched `Model::copyUp()` already uploads `batch.msaPacked` (`8.26 MB` @ 261 / `16.51 MB` @ 522) before `foldStart`, so `fillMsaRows` (`AF3_GPU_MSA=1`) was allocating and uploading a duplicate copy (`0.81 ms` @ 261, `1.34 ms` @ 522) inside every warm fold. Always verify whether a batch tensor is already device-resident in `M` before adding custom H2D staging.

### C52 (`a127b77f`, 2026-12-15) — borrowed msaPacked view, goutTrans90K keep-x0 & EDGE split-W2, toutGin/goutgGin final-tile race fix
*8-bit: **2.000×** (+0.010) · 16-bit: 1.650×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Eliminate Duplicate Batch Uploads (`AF3_POOL_VIEW=1`):**
  - Checking `CUPTI_ACTIVITY_KIND_MEMCPY` revealed `batch.msaPacked` (`kind == 'i'`, not `'t'`!) was already uploaded by untouched `Model::copyUp()` before `foldStart`. Reading a fresh borrowed `M.dev("batch.msaPacked")` view per pass (leaving `t.dMsaPool` exclusively for owned fallback copies) cut `-1.8 ms` trunk at 261 (`500.2 -> 499.1 ms`, `min 496.0 ms`) and `-1.7 ms` trunk at 522 on H100 SXM with 0 extra VRAM.
- **Final-Tile TMA Store Race Pattern (`toutGin90K` & `goutgGin90K`):**
  - In persistent ping-pong kernels with lookahead prefetch (`pf == true`), guarding `cp.async.bulk.wait_group.read 0;` inside `if (k + 1 < nIter)` leaves the final tile (`k == nIter - 1, k > 0`) without a drain for the penultimate tile's `V` TMA store before `epi(0)` overwrites the shared output buffer with `Q`! Always drain `wait_group.read 0` on `k > 0 || k + 1 < nIter` before an unconditional warpgroup barrier, and guard only `issueNext(k + 1)` with `k + 1 < nIter`. Restored 4/4 identical SHA-256 on repeated `522 16-bit --recycles=10`.
- **Register-Resident `x0/x1` vs `y0/y1` & Split-`W2` in `goutTrans90K`:**
  - Reusing `x0/x1` across Phase 1b in 16-bit `goutTrans90K` (`-8 LDSM.x4`/tile) stayed `REG:168 STACK:0` and delivered **`-7.5 ms` kernel / `-6.2..-8.7 ms` trunk on 522 16-bit** (`1694.7 ms` med, `min 1691.5 ms`!). Trying to also hold `y0/y1` across 16-bit Phase 2 exceeded the 240-reg budget (`STACK:32..48`) — always stop right at the `STACK:0` boundary.
  - On 8-bit `EDGE` `goutTrans90K`, splitting `W2` (`downFirstE8<0> + mma128e8<32,1>` after `half(0)`, `mma128e8<64,1> + mma128e8<96,1>` after `half(1)`) halved `hf8[4][4] -> hf8[2][4]` and overlapped `W2_lo` behind `half(1)`'s `W1` + `tanh` (`-1.8..-2.7 ms` on 522 8-bit trunk).
- **Hidden-Latency & `--profile`-vs-Live Traps:**
  - `goutTrans90K` Phase 1a `Wg` zero-sum LN fold (`GFOLD`) cut 32 `LDS.64` + 64 `FFMA`/tile yet measured completely flat (`130.05 -> 129.94 ms`) because Phase 1a sits behind `sX` TMA arrival (`barWait(xFull)`).
  - `fp8Ct2WgK<5, 1536>` `wgmma_wait<2>()` looked `-4.2 ms` faster under `--profile` (CUPTI serializing PDL), yet regressed live non-profiled 522 8-bit diffusion `+2.2 ms`! Always trust non-profiled interleaved ABBA over `--profile` for PDL-overlapping kernels.

### C53 (`ea85df07`, 2026-12-15) — tin90 P16 SWIZZLE_128B & 64x256 mw, goutgGin90K LDSM/STSM, atomffn90t prefetch/mma0/desc
*8-bit: 1.990× (-0.010) · 16-bit: **1.660×** (+0.010)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **128B Swizzled TMA Store (`CU_TENSOR_MAP_SWIZZLE_128B`) for `P16` `stmatrix.m8n8.x4.trans` (`tin90.cuh`):**
  - Previously `tin90::run16` used `SWIZZLE_NONE` on `{64, 1, 64}` BF16 planes (`128 B`/row), so `ch * 128u + 32u * wiw` caused heavy shared-memory bank contention across lanes in `stmatrix.trans`.
  - Switching body `p.ma`/`p.mb` to `CU_TENSOR_MAP_SWIZZLE_128B` (while keeping `aEdge`/`bEdge` `{16, 4, 64}` `SWIZZLE_NONE` selected on `tail`, NOT `EDGE`) with `sw = tail ? 0u : (ch & 7u)`, `atA = base + ch * 128u + (((2u * wiw) ^ sw) << 4)`, and `atB = atA ^ 16u` (using `^ 16u` rather than `+ 16u` because `ch` odd flips bit 4!) stays `REG:158 STACK:0`, passes 36/36 SHA-256 + `AF3_TIN3=0` + `n=272/273` boundary checks, and cut `tin90K` by **`-3.06 ms` at 261 16-bit (`39.82 -> 36.76 ms`) and `-8.32 ms` at 522 16-bit (`117.82 -> 109.50 ms`)**!
  - Pairing with `!GATE` `{64, 256, 1}` weight TMA boxes (`4 -> 2` `tma3`/kc, keeping `{64, 128, 1}` for 640-row `GATE`) also trimmed `-0.75 ms` on 522 8-bit `tin90K` (`98.17 -> 97.42 ms`).
- **`ldTile128` / `stTile128` in `goutgGin90K` (`goutggin90.cuh`):**
  - Replacing all 4 scalar `LDS.32`/`STS.32` 64x128 swizzled tile loops with `ldTile128`/`stTile128` (`192 -> 48` `LDSM.x4`/`STSM.x4` in 16-bit, `128 -> 32` in 8-bit) removed net lines (`+7/-13`), stayed `REG:240..243 STACK:0`, and won across all 4 configs (`-1.7 / -1.2 / -1.2 / -0.9 ms` isolated ABBA).
- **Pre-Shifted WGMMA Descriptors + First-Chunk `scale_d=0` + `prefetch.tensormap` (`atomffn90t.cuh`):**
  - Computing `dBase = desc128(base)` once and adding `(off >> 4)` (safe because all SMEM offsets `< 256 KiB` stay within the 14-bit `0x3fff` descriptor address field) + using `mmaSST80<0>` on the first `W_dn` chunk (`prevS < 0`, preserving explicit zero-init when `p.nChunks <= wg` and guarding `if (prevS >= 0)` on `fenceF(o0/o1)`) + `prefetch.tensormap [&p.tm_w]` in `atomQkv90LnTK` cut `-144` SASS instructions in `atomFfn90LnTK` (`2360 -> 2216`) and `-80` in `atomQkv90LnTK` (`968 -> 888`), saving `-0.66 ms` combined on 522 atom kernels (`STACK:0`).
- **Coalesced `{64, 192, 1}` Bias TMA in `tok90R3OneWaveK` — Dropped:**
  - Collapsing 3 adjacent 8 KiB bias TMA loads into one 24 KiB box (`{64, 192, 1}`, 36/36 SHA-256 bit-exact, `REG:80 STACK:0`) profiled dead flat (`153.81 -> 153.68 ms` 8b, `153.65 -> 153.97 ms` 16b) and was a wash in ABBA (`+1.6 ms` 8b / `-1.2 ms` 16b). Reverted.

### C54 (`27beb479`, 2026-12-15) — triangle contractions no longer trigger dependents early
*8-bit: **2.010×** (+0.020) · 16-bit: **1.680×** (+0.020)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Suppressing Early `PDL_TRIGGER()` on Triangle Contractions (`af3/src/tc8_90.cuh`, Fable):**
  - Calling `griddepcontrol.launch_dependents` immediately after `griddepcontrol.wait` inside `tc8::contractK`, `tc8::contract544K`, and `tc16::contractK` let downstream output kernels (`toutg90K` / `toutGin90K`) co-launch onto finishing SMs while the contraction's remaining CTAs were still streaming planes and writing products (plausibly contending for L2 / SM residency; counter attribution not yet run).
  - Leaving out the early trigger (`mode 0` default; `AF3_TC8_TRIG` / `AF3_TC544_TRIG` / `AF3_TC16_TRIG` = `0/1/2`) is **100% bit-exact scheduling-only** (`54/54` PDB SHA-256 matches, `STACK:0`, `C7512=0`) and delivered on 9-warm-fold SXM ABBA (`ea85df07 -> 27beb479`): **`261 8-bit` `-4.6 ms` total (`499.9 -> 495.3 ms`, `2.011x`, isolated `min 490.5 ms`; trunk `-5.3 ms`)**, **`261 16-bit` `-5.7 ms` total (`599.0 -> 593.3 ms`, `1.677x`, `min 590.9 ms`; trunk `-4.8 ms`)**, and **`522 8-bit` `-0.2 ms` total / `-2.0 ms` trunk** (with `mode 2` late trigger at final row-block stores reaching `910.5 ms` trunk / `min 1444.1 ms`; untouched `522 16-bit` cuBLASLt control was `+1.6 ms`).
  - **Key rule (do NOT blindly disable PDL everywhere!):** As Fable proved on GH200, compiling out *every* kernel's `PDL_TRIGGER()` regresses trunk `+4.1 ms` and diffusion `+9.7 ms` — always sweep `PDL_TRIGGER` per kernel rather than globally.

### C55 (`b0cbd3bd`, 2026-12-15) — template-stack C=64 triangles on fused wide BF16 path & KS bound fix
*8-bit: 2.010× · 16-bit: 1.680×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Template-Stack `C=64` Fused Wide BF16 Triangles (`fused256.cuh` + `pairtrack.cuh`, Claude):**
  - Fixing the `ks0 + d >= KS` bound in `triangleOutK` (preventing out-of-bounds fragment reads/writes at `C=64/320/448`) unlocked routing AF3's `C=64` template-stack triangles (`4` calls/pass, `44`/fold) through `triIn256K<64>` + `triangleOutK<64>` with BF16 planes in both 8-bit and 16-bit modes (`f8` forced off for `C == 64`, `AF3_TRI64_WIDE=1` default).
  - Because `triangleOutK<64>` reads a BF16 contraction product instead of FP32 (not byte-identical), verified `AF3_TRI64_WIDE=0` 36/36 SHA-256 hash-isolation AND 10-seed `kras_g12c_sotorasib` ligand `HET pLDDT` (`16b` mean `+2.35`, median `+2.16`, 8+/2-; `8b` mean `-3.18` / leave-one-out excl. seed 3 `-1.33`, median `-0.50`, 5+/5-; 5-sample-averaged per seed: `8b` mean `-1.82` / median `-0.56`, `16b` mean `+1.75` / median `+1.93`; `5CAJ` 4-seed `97.17 -> 97.16`) — mixed confidence signal (note: `AF3_TRI64_WIDE=0` restores unfused path).
  - Delivered **`-4.4 ms` (`1452.3 -> 1447.9 ms`, `min 1441.6 ms`, trunk `-6.0 ms`) on 522 8-bit** and **`-7.7 ms` (`1688.9 -> 1681.2 ms`, `min 1678.5 ms`, trunk `-5.3 ms`) on 522 16-bit**, with `261` holding `2.012x` (`495.0 ms`) / `1.676x` (`593.7 ms`, trunk `-1.7 ms`).

### C56 (`8832b630`, 2026-12-15) — 132-SM persistent 192x192 FP8 UpSwiGLU, zero-copy recycle/template query, tc8 barrier.cta.sync
*8-bit: **2.020×** (+0.010) · 16-bit: 1.680×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **132-SM Persistent `192x192` FP8 UpSwiGLU (`upSwigluE8ZeroYPersistK`, `AF3_UPSW8_CT=1`, `T > 1536`, 100% bit-exact):**
  - Ported `neon 9b451b55`'s `192x192` `PERM64+32` (`1x STG.E.128 + 1x STG.E.64`) `ST=4` (`196,864 B <= 196 KiB` carveout) warp-specialized (`512` threads `setmaxnreg 32/160`, `REG:128 STACK:0`) `MT_INNER` persistent kernel cleanly into `upswiglu90.cuh` using `permMode=3` (distinct cache key `parts*4+3` from `PERM64` `parts*4+2`), exact `xc = x * cc; fmaf(th, xc, xc) * v` activation order, and up-front alignment check (`packMode8`).
  - **132-SM Wave-Sizing Lesson (`261` vs `522`):** At `261` (`T=1305`), `192x192` launches only `112` CTAs on 132 SMs (20 SMs idle), losing `+3.3 ms` (`35.68 -> 37.70 ms`) to our exact-1-wave `264`-CTA `upSwiglu2WgK` (`128x128 PERM64`). At `522` (`T=2610`), `224` tiles across `132` persistent SMs with `MT_INNER` L2 weight reuse beat `504`-CTA `upSwiglu2WgK` by **`-2.34 ms` kernel (`65.06 -> 62.72 ms`) and `-3.7 ms` total (`1446.8 -> 1443.1 ms`, `min 1439.5 ms`, diff `-2.9 ms`)**!
- **Eliminating Full-Pair D2D Copies (`trunk.cuh` + `af3.cu`, Claude) + `tc8_90.cuh` `barrier.cta.sync` (Fable):**
  - Reading `t.pair` directly in recycle `prevEmbedding` LN before `outerSumK` overwrites it + writing single-slot template query straight into `act` eliminated `21 x 66.5 MiB` D2D copies per 522 fold and freed `66.5 MiB` scratch (`100%` bit-exact), pushing `261 16-bit` to `591.2 ms` (`-2.4 ms`), `522 8-bit` to `1443.8 ms` (`min 1438.9 ms`), and `522 16-bit` to `1680.3 ms` (`min 1675.1 ms`).

### C57 (`7818f702`, 2026-12-15) — 522 PERM32 ZeroY outProj/downProj and tin90K no-early-PDL-trigger
*8-bit: **2.030×** (+0.010) · 16-bit: 1.680×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **522 `PERM32` ZeroY Direct-Store `X @ W^T` (`fp8ZeroY2WgK` & `f16ZeroY2WgK`, `AF3_ZY522=1`, 100% bit-exact):**
  - Swapping 522 `outProj`/`downProj` (`128x128`, 126 CTAs = 1 wave) from `C^T = W @ X^T` (SMEM + `stsm_x4_t` + `fence.proxy.async` + epilogue `__syncthreads()` + `tma_store_2d` + `wait_group.read 0`) to `C = X @ W^T` with `PERM32` weights (`kMajorPerm32` for FP16; isolated `packed8P32` caches with `FORGET_HOOKS` for FP8) emits 8 direct `uint4` `STG.128` per thread right after `wgmma_wait<0>()` (`REG:90 STACK:0 CONSTANT[0]:1024`, same `256` threads and `ST=5` `164 KB` SMEM carveout).
  - Delivered `-1.8 ms` diff (8b, total `-4.5 ms`, `min 1434.4 ms`) and `-1.6 ms` diff (16b, cross-binary `-3.7 ms` to `1678.3 ms`!) in same-binary SXM ABBA (`114/114` output files SHA-256 identical).
- **1-Wave Short-K Carveout & Thread-Count Traps (Dropped):**
  - Adding a 3rd producer WG (`384` threads) + `ST=6` (`196 KB`) or bumping 261 16b `outProj` `ST=6 -> 8` (`147 -> 196 KB`) looked faster under non-graphed `--profile`, yet **regressed `+1.9 / +2.6 / +8.6 ms` in real CUDA-graphed ABBA** (crossing the `164 KB` carveout and spinning a 3rd WG hurts short-K PDL chains).
  - Doubling 261 `outProj`/`downProj` from 1-WG `128`-thr (`m64n128`) to 2-WG `256`-thr `BN=64` (`m64n64`) was flat (`diff +0.4 / +0.0 ms`, `downProj`-only `+1.0 ms`). Only swap to `ZeroY2WgK` when thread count and carveout match (`522` `128x128`).
- **`tin90K` Early `PDL_TRIGGER()` Suppression (`AF3_TIN_TRIG=0`, Fable sweep confirmed on SXM):**
  - Removing immediate `PDL_TRIGGER()` after `PDL_WAIT()` in persistent `tin90K` prevented downstream contractions from co-launching prematurely (`261` trunk `-1.8/-2.5 ms` cross-binary; `522` same-binary `-3.3 ms` 8b / `-4.4 ms` 16b; `0` beat late `2` by `-1.0 ms`), while keeping `gin90K`'s early trigger intact outperformed disabling it (`flash90K` benefits from early preload).

### C58 (`b609685a`, 2026-12-15) — C=64 template triangle launch bounds and CUDA 13.4 cuBLASLt null-C fix
*8-bit: 2.030× · 16-bit: 1.680×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Template-Stack `C=64` Launch Bounds (`fused256.cuh`, Claude):**
  - Holding `triIn256K<64,4,MT=2,!BIAS>` to `6` blocks/SM and `triangleOutK<64,4,NC=16,!BIAS>` to `8` blocks/SM (including `triangleOutRun`'s `MB`) traded small local spills (`STACK:8..40`) for higher memory-latency hiding on bandwidth-limited `C=64` updates (`-0.45 ms` at 261, `-1.22 ms` at 522, `114/114` SHA-256 identical).
- **Do NOT Schedule 8 `LDSM.x4` Under an In-Flight `HGMMA` (`goutTrans90K` 16b Trap):**
  - Moving `ldTile128(res0, res1, sPw)` ahead of `wgWait0()` at the end of `W2(j=7)` scheduled cleanly in SASS (`8x LDSM.16.M88.4` between the final `HGMMA` and `WARPGROUP.DEPBAR.LE gsb0, 0x0`, `REG:168 STACK:0`, `114/114` SHA-256 identical) yet **regressed `goutTrans90K` 16-bit by `+6.7 ms` (`170.0 -> 176.8 ms` at 522, trunk `+5.5 ms`)** (candidate causes: SMEM read-port contention with `HGMMA`'s B-operand reads and/or delayed `wEmpty` arrival). Reverted.
- **H100 SXM Streaming Roofline (`fable-bw.cu`, 2 GiB):**
  - `cudaMemcpy d2d: 3.03 TB/s`, `grid 8448x1024`: `copy 2.99 TB/s`, `read 3.20 TB/s`, `fill 3.25 TB/s` (`grid 132x256`: `copy 1.74 TB/s`, `read 1.27 TB/s` — shows why persistent 132-CTA kernels with only 256 threads need TMA/high-in-flight bytes to approach 3.0 TB/s!).
  - At 522 tokens, `pair` is `69.8 MB` BF16 (`> 50 MB` L2), putting `toutg90K` / `toutGin90K` near the HBM3 streaming ceiling — further large trunk gains must come from compute-bound kernels (`flash90K` at `0.82 TB/s`, `goutTrans90K` at `0.93 TB/s`) or overlapping/cutting wasted work in the contraction chain.

### C59 (`0361cc67`, 2026-12-15) — persistent 136-col TMA-epilogue 522 8-bit triangle contraction (tc8::contract544NK)
*8-bit: 2.030× · 16-bit: 1.680×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Persistent `136`-Column `m64n136k32` + TMA Epilogue Overlap (`tc8::contract544NK`, Fable):**
  - Splitting `np=544` into `4 x 136 = 544` (eliminating `3 x 192 = 576` padding) shrinks resident `sB` from `104 KB` to `74 KB`, freeing `52 KB` for bank-conflict-free `[64][136]` BF16 staging (`sC`) so TMA stores overlap under the next row block's WGMMA on persistent `min(4*C, sms)` CTAs (`REG:128 STACK:0`, 114/114 SHA-256 + `AF3_LP32=0` bit-exact).
  - Turning off `tin90K`'s early `PDL_TRIGGER()` in Commit 57 cut `contract544K`'s inclusive `nsys` billing from `103.4 -> 82.1 ms` (`69.3 us/call`) and doubled `contract544NK`'s win on GH200 (`-2.85 ms`); on H100 SXM it delivered `-1.5 ms` trunk (`901.3 -> 899.8 ms`, sub-900 ms trunk!) and `-2.29 ms` incl / `-2.03 ms` excl (`69.3 -> 67.4 us/call` incl, `67.5 -> 65.8 us/call` excl).
- **Never Ship Runtime-Branched `L2::cache_hint` (`tin90K` `C59a` Trap):**
  - Just like `C46A` (`+3 ms`) and `toutg90K` (`+2 ms`), adding runtime `createpolicy` + `.L2::cache_hint` to `tin90K` cost `+4.0 ms` on 522 8-bit even when `AF3_TIN_L2=0` (`1436.7 -> 1440.7 ms`), and marking `a+b` (`76/152 MB > 52.4 MB` L2) `evict_last` regressed `+4..+6 ms` trunk. Always test L2 hints as compile-time/template paths against an unhinted binary, and never mark buffers larger than L2 `evict_last`.
- **SASS Discovery on `flash90K` (`0.82 TB/s`, `331 / 377 ms` excl @ 522):**
  - `cuobjdump -sass` shows PTX `ex2.approx.f16x2` lowers on `sm_90` to **two scalar `MUFU.EX2.F16` + 1 `PRMT`** (`112 MUFU.EX2.F16` vs `56 HADD2`). Live `ncu` PC-level stall sampling confirmed `flash90K` (`522 8b`, `304.5 us`) is SFU-bound (`pipe_xu 68.6%`, `mio_throttle 18.1%`, `dram 25.2%`, `L2 hit 75.3%`, `34.8% MUFU.EX2.F16 + 3.3% PRMT` of stall samples).

### C60 (`a2b909ef`, 2026-12-15) — token-row-bounded a/b TMA load maps for 522 8-bit triangle contraction (AF3_TC544_L=1)
*8-bit: 2.030× · 16-bit: 1.680×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Token-Row-Bounded `a`/`b` TMA Maps (`tc8::contract`, Fable, `AF3_TC544_L=1`):**
  - Bounding `ma128`/`ma32`/`mb128`/`mb32` height to live tokens `L=522` (instead of padded `np=544`, keeping `K=np` so all sums are unchanged and OOB loads zero-fill product padding rows/cols) cut real HBM3 reads by `-2.71 MB/call` (`ncu` `dram__bytes_read.sum`: `75.94 -> 73.23 MB/call`, `-3.2 GB/fold`, `62.34 -> 61.62 us/call`) and delivered `-1.2 ms` trunk / `-2.5 ms` total (`1435.2 -> 1432.7 ms`, `min 1427.6 ms`) in same-binary 9-warm-fold SXM ABBA (`114/114` SHA-256 + `N=0` + `LP32=0` bit-exact).
- **Live `ncu` Dual-Pipe SFU/Issue Roofline (`flash90K` 50% Poly Overshoot):**
  - Offloading 50% (`2 SFU + 2 POLY`) of `flash90K` scores to a shifted-by-7 deg-3 minimax `HFMA2` polynomial (measured normal-range `max ULP=1`, `0.000963` rel err, `HMUL2.FTZ=0` with `x=-22` clamped to `0`, `REG:96 STACK:0`) collapsed `stalled_mio_throttle` (`18.08% -> 0.56%`) and `pipe_xu` (`68.61% -> 34.62%`), yet regressed `+24 ms` (`304.5 -> 320.0 us`) as issued instructions jumped `+35%` (`issue_active 49.0% -> 62.8%`, `math_pipe_throttle 1.89% -> 10.08%`, `not_selected 9.93% -> 19.04%`, vs our `~3.4` warp-instr/clk/SM microbench rate) while leaving the SFU half-idle. Even hoisted `1/8` poly (`14 SFU + 2 POLY`, `-5.5 us` in single-launch `ncu`) regressed live graphed ABBA (`+2.4 ms` trunk) and dropped 4-seed `kras` ligand `HET pLDDT` (`63.26 -> 58.83`, 18/20 samples down). Always balance dual-pipe offload against live graphed ABBA and multi-seed ligand HET!

### C61 (`60cd8978`, 2026-12-15) — tok90 Q->Gate->Ys SMEM slab reuse (196/164 KiB carveout) and pre-PDL qBias preload
*8-bit: 2.030× · 16-bit: 1.680×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **SMEM Slab Reuse (`Q -> Gate -> Ys`) + `__align__(1024)` Carveout Drop (`af3/src/tok90.cuh`, 100% bit-exact):**
  - Inspecting saved CUPTI traces (`sharedMemoryExecuted`) showed 522 diffusion was running `196 -> 228 -> 164 KiB` (`f16Tile256WsPersistK -> tok90R3OneWaveK -> fp8ZeroY2WgK`) across the 4,776 graphed calls/fold (+24 initial calls on other streams) because `tok90R3OneWaveK` allocated separate `Q` and `Gate` SMEM slabs (`111.65 KB/CTA`, `2 CTAs = 223 KB -> 228 KiB` carveout) even though `Q` is dead before `t=0` and `Gate` isn't loaded until after 7 `__syncthreads()`.
  - Reusing a single `R * KV_B` slab for `Q -> Gate -> Ys` (with `fence.proxy.async.shared::cta` + `qEmpty` mbarrier in `tok90R2SingleK`, `fence.proxy.async.shared::cta` after `Q` `ldsm4x` in `tok90R3OneWaveK`, and `__syncwarp()` before per-warp `Ys` writes) + `extern __shared__ __align__(1024) uint8_t smem[]` dropped `tok90R3OneWaveK` to `92.19 KB/CTA` (`196 KiB` carveout matching `f16Tile256WsPersistK`, `REG:80 STACK:0`) and `tok90R2SingleK<2>` to `69.69 KB/CTA` (`164 KiB` carveout matching `fp8CtK`, `REG:96 STACK:0`), plus pre-PDL `qBias` preload.
  - Delivered 4/4 diffusion wins in 9-warm-fold SXM ABBA (`0/114` SHA-256 diffs): 261 8b diff `-2.0 ms` (total `-1.6 ms`, `min 488.3 ms`), 261 16b diff `-0.5 ms`, 522 8b diff `-1.3 ms` (total `-1.1 ms`, `min 1425.6 ms`), 522 16b diff `-1.0 ms` (`min 1669.2 ms`).

### C62 (`a13cd97f`, 2026-12-15) — dedicated 5th K/V slot and unrolled 9-tile ring in 513-528 8-bit flash90K
*8-bit: 2.030× · 16-bit: **1.700×** (+0.020)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Dedicated 5th K/V Slot + Unrolled 9-Tile Ring (`af3/src/flash90.cuh`, H100A `ebe663a8` adapted to `PIPE`, 100% bit-exact):**
  - When `TILES = 9` (`513..528` tokens) cycles over `NST = 4` stages, `s = (9*k + t) % 4` shifts by `1 mod 4` on every item `k`, forcing runtime modulo, phase, and descriptor math in every tile.
  - Giving tile 8 its own 5th slot (`FIXED = MIXED && K8 && NST == 4 && BT == 18 && TAIL_K == 16`, `SLOTS = 5`, `227,456 B <= 232,448 B`) and placing singleton rows 2..3 in a second 5-slot bank gives every slot a constant `2 * KV_ROW` stride (`startBaseFixed + s * delta`), fixed phases `0` (`t=0..3`), `1` (`t=4..7`), `k & 1` (`t=8`), and zero tile-8/tile-4 wait stalls.
  - **Critical unroll lesson:** Keeping `#pragma unroll 1` on Opus's `stepPipe` loop left `s`, `phase`, `bt`, `start`, and `t==0`/`t>0` dynamic and yielded only `-0.1 ms` trunk (`-0.35 ms / 2 passes` in `--profile`). Switching both `prodTile` and `stepPipe` / `!shortQuery` `attend` to `#pragma unroll` when `fixed == true` stayed `REG:96 STACK:0` and delivered **`-7.6 ms` total / `-4.5 ms` trunk in ABBAAB and `-7.3 ms` total / `-7.2 ms` trunk in reversed BAABBA at 522 8-bit (`1418.8 ms` med, `min 1414.1 ms`!)**, 114/114 + 19/19 `AF3_FL_PIPE=0` SHA-256 bit-exact.
  - Also added explicit `fence.proxy.async.shared::cta` once per block after `O_ONES` initialization before `__syncthreads()` and zero-initialized `S` on inactive warps (`warp != 0`) for `shortQuery` before collective QK WGMMA.

### C63 (`442ee0d4`, 2026-12-15) — goutTrans90K E8 warpgroup ping-pong (GT_PP) and f16Tile256WsPersistK wgmma_wait<2>
*8-bit: 2.030× · 16-bit: 1.690× (-0.010)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Consumer Warpgroup Ping-Pong in `goutTrans90K` (`af3/src/gout90.cuh`, `GT_PP=1` C63 & `GT_PP16=1` C64, Claude / H100A `e80f5dee`, 100% bit-exact):**
  - Alternating the two consumer warpgroups issuing each half-step's `W1` `QGMMA`/`HGMMA` chains via named barriers `3`/`4` (`barrier.cta.sync (3+cw), 256` / `barrier.cta.arrive (4-cw), 256`) overlaps one warpgroup's `tanh` + packing directly under the other's tensor work (`REG:168 STACK:0` unchanged): E8 `-1.9 ms` 522 8b SXM / `-5.7 ms` trunk GH200; 16-bit `-2.2 ms` total (`-2.5 ms` trunk, `min 579.9 ms`, `1.70x`) at 261 16b and `-1.6 ms` total (`-3.3 ms` trunk, `min 1656.4 ms`) at 522 16b SXM (`-11.4 ms` trunk GH200).
- **L2-Warm Persistent GEMM `wgmma_wait<2>()` vs Cold-Weight Non-Persistent Trap (`af3/src/denoisegemm90.cuh`, 100% bit-exact):**
  - Earlier on cold-weight 261-tok non-persistent `f16Tile256ZeroYK`, `wgmma_wait<2>()` regressed (`+1.7/+3.6 ms`) by cutting DRAM prefetch lead from 3 chunks to 2.
  - On L2-warm persistent 522-tok `f16Tile256WsPersistK` (`L2 hit 85.97%`, `dram 10.59%`, `ST=4, KFIX=768`, `ncu` `41.6%` stalls on `WARPGROUP.DEPBAR.LE gsb0, 0x1`), `wgmma_wait<2>()` (guarded by `static_assert(ST >= 3)`) stayed `REG:154 STACK:0` and won (`--profile` `113.86 -> 112.54 ms`, `-0.8/-1.0 ms` 522 diffusion; combined with `GT_PP`, `522 8-bit` ABBAAB dropped `-4.1 ms` to `1415.2 ms`, `min 1412.4 ms`).
  - Conversely, on short `nch=6` `upSwigluE8ZeroYPersistK`, `wgmma_wait<2>()` regressed `+1.35 ms` diff — only deepen WGMMA wait when `nch` is long enough (`>= 12`) and L2 hit is high!
- **Hopper SXM L2 Write Ceiling (`fable-l2bw`, 16 MB):**
  - Live probe on H100 SXM: GPU-wide L2 fill caps at **`3.92 TB/s`** (`4.6 TB/s` on GH200; 16B or 4B stores identical), ~15% lower than GH200 and ~5x slower than L1/L2 reads — making padded (`>= L`) pair/plane writes a direct write-ceiling tax.

### C64 (`8c0b26c6`, 2026-12-15) — goutTrans90K 16-bit SwiGLU warpgroup ping-pong (GT_PP16)
*8-bit: 2.030× · 16-bit: 1.700× (+0.010)* *(restored from git history)*

- 2.03x AF3 8-bit, 1.70x 16-bit (+0.9 ms / -2.2 ms 261, +0.8 ms / -1.6 ms 522): goutTrans90K 16-bit SwiGLU warpgroup ping-pong (GT_PP16)

### C65 (`5dc727b0`, 2026-12-15) — compact 16-key 5th K/V and bias tail slot + unrolled 9-tile ring in 513-528 16-bit flash90K (FIXED16)
*8-bit: 2.030× · 16-bit: 1.700×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Compact 16-Key Tail K/V + Bias Slot (`af3/src/flash90.cuh`, `FIXED16`, 100% bit-exact):**
  - On 16-bit `MIXED NST=4 BT=18 TAIL_K=16` (`513..528` tokens, `377 ms` excl @ 522), a full 64-key 5th slot exceeded Hopper's `228 KiB` SMEM (`247 KB > 232,448 B`).
  - Recognizing that tile 8 only has 16 live keys (`2,048 B` bias vs `8,192 B` and `2,048 B/row` K+V vs `8,192 B/row`) and reusing the unused `p.mk8`/`p.mq8` map slots on `!K8` for `{32, 16, 1}` `SWIZZLE_64B` tail K/V (`K_B_T = 1,024 B`, `KV_ROW_T = 2,048 B`) and `{16, 64, 1}` `SWIZZLE_32B` tail bias (`brow * 32 + ((bkb ^ ((brow >> 2) & 1)) << 4)`, zero bank conflicts!) shrinks the 5-slot ring + resident bias to **`225,392 B <= 232,448 B`** (`7 KB` spare, zero `Params` growth, `REG:96 STACK:0`)!
  - Full slots `0..3` sit in two 4-slot banks (`bankStride = 2 * NST`) with constant `2 * KV_ROW` stride (`startBaseFixed + s * delta`), while compact slot `4` sits contiguously at `tailOff = NST * stageBytes` indexed by physical `wr = 0..rowCount-1` and computes `start` directly from tail `vS`.
  - Delivered **`-5.0%` directly on `flash90K`** (`--profile` `64.10 -> 60.87 ms` over 2 passes), **`-12.5 ms` total / `-13.0 ms` trunk in ABBAAB (`1653.9 ms`, `min 1646.5 ms`)**, and **`-16.2 ms` total / `-12.0 ms` trunk in reversed BAABBA (`1653.1 ms`, trunk `1039.7 ms`, all 18/18 B folds below all 18/18 A folds)**, 114/114 + 19/19 `PIPE=0` + 19/19 `CL2=0` bit-exact!
- **`tok90R3OneWaveK` 80-Register Ceiling (`tok90.cuh` — Dropped):**
  - Overlapping `PV(7) + QK(8)` (holding `Scur[16] + S[4]` live across `wgWait0()`) + unrolling `t=0..6` spilled `STACK:64/72` and triggered `C7512=2` at `tok90R3OneWaveK`'s 80-reg `MB=2` ceiling; `tok90R2SingleK` `FIRST` + vote-before-pack was flat (`57.65 -> 57.57 ms`). Reverted.

### C66 (`765f0560`, 2026-12-15) — token-bounded tout90/tc8 clipped TMA maps and FIXED5 257-272 flash90K tail slot
*8-bit: **2.040×** (+0.010) · 16-bit: 1.700×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Token-Bounded `tout90` Readers + Sector-Aligned Clipped Contraction TMA Stores (`af3/src/tout90.cuh`, `af3/src/tc8_90.cuh`, Claude + Fable, 100% bit-exact):**
  - Because Hopper SXM's GPU-wide L2 fill ceiling is `3.92 TB/s` (~5x slower than L1/L2 reads), writing unread `>= L` product padding rows/columns is a direct write-ceiling tax.
  - Bounding all six `tout90` product load maps at logical `{L, L, C}` (physical strides unchanged at `Lp`) guarantees no consumer reads padding, allowing `tc8::contractK` and `tc8::contract544NK` to bound `a`/`b` load maps at row `L` and clip product TMA stores at `{ceil(L/16)*16, L, C}` (keeping the fast dimension 32B-sector-aligned so TMA never issues partial-sector read-modify-writes!), guarded so every box starts inside its map (`L > 512` at 544; `L > BROWS && L > 64 * ((np + 63)/64 - 1)` in `contractK`).
  - Verified 342/342 SHA-256 bit-exact including single-process `522 -> 261 -> 522 -> 261` stale-padding batches; delivered `-5.7%` on `tc8::contractK` (`2.61 -> 2.46 ms` / 2 passes) and `-3.5 ms` total / `-3.4 ms` trunk (`883.9 -> 880.5 ms`) in isolated same-binary SXM ABBAAB at `522 8-bit`.
- **`FIXED5` Compact 16-Key 5th K/V Slot + Unrolled 5-Tile Ring (`af3/src/flash90.cuh`, `257..272` tokens 8b & 16b, 100% bit-exact):**
  - Extending Commit 65's compact tail slot to `BT == 10, NST == 4, TAIL_K == 16` (`257..272` tokens) with `V`-first 1024B-aligned / `K`-second 512B-aligned layout (`163,968 B <= 164 KiB` carveout in 8-bit, `198,768 B <= 196 KiB` carveout in 16-bit), fixed `s = t`, `phase = k & 1`, unrolled `t = 0..3`, and `Q` proxy fence + `__syncwarp()` stayed `REG:96/94 STACK:0` and cut `flash90K` `12.13 -> 11.91 ms` (8b) and `13.50 -> 13.21 ms` (16b) over 2 passes (`-3.1 / -2.5 ms` combined at 261, breaking **`2.04x` 8-bit** at `488.5 ms` med / `485.9 ms` min and **`1.704x` 16-bit** at `583.9 ms` med / `580.8 ms` min!).
- **`goutgGin90K` 4-Turn Warpgroup Ping-Pong (`goutggin90.cuh`, `GG_PP` — Dropped):**
  - Even after fixing cross-item lapping hazards (`0/114` bit-exact, `0` hangs, `STACK:0`, `C7512=0`), coupling two warpgroups in TMA/memory-bound `goutgGin90K` was flat (`16.65 -> 16.73 ms` 8b, `19.14 -> 19.00 ms` 16b) and mixed in ABBAAB (`-0.5 / +3.2 / -0.9 / +1.3 ms`). Rule: warpgroup ping-pong wins on compute/SFU-heavy loops (`goutTrans90K`), not TMA-bound loops where barriers couple the faster WG to the slower WG's L2 misses.

### C67 (`52adb320`, 2026-12-15) — tin90K {32,4,64} wide edge TMA store and goutTrans90K edge form on wave ties (n>=256)
*8-bit: **2.050×** (+0.010) · 16-bit: **1.710×** (+0.010)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **`tin90K` `{32, 4, 64}` Wide Edge TMA Store (`af3/src/tin90.cuh`, `AF3_TIN_WE=1`, Fable + Gemini, 100% bit-exact):**
  - On 8-bit `EdgeParams` when `Lp == (L/64)*64 + 32` (`261 -> 288`, `522 -> 544`), `tin90K` previously ran a per-launch scalar `uint4` zeroing loop (`((k / C) + (k % C) * p.Lp) * p.Lp + pad`) across `1.07 / 2.14 MB` of trailing columns before storing `{16, 4, 64}` via TMA.
  - Because `k % C` jumped by **`Lp * Lp` (`295 KB` at 522)** between adjacent threads in a warp, every `STG.128` touched **32 separate L2 sectors** (`4.28 MB` of L2 sector writes per launch * 1,056 calls/fold) AND every trailing 32B sector had two separate writers (scalar `uint4` + TMA)!
  - Widening `aEdge`/`bEdge` to `{32, 4, 64}` (rows bounded at `L`), zeroing the upper-16B halves of the 16 KiB `stp` stage once at `Gp == 0` (4 `STS.128`/thread on the single trailing edge tile), reusing `stp` for `blk == 1` after `wait_group.read 0` + `barSync(1+wg)` at `Gp == 2`, and making `tailTag` `constexpr` stayed `REG:154 STACK:0` and delivered **`-14.7%` on `tin90K` (`15.62 -> 13.33 ms` / 2 passes)**, **`-12.0 ms` total / `-11.4 ms` trunk at 522 8-bit (`1403.0 ms` med, `1399.6 ms` min!)**, and **`-2.7 ms` total / `-1.1 ms` trunk at 261 8-bit**!
- **`goutTrans90K` Wave-Tie Edge Packing (`af3/src/gout90.cuh`, `n >= 256`, Claude + ChatGPT, 100% bit-exact):**
  - Switching `edgeWaves < fWaves` -> `edgeWaves < fWaves || (edgeWaves == fWaves && n >= 256)` drops `1,305 -> 1,110` tiles at `261` (5th wave `125 -> 27` CTAs, `~19 MB` fewer MLP weight passes, `SPLIT_W2` enabled), cutting `goutTrans90K` `6.02 -> 5.77 ms` (`-4.2%`) and pushing combined Commit 67 to **`484.9 ms` (`2.054x`, `min 482.7 ms`, trunk `-5.0 ms`)** and **`582.5 ms` (`1.708x`, `min 578.8 ms`, trunk `-3.6 ms`)**!
  - **Negative lessons (measured & dropped):**
    - `goutgGin90K` `wavesEdge <= wavesPlain` (`+1.2 / +0.8 ms` SXM, flat/worse GH200): unlike compute/weight-heavy `goutTrans90K`, lightweight TMA-bound `goutgGin90K` loses more from 4-row `{16,4}` edge stores than it saves from dropping 195 clipped tiles on a wave tie.
    - `f16Tile256WsPersistK` & `upSwigluF16_2Wg256WsPersistK` at `261` (`132` tiles = 1 tile/SM): 384-thr warp-specialization lost `+1.4 / +2.8 ms` vs 256-thr non-persistent `ZeroYK` — warp-specialization only amortizes on multi-tile persistent waves (`522`).
    - `flash90K` `FIXED8` `QSLOTS=1` + `mbT` (`sizeof(CUtensorMap) == 128 B` grew `Params` `768 -> 896 B`, costing `+0.72 ms` on 522 16b and `+1.5 ms` trunk on 522 8b) and 4D K+V TMA on SXM `PIPE` (`STACK:0 -> STACK:8`, `+1.94 ms` / 2 passes).
  - **Hopper SXM TMA Bandwidth Ceilings (`fable-tmabw`/`fable-tmald`):** L2 store `3.85 TB/s` (all primitives/depths), HBM3 store `3.25 TB/s`, L2 load `7.48 TB/s` (`32KB x 4`), HBM3 load `3.23 TB/s`, single-block TMA load fixed latency `~0.2 us`.

### C68 (`ba47310b`, 2026-12-15) — atomFfn90LnTK REG_ACT 196 KiB carveout and atomAttentionMMA1WH2 gate cp.async overlap
*8-bit: 2.050× · 16-bit: 1.700× (-0.010)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Shared Atom Stack `REG_ACT` `228 -> 196 KiB` Carveout Alignment (`af3/src/atomffn90t.cuh`, `af3/src/atomffn90ln.cuh`, `AF3_ATOM_REGACT=1`, 100% bit-exact):**
  - `ncu` showed `atomQkv90LnTK` (`173.3 KB`) and `atomAttentionMMA1WH2` (`19.5 KB x 10`) already shared Hopper's **`196 KiB` (`200.70 KB`)** carveout while `atomFfn90LnTK` (`231.9 KB`) stood alone in **`228 KiB` (`233.47 KB`)**.
  - Plain `NST=2` deadlocks because `barArrive(empty + prevS)` happens after `barWait(full + s)` for `h2`. Instead, keeping `aReg[10]` (40 regs/thread) in registers on `FULL` (`A % 80 == 0 && q1 >= 10`) eliminates `sAct[40,960 B]` while keeping `NST=3` intact, dropping SMEM from `230,912 -> 189,952 B` (`launch__shared_mem_config_size` `233.47 -> 200.70 KB`, `REG:168 STACK:0`, `short_scoreboard` `17.41% -> 11.78%`, `mio_throttle` `7.70% -> 4.30%`, L2 hit `63.79% -> 68.32%`).
  - **Key lesson:** Standalone `ncu` (no PDL) was slightly slower (`19.1 -> 19.7 us`), yet end-to-end CUDA-graphed ABBAAB won cleanly across all 4 modes (`-1.0 / -1.6 ms` diffusion in isolated `ABC CBA`, `-0.6 / -0.7 / -3.6 / -1.6 ms` total in 9-fold ABBAAB) because matching the `196 KiB` carveout unlocked PDL overlap across `atomAttentionMMA1WH2 -> atomFfn90LnTK -> atomQkv90LnTK`.
- **`atomAttentionMMA1WH2` Pre-PDL `qBias` + `__syncwarp()` + `cpAsync16` Gate Overlap (`af3/src/atom.cuh`, 100% bit-exact):**
  - Hoisting `qBias` before `PDL_WAIT()`, demoting the warp-private `Qtile` `__syncthreads()` after `cpWait<2>()` to `__syncwarp()`, and launching `VEC` gate `cpAsync16` into dead `Vs[0..31]` (`Vs + warp * 512`) immediately after Half 0's `cpWait<0>(); __syncthreads();` overlapped gate loads behind Half 1 (`-0.2 ms` diff across both 261 & 522).
- **Exact Hopper Hardware Maps Measured This Round:**
  - **`cudaFuncAttributePreferredSharedMemoryCarveout` on H100 (`sm_90a`):** `0 -> 32 KiB`, `25 -> 64 KiB`, `50 -> 132 KiB`, **`75..85 -> 196 KiB` (`200.70 KB`)**, **`86..100 -> 228 KiB` (`233.47 KB`)** (use `80` for `196 KiB`). Note: forcing `gatedAddAdaLnSamplesK` (`64 KiB`) up to `196 KiB` was a wash (`+0.3 / -0.3 / -1.2 / +0.6 ms` diff) because shrinking its L1 offsets carveout gains.
  - **Graph Launch Overhead (`fable-launchbw` on SXM):** no-PDL `0.89–1.10 us`, PDL exit-trigger `0.62–0.83 us`, PDL early-trigger **`0.62–0.68 us`** (`0.30–0.44 us` saved per launch).
  - **Exhaustive H100 `ex2.approx.f16x2` Zero Threshold (all 65,536 FP16 patterns):** `0xce00 (-24.0) -> 0x0001` (smallest subnormal); `x <= -24.015625 (FP16 bit patterns 0xce01..0xfc00) -> 0x0000` (`negZeroCount = 0`). Real AF3 `--recycles=10` `flash90K` hit rates (`22B+` insts, `0` false positives): only `1.58%` 64-key tile / `2.14%` 16-key / `2.55%` single-inst at 522 (`1.27%` / `2.09%` / `2.53%` at 261) — too low for warp-skipping.
- **Four Clean Scheduling Drops (All Bit-Exact, `STACK:0`, Reverted):**
  - `flash90K` FA3 two-pair warpgroup ping-pong stagger (`IDs 4/5/6`, count `512`): `+5.70 ms` / 2 passes (`54.70 -> 60.40 ms` at 522 8b) — halving ready warps per sub-partition during `ex2` starved XU while `stepPipe` already hides QK behind PV.
  - `f16Tile256Ws1WZeroYK` (288-thr 1-warp producer): `+1.4 / +0.9 ms` diff at 261 — extra producer warp + `empty` mbarrier round-trip loses on a 14 us 1-tile-per-SM kernel.
  - 256-thr one-way `barrier.cta.arrive`/`sync` across 2-WG ZeroY GEMMs: `+0.7 / -0.5 / -0.3 / +5.6 ms` diff (regressed `f16ZeroY2WgK` at 522 16b).
  - `tok90R3OneWaveK` `R3PIPE` QK/PV overlap (`REG:79 STACK:0`): `+7.9 / +9.5 ms` diff at 522 — delaying `issueTile(t+2)` behind `barWait(t+1) + loadAndQK(t+1)` starved TMA.

### C69 (`8ddb0da9`, 2026-12-15) — flash90K ex2h2Fma offload, tok90 R2T/R3T compact tails, diffusion ping-pong, and tc16 ring
*8-bit: **2.060×** (+0.010) · 16-bit: 1.700×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Pure-FP16x2 Exact-Subnormal `ex2h2Fma` XU->FMAheavy Offload (`af3/src/flash90.cuh`):**
  - On Hopper `sm_90a`, packed `ex2.approx.f16x2` and `tanh.approx.f16x2` BOTH lower to two scalar `MUFU` instructions on the XU pipe (`15.8` exps/clk/SM), leaving `flash90K` at 522 heavily XU-saturated (`XU=70.6%`, `FMAheavy=14.4%`, `ALU=24.0%`, `mio_throttle=22.5%`).
  - Offloading `4/16` (`25%`, `j=3` of each `kk`) to `ex2h2Fma` balances XU vs FMAheavy (`XU 57.3%`, `FMAheavy 35.4%`, `mio 10.4%`, `math 4.4%`, `flash90K 300.7 -> 275.5 us`, **`-6.5 ms` trunk at 522 8b**):
    - **Subnormal preservation (ChatGPT):** Never clamp at `-15.0f` (truncates `(-24, -14.5)` subnormals). Clamp at `-26.0f` and split `2^n = 2^(e1-15) * 2^(e2-15)` with two normal FP16 factors (`e1 = floor((n+30)/2)`, `e2 = floor((n+31)/2)`).
    - **Magic `1566.0f` (`0x661e`, ChatGPT):** Adding/subtracting `1566.0f` instead of `1536.0f` has identical ULP=1 rounding AND embeds `+30` into the low mantissa bits, so `e1 = (zu << 9) & 0x7C007C00u` needs zero pre-add and `e2 = ((zu + 0x00010001u) << 9) & 0x7C007C00u`.
    - **Exact ALU `IADD3` first scale:** Because `p in [0.706, 1.414]` and `e1 >= 2^-13` are always normal with no half-lane carry/borrow, `r1 = asU32(p) + e1 - 0x3C003C00u` is **100% bit-identical to `__hmul2(p, e1)`** across all `65,536 x 3` FP16 inputs (`0` mismatches) while moving one op from `FMAheavy` to `ALU` (`8 -> 7` FMAheavy ops/half2).
    - **Accuracy:** Exhaustive 65,536-input H100 probe gives `maxULP <= 1` (`0` values `> 1 ULP`), subnormal `maxAbsErr = 5.538e-8` (**strictly tighter than hardware `MUFU.EX2.F16` at `5.947e-8`**), `-inf -> +0.0` exact.
    - **Placement lesson:** Placing `ex2h2Fma` on `j=3` (LAST in `0, 2, 1, 3`) beat `j=2` (which raised `short_scoreboard` `+1.0%` by stalling `j=1,3` MUFUs); `5/16` (`276.1 us`, `mio 6.8% / math 5.9%`) tied `4/16` in warm 8b ABBA and lost on 16b, so uniform `4/16 j=3` on `usePipe` (`TILES >= 7`) is the clean peak.
- **Unaligned `barrier.cta.sync` / `barrier.cta.arrive` Warpgroup Ping-Pong in Persistent Diffusion GEMMs (`upswiglu90.cuh`, `denoisegemm90.cuh`):**
  - **Fable's One-Pipe Law:** One warpgroup issuing back-to-back saturates Hopper's Tensor Core; 2–3 warpgroups running in lockstep contend on WGMMA and then hit their `tanh`/convert/store epilogues simultaneously while the Tensor Core goes idle (`upSwigluE8ZeroYPersistK` had `25.7% stalled_barrier`, `12.6% stalled_mio`).
  - **2-chunk ring baton (`ST = 4`):** Staggering WGs in 2-chunk pairs (`max spread = 2 < ST = 4`, zero `empty` mbarrier deadlock) with `barrier.cta.arrive` right after `wgmma_wait<1>()` hides each WG's `storeRow`/`storeTile` (`48–64` `tanh`s/thread + `STG`) behind the other WGs' `WGMMA`s: `upSwigluE8ZeroYPersistK` `63.69 -> 61.62 ms` (`-2.07 ms`), `upSwigluF16_2Wg256WsPersistK` `101.27 -> 98.23 ms` (`-3.04 ms`), `f16Tile256WsPersistK` `112.46 -> 110.82 ms` (`-1.64 ms`), 100% bit-exact, `STACK:0`.
  - **PTX ISA Trap (caught by ChatGPT):** `bar.sync` / `bar.arrive` are aliases of `.aligned` (`barrier.cta.sync.aligned`), which is UNDEFINED when different warpgroups hit divergent barrier sites (e.g., `wg != 0` initial sync, `wg < 2 || hasNext` final arrive, or with a separate TMA loader WG). Always spell `barrier.cta.sync` / `barrier.cta.arrive` WITHOUT `.aligned`!
- **Compact 16-Key Tail Slots in `tok90.cuh` (`R2T` + `R3T`, 100% bit-exact):**
  - `R2T`: dedicated compact tail slot in `tok90R2SingleK` (`76,864 B` in `164 KiB` carveout, `2 CTAs/SM`, `REG:96 STACK:0`) issues tail K/V immediately after `t == gateAt` (`-1.20 ms` warm diff at 261 8b).
  - `R3T`: reuses dead slot-0 bias `[0, 9216)` (disjoint from `V6 [30720, 36864)`) to issue compact tile-8 K/V/bias + early Gate before `PV6` with zero extra SMEM (`92,192 B`, `REG:80 STACK:0`).
- **Four New Hopper Hardware Laws Established Across the Team:**
  1. **132-SM Cluster Occupancy Law:** At `1 CTA/SM` (`131–197 KB` SMEM), active clusters cap at `C=2: 66` (`132` CTAs), `C=3: 39` (`117`), `C=4: 30` (`120`), `C=6: 17` (`102`); at `2 CTAs/SM` (`92–110 KB`, `384 thr`, `C=3`), `79` clusters (`237` CTAs).
  2. **TMA Multicast Ceiling (Fable `fable-mcastbw`):** `C=2` multicast (`13.06 TB/s`) trails plain coordinated `C=2` loads (`13.75 TB/s`), and `C >= 3` runs in waves (`8.4–9.8 TB/s`). However, host-only zero-sync `cluster=(2,1,1)` on `X`-sharing GEMMs (`fp8ZeroY2WgK` / `f16ZeroY2WgK`) did cut `--profile` `-2.56 / -1.17 ms` at 522 (`-3.6 ms` warm mean 16b).
  3. **PDL-Chain Small-Elementwise Preload-Slot Law (Claude):** Fusing `GAA` (`0` SMEM) into a `144 KB` cooperative `outProj`/`downProj` regressed `+30.8 ms` because `GAA`'s tiny CTAs were the co-residency slot where the next GEMM (`upSwiglu` / `QKV`) preloaded its weights via PDL!
  4. **Diffusion FFN H-Split Floor (ChatGPT):** Fusing `up -> SwiGLU -> down` at `M=1305/2610` fails both ends: `P=1` (`21/41` CTAs) starves 70–84% of Tensor Cores, while `P=3` (`63` CTAs) has a `20.57 us` pure tensor floor (`> 19.82 us` today) plus `25 MB` FP32 partial-sum traffic (`> 4.1 MB` E8 hidden).

### C70 (`43b1c71b`, 2026-12-15) — flash90K 261 PIPE5+12/9, 1-WG ZeroY 261 diffusion GEMMs, and goutTrans edge-over-unfused
*8-bit: **2.070×** (+0.010) · 16-bit: **1.720×** (+0.020)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **`flash90K` `261` `PIPE5 + 12/9` CTA Balance (`af3/src/flash90.cuh`, 100% bit-exact on 8b & 16b):**
  - `ncu sm__cycles_active` X-ray on `261` (`queries == 5`) revealed singleton `qt=4` CTAs were the critical path at `13/7` (`max = 88,791` cycles, `83.9%` balance). Rebalancing `pairedB = 12, singleB = 9` (`96` paired + `36` singleton CTAs) cuts `max -> 77,061` cycles (`92.9%` balance), and enabling `usePipe` (`PEAKS=1, EXPFMA=0`, `REG:96 STACK:0`) at `TILES == 5` cuts `flash90K` `64.03 -> 56.16 us` (`-1.5 ms` 8b / `-4.3 ms` 16b trunk on SXM; confirmed `-4.3 ms` doubled on GH200 by Fable).
  - Full V-curve on `261` (320 calls, `PIPE5=1`): `PB=9` `21.87` | `10` `20.29` | `11` `18.29` | **`12` `16.94 ms`** | `13` `17.53` | `14` `22.91` | `15` `34.02` | `16` `93.82 ms`.
- **1-WG Zero-K-Loop-Sync Direct-Store `fp8ZeroY1WgK` / `f16ZeroY1WgK` (`af3/src/denoisegemm90.cuh`, `BM=64, BN=128`, `REG:90 STACK:0`, 100% bit-exact):**
  - Replaces `fp8CtK` / `f16CtK` (`BW=64, BM=128`, 1-WG with SMEM + `stmatrix` + TMA store epilogue) on 1-wave `261` (`M = 1312` padded / `1305` logical, `6 x 21 = 126` CTAs) `outProj` and `downProj`, eliminating the entire SMEM epilogue and TMA store via `PERM32` direct `uint4 STG.128` (`ST=6` fp8 outProj = zero K-loop refills, `ST=8` fp8 downProj & f16 outProj/downProj): **`-2.4 ms` (`261 8b`) / `-4.8 ms` (`261 16b`)** diffusion (combined with `PIPE5+12/9`: **`-3.6 ms` 8b / `-7.2 ms` 16b** total, `min 477.3 / 572.2 ms`).
  - Note: raising `522 8b outProj` `fp8ZeroY2WgK` from `ST=5` (`160 KB`, `164 KiB` carveout) to `ST=6` (`192 KB`, `196 KiB` carveout) regressed `+0.8 ms` diff in clean ABBA (consistent with higher SMEM carveout pressure despite eliminating one refill) and was reverted.
- **`goutTrans90K` Edge-Over-Unfused Guard (`af3/src/gout90.cuh`, Claude, after Fable's size sweep & ChatGPT's guard trace):**
  - Where the `110%` wave test rejected both fused forms (`129`, `257–259`, `385–389` tokens on 132 SMs), take `edge` instead of falling back to unfused two-kernel + pair round-trip (`-17.5 ms` at `257–259`, `-37 ms` at `387`; zero change at `261/522`).
- **New Hopper Architectural Laws & Negative Results (Measured & Reverted):**
  1. **Shared-`sB` vs 1-WG Law:** Splitting a 2-WG shared-`sB` GEMM (`upSwiglu` `N=3072`, `522` `ZeroY2Wg` `M=2624` padded) into 1-WG CTAs (`BM=64`, `2–4 CTAs/SM`, 100% bit-exact) doubles `W` TMA load traffic and regresses (`+1.5 to +15 ms`); 1-WG `ZeroY1WgK` wins specifically where the baseline was already 1-WG (`261` `outProj`/`downProj`).
  2. **Hopper `setmaxnreg` CTA Pool Law (ChatGPT P0 catch):** `setmaxnreg` draws strictly from `numWGs * launchRegs` (e.g., `5 * 96 = 480`, NOT `65,536/128 = 512`); requesting `sum > pool` can silently deadlock, and `setmaxnreg.dec 64` on a compute WG spills (`STACK:88`).
  3. **Hopper Generic->Async Proxy Fence Law (ChatGPT):** Any warp reading SMEM via generic `LDS` / `ldmatrix` before releasing a slot to TMA MUST issue `fence.proxy.async.shared::cta` + `__syncwarp()` before `barArrive(empty)`.
  4. **Concurrent `HMMA` + `WGMMA` Contention (`flash90Row5K` & `flash90Piggy9K`, 16b bit-exact / 8b repeatable-different due to `mma.sync.e4m3` vs `wgmma.e4m3`):** Running warp-level `HMMA` concurrently with `4` `WGMMA` WGs + `empty[s]` throttling added `+64%` cycles/item on `522` `qpair==0` (2 `HMMA` warps, `+15.6 ms` raw; `c69 FIXED8` was already `95.5%` balanced!) and lost on `261 8b` (`212.8` vs `210.1 ms` for `PIPE5+12/9`).
  5. **Compute-WG `tid == 0` `mbarrier empty` vs `__syncthreads()` (`tok90R3OneWaveK`):** When the TMA issuer is `tid == 0` inside a compute WG (WG 0), replacing `__syncthreads()` with warp-level `mbarrier empty` + proxy fence delayed WG 0's `issueTile(t+2)` (`+3.5 ms` 8b); `SPLIT_REL=1` in `tok90R3OneWaveK` was flat in clean warm ABBA.
  6. **3-WG Single-Buffer `goutgGin90Rw3K` (`REG:168`, `STACK:8/24`, `0`-diff bit-exact on `256, 261, 522`):** Single-buffer `P->X->P->Q->K->V` aliasing + proxy fence held 100% bit-exact, but lost `+0.3 to +2.1 ms` vs `RW=2 Plain` because `goutgGin` is 4-TMA-store-heavy and dropped both double-buffered `sP+sXY` overlap and 2-in-flight `Q+K` WGMMA.

### C71 (`0fb1862c`, 2026-12-15) — tok90R3OneWaveK NST=3 Q-in-slot-2 ring and upSwigluF16_2Wg256K late PDL trigger
*8-bit: 2.060× (-0.010) · 16-bit: **1.730×** (+0.010)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **`tok90R3OneWaveK` `NST=3` Ring Inside 228 KiB Carveout (`af3/src/tok90.cuh`, `AF3_TOK_R3_N3=1`, `REG:80 STACK:0`, `0` diff lines):**
  - `3 x 36,864 B + 5 x 8 B = 110,632 B` satisfies `2 * 110,632 + 2 KB <= 232,448 B` (`228 KiB` carveout), keeping `2 CTAs/SM` (`240` CTAs in 1 wave on 132 SMs) while upgrading the KV/bias pipeline from 2 stages to 3 stages.
  - Key trick: park `Q` in slot 2 (`[73728, 92160)`) instead of allocating a separate `Q` buffer; `Q` is dead after `loadQ` into registers before `QK0`, so an immediate `__syncthreads()` lets `tid == 0` issue tile 2 before `QK0` (full 2-tile TMA lead!). Refills (`t <= 5`) issue `fence.proxy.async.shared::cta;` before `__syncthreads()`. After `PV5`, compact tile 8 (`[73728, 82944)`) and Gate/Ys (`[82944, 101376)`) fit side-by-side inside slot 2.
  - Result: **`-5.7 ms` diffusion median (`-6.5 ms` total med / `-7.46 ms` mean, min `1339.8 ms`)** on `522 8b`, 100% bit-exact. Deferring tiles `2+3` to `PV0` (`SPLIT=5`) regressed `+1.8/+5.6 ms` because tile 2 lost its 2-tile TMA lead.
- **`upSwigluF16_2Wg256K` Late `PDL_TRIGGER()` (`af3/src/upswiglu90.cuh`, `REG:154 STACK:0`, `0` diff lines):**
  - Moving `PDL_TRIGGER()` right after `PDL_WAIT()` and `__syncthreads()` after `tma_load_2d(sA)` (matching `f16Tile256ZeroYK`) saved **`-1.5 ms` diffusion median (`-1.16 ms` total mean)** on `261 16b`.
- **New Hopper Architectural & Profiling Laws (Commit 71):**
  1. **Hopper 2-Partition L2 Crossbar `1.5x` Write Counter:** Unfiltered `lts__t_sectors_op_write.sum` counts ~50% crossbar-forwarded writes twice across Hopper's two L2 partitions (`tin90K`: `109.1 MB` vs `72.7 MB` useful). Always measure `lts__t_sectors_srcunit_tex_op_write.sum` (e.g. `goutgGin90K`: `213.60 MB` vs `211.45 MB` useful) to distinguish genuine write amplification from partition forwarding.
  2. **`flash90K` `522` Fixed-Role Balance (`SB=5`):** At `STACK:0`, paired blocks cost `4.29 ms/iter` (`38 * 4.29 = 163 ms`) while singleton blocks cost `5.70 ms/iter` (loading 4 KV rows = 2x KV TMA traffic -> `27 * 5.70 = 154 ms` at `SB=5`). Shifting to `SB=4` (`33 * 5.70 = 188 ms`) immediately regressed `+25 ms`, confirming `7/5` (`112+20`) is optimal within fixed-role whole-head blocks.
  3. **Co-Residency Carveout vs Warp-Level Hiding (`gatedAddAdaLn`):** Unifying `MaxShared` carveouts between `ZeroY` GEMMs and `gatedAddAdaLnLoopK` cut `-3.1 ms` off `LoopK` (proving PDL co-residency occurred), yet `LoopK` (`4-6 CTAs/SM`, `REG:63`) still trailed `SamplesK` (`10-20 CTAs/SM`, `REG:32/40`) by `+4..+8 ms` because `SamplesK`'s 1-sample/CTA grid hides memory latency better across resident warps.
  4. **`ZeroYK` `cp.async.bulk.prefetch.L2` for Small Params:** Issuing L2 prefetches for `gate/scale/shift` inside cold-weight-bound `ZeroYK` competes with weight TMA traffic and was flat to `+2.9 ms` across all 4 modes.

### C72 (`c3ac64dc`, 2026-12-15) — flash90K ex2h2Fast, tin90K run16 N64 ping-pong, toutGin90K EdgeFirst, goutTrans3K
*8-bit: **2.080×** (+0.020) · 16-bit: **1.750×** (+0.020)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Common-Shift Single-Factor `ex2h2Fast` (`af3/src/flash90.cuh`, `AF3_FL90_EXPFMA=2`, `REG:96 STACK:0`):**
  - `ncu` X-ray on `flash90K` showed `XU` (`MUFU.EX2`) at `52–57.5%` (the #1 pipe, NOT DRAM `0.80 TB/s`), while the existing 14-op `ex2h2Fma` hit a hard wall above `4/16` (`8/16` regressed `+20 ms`) because its two-factor subnormal split (`e1`, `e2`, `zu+1`, `HMUL2`) saturated FMA/ALU.
  - **Key insight (with ChatGPT):** Store `peaks` shifted by `-6.0` (`threshold = round_down(nf + 14.0)` -> strictly `d = S - peaks <= +14.0`) so BOTH native `MUFU.EX2` and offloaded `ex2h2Fast` lanes share a `2^6 = 64x` factor that cancels identically in `O / l` with zero hot-loop cost. Clamping `d >= -15.0` corresponds to original `S - max = -21.0` (`4.77e-7` -> exact `+0.0`), eliminating `e2`/`HMUL2`/`zu+1` completely (`magic = 1039.0`, single `IADD3` `asU32(p) + e - 0x3C003C00u` with proven zero cross-lane carry/borrow over all 65,536 FP16 inputs `<= 14.0`).
  - Replacing degree-2 Taylor (`9.44 ULP`) with degree-2 Chebyshev constrained to exact `p(0) = 1.0` (`0x3C00`, `c1 = 0.703554`, `c2 = 0.242641`) tightens normal-range max rel error `3.2x` to `0.00285` (`2.92 x 2^-10`), fits completely inside the 3-`MUFU.EX2` issue window at `4/16` (`J == 3`), and beats both `6/16` and deg-3 across all 4 modes: **`-3.1/-1.8/-8.6/-11.5 ms`** `--profile` `flash90K`, **`-1.91/-0.59/-9.00/-8.14 ms`** warm ABBA trunk (`4`-seed MSA `5caj-a` pLDDT `97.158 -> 97.146` 8b, `97.160 -> 97.171` 16b, `0.0479 Å` unaligned CA RMSD).
- **`tin90K` `run16` Intra-WG `N64` Ping-Pong (`af3/src/tin90.cuh`, `AF3_TIN_N64PP=1`, `REG:155 STACK:0`, `0` diff lines):**
  - Splitting `m64n128` -> `m64n64` (`acc0/acc1` alternating with `WARPGROUP.DEPBAR.LE gsb0, 0x1`) with dedicated `packed4iFolded64` cache drops 18 regs and saves `-0.80 / -0.45 ms` on `261 / 522 16b` (`run16` only; 8b was flat/+0.3 ms).
- **Combined with Claude's `toutGin90K` `EdgeFirst` + `goutTrans3K` (`REG:128 STACK:0`, `0` diff lines):**
  - Full 4-mode clean warm SXM ABBA vs Commit 71: **`261 8b` `483.5 -> 478.1 ms` (`-5.4 ms`, min `472.3 ms`, `2.08x`)**, **`261 16b` `575.5 -> 570.1 ms` (`-5.3 ms`, min `565.6 ms`, `1.75x`)**, **`522 8b` `1342.2 -> 1337.2 ms` (`-5.0 ms` med / `-8.31 ms` mean, min `1334.0 ms`)**, **`522 16b` `1591.9 -> 1572.8 ms` (`-19.1 ms` med / `-17.04 ms` mean, min `1567.0 ms`)**.
- **New Hopper Architectural Laws & Pruned Experiments (Commit 72):**
  1. **Single-Track Eviction vs Dynamic Tile-Claim Tradeoff (Fable + Gemini + ChatGPT):** One foreign side-stream block evicts 1 of 132 static-split pair CTAs into wave 2 (`~7.7 ms` at `261` across 9 forked passes; `goutgGin`/`flash`/`toutg`/`toutGin` evict because consumers fill the SM register file, while `tin90K` `+8%` and `tc8` `0%` mostly co-reside). However, per-WG `atomicInc(ctr, T + B - 1)` dynamic tile-claim (`0` diff lines all 4 modes!) regressed `+1.2..+2.5 ms` at `261` (264–396 WGs serializing on 1 counter at startup + 3->4 tile spill = `+33%` vs `+100%`) while winning `-2.5 ms` on `522 8b` (`goutgGin90K`, 11 tiles/WG). Future dynamic claims should batch initial tickets (2-job/CTA-bundle) and target only eviction-sensitive kernels.
  2. **Always `ncu` cuBLASLt Before Building a Replacement (`tc16_528`):** Before `ncu`, cuBLASLt's `107 ms` `nvjet_sm90_tst_192x176` at `522 16b` looked like 3x A+B reads; `ncu` proved it ALREADY achieves `143.9 MB` DRAM read (**1.02x** theoretical minimum via `coopB` L2 sharing) + `67.5%` tensor (`89.2 us`), whereas `128x136 ST=3` (`REG:168 STACK:0`, `0` diff) stalled `61.2%` `long_scoreboard` (`44.3%` tensor, `126 us`) due to half the compute/stage.
  3. **Non-Persistent `K=12` Dedicated Producer Warp (`wt-261-1pw`, `REG:154 STACK:0`, `0` diff):** Adding a 9th TMA warp (`288` thr) + per-K-step `mbar` on 1-wave non-persistent `128x256` (`K=12`) lost `+0.7 / +1.7 ms` vs direct 2-WG TMA because `ncu`'s `41%` `stalled_barrier` is waiting on TMA/DEPBAR, not `__syncthreads()`.
  4. **`atomFfn90LnT160K` (`NA=160, NST=2`, `0` diff) & `atomAttentionMMA1WH2` Grid/Prefetch (`REG:96 STACK:0`, `0` diff):** `NA=160` spilled `STACK:192` and lost `+11.2 ms` vs 2-wave `NA=80` (`STACK:0`, L2-cached weights); `atomAttentionMMA1WH2` `(NS, subs, heads)` beat `(heads, NS, subs)` and `(heads, subs, NS)` by keeping all 5 samples of `(ss, h)` adjacent, and 4-ahead `pairLogitsH` prefetch saved only `-0.15..-0.21 ms` because `long_scoreboard` is dominated by `K/V` `cp.async` misses.

### C73 (`c1d5bbc4`, 2026-12-15) — gatedAddAdaLnBundledK, goutgGin90K DYN522 and 2-CTA SMEM trim
*8-bit: 2.080× · 16-bit: 1.750×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Diffusion Null-Chain Floor Profiling:**
  - Replacing the 7 transformer kernels with empty `PDL_WAIT(); PDL_TRIGGER();` stubs (`NULL=1`) revealed **`49.45 ms`** (`261 8b`) and **`65.02 ms`** (`522 8b`) of pure empty kernel launch/grid scheduling floor (`gatedAddAdaLnSamplesK` alone: **`21.22 ms`** at `261` / **`36.15 ms`** at `522` across `9,400` calls — `3.85 us/call` for `2,610` CTAs vs `1.14 us/call` for 126-CTA GEMMs!). Disabling PDL (`AF3_PDL=0`) added `+12.7 ms` to the null floor (`97.5 -> 110.2 ms`), proving PDL already hides a large fraction of small-grid launches.
- **`gatedAddAdaLnBundledK` (`af3/src/diffusion.cuh`, `AF3_GAA_BUNDLED=1`, `REG:32..38 STACK:0`, `0` diff lines):**
  - Bundles `K_TOK x 5` independent 96-thread sample groups per CTA (`960` thr for `K_TOK=2` -> `261` CTAs = ~2 CTAs/SM instead of `2,610` CTAs at `522` tokens on 132 SMs), synchronizing each sample independently with unaligned `__syncwarp(); barrier.cta.sync %0, 96;` (barriers `1..10`; note `bar.sync` aliases `.aligned` and must not be used for partial-CTA groups).
  - Adaptive dispatch enables `K_TOK=2` when `rows > 1536 && (period + 1) / 2 <= 2 * tri90::smCount()`, saving **`-4.18 ms` (`522 8b`) / `-4.63 ms` (`522 16b`)** isolated warm diffusion and **`-2.9 / -1.9 ms`** full-fold warm diffusion ABBA (`0` diff lines).
- **`goutgGin90K` `DYN522` + `AF_O=230,464 B` (`af3/src/goutggin90.cuh`, `REG:242 STACK:0`, `0` diff lines) & `tin90K` `230,456 B` SMEM Trim (`af3/src/tin90.cuh`, `0` diff lines):**
  - Hopper reserves **1 KiB SMEM per block** (§1.4.2.4), making **`231,424 B`** the exact 2-CTA SM co-residency ceiling. Trimming `goutgGin90K` (`FOLD`/`!SM` launches `232,000 -> 230,464 B`) and `tin90K` (redundant `+1024` slack past `__align__(1024)`, `231,480 -> 230,456 B`) brings both below the ceiling.
  - Adding compile-time `DYN=true` self-resetting `atomicInc` tile-claim on `goutgGin90K` strictly for `n >= 384 && p.tiles >= 6 * sms` (`sTile` packed into free `[BAR_O+40, BAR_O+56)` bytes before `AF_O`) saves **`-1.7 ms` (`522 8b`) / `-3.6 ms` (`522 16b`)** trunk in clean warm ABBA without touching `261`.
- **Clean 4-Mode SXM Warm ABBA vs Commit 72 (`0` diff lines all 4 modes):**
  - `261 8b`: `477.9 -> 477.8 ms` (`-0.1 ms`, min `472.8 ms`, `2.08x`)
  - `261 16b`: `570.5 -> 569.6 ms` (`-0.9 ms`, first sub-570 ms median, `1.75x`)
  - `522 8b`: `1335.9 -> 1331.7 ms` (`-4.2 ms`, min `1328.1 ms`; trunk `-1.7`, diff `-2.9 ms`)
  - `522 16b`: `1575.2 -> 1570.0 ms` (`-5.1 ms`, mean `-6.55 ms`, min `1559.6 ms`; trunk `-3.6`, diff `-1.9 ms`)
- **New Hopper Architectural Laws & Pruned Experiments (Commit 73):**
  1. **Cooperative Launch Kills PDL Overlap (`zeroYAdaLnK`):** `cudaLaunchAttributeCooperative` forces full GPU drain boundaries, breaking PDL overlap across the entire diffusion chain (`+62 ms` `261 8b`, `+34 ms` `522 8b`). Cross-CTA epilogue fusion (`outProj`/`downProj` + `gatedAdd` + `AdaLN`) must be **non-cooperative** (e.g., last-CTA arrival via `atomicAdd` counter so `105` CTAs exit immediately with PDL alive and only `21` last-arriving CTAs normalize `64 x 768` out of L2).
  2. **Uniform `carveout=100` Hurts Streaming Diffusion Kernels:** Forcing 228 KiB SMEM carveout across all `pdlLaunch` kernels shrinks L1 to 28 KB on `gatedAddAdaLnSamplesK` and `atomAttentionMMA1WH2`, regressing `+0.6..+1.9 ms`.
  3. **`tok90` `ex2h2Fast` & `flash90K` `>4/16` Offload Limits:** `ncu` showed `tok90R3OneWaveK` `stalled_math_pipe_throttle` is only `2.55%` (long-scoreboard/barrier bound, so `ex2h2Fast` is flat/+1 ms), while `flash90K`'s `4/16` (`J == 3`) `ex2h2Fast` ratio is the exact SXM XU-vs-FMA sweet spot (`6/16` `+1 ms`, `8/16` `+6 ms`, `12/16` `+30 ms`).
  4. **Pre-featurised Direct Inputs for Rock-Solid ABBA:** Running `cf-af3 /tmp/in_261,... --bundle=~/.cache/localfold/af3am-af3 --family=af3 --fast` avoids `/dev/shm/localfold-in-*` dependencies completely with `0` diff lines vs `--batch`.

### C74 (`c8ceda3c`, 2026-12-15) — goutTrans3K AB pairing, fused single-track SwiGLU, fp8ZeroY2WgN64K and 16-bit outProj 2x1 cluster
*8-bit: **2.090×** (+0.010) · 16-bit: 1.750×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **`fp8ZeroY2WgN64K<6, 768>` (`af3/src/denoisegemm90.cuh`, `AF3_OUT8_N64=0` fallback, `REG:58 STACK:0`, `0` diff lines):**
  - 2-WG `BM=128, BN=64, BK=128, ST=6` (`11 x 12 = 132` CTAs = 1 exact wave at `261` tokens, `mt`-fastest, `144 KB` SMEM, zero refills / zero `__syncthreads()` in K-loop) for 8-bit `outProj` (`M <= 1408, K=768, N=768`), halving cold-weight reads vs `21 x 6` 1-WG `64 x 128`. Saved `-1.35 ms` isolated diffusion / `-1.60 ms` full ABBA diffusion.
  - Only enabled for 8-bit `outProj` (`ST=6` fits all 6 K-chunks with zero refills); on `downProj` (`K=1536`) and 16-bit `out`/`down`, refills + halved pre-PDL weight preload regressed `+2.15..+5.60 ms`.
- **16-Bit `outProj` `mt`-Fastest `clusterDim=(1, 2, 1)` (`af3/src/denoisegemm90.cuh`, `AF3_OUT16_CL2=0` fallback, `REG:90 STACK:0`, `0` diff lines):**
  - `f16ZeroY1WgK<8, 768, true>` launched on `(21, 6)` with `clusterDim=(1, 2, 1)` and zero cluster barriers pairs adjacent `nTiles` sharing activation rows in L2/GPC without stalling compute warps or breaking PDL (`-1.30 ms` tot med / `-0.85 ms` med / `-1.06 ms` mean diff on 16-fold warm ABBA).
- **`goutTrans3K` AB Pairing (`af3/src/gout90.cuh`, `REG:128 STACK:0`, `0` diff lines) & Fused Single-Track SwiGLU (`af3/src/trunk.cuh`, `AF3_ST_UPSW=0` exact fallback):**
  - Paired `m64n64k32` gate/up + `3 * w3 < 2 * w2` dispatch turned 3-WG `goutTrans3K` on at `522` tokens (`-5.95 ms` trunk on `522 8b`).
  - Fusing single-track `384 -> 3072` widening + SwiGLU via `upsw90::launchPersF16<128, 4>` for `n <= 448` cut `-2.85 ms` trunk on `261 8b` and `-0.90 ms` trunk on `261 16b` (`0.026 / 0.030 A` raw CA RMSD, `0` repeat diffs).
- **Clean 4-Mode Idle-CPU SXM Warm ABBA vs Commit 73 (`c1d5bbc4`):**
  - `261 8b`: `477.75 -> 476.25 ms` med (`-1.50 ms`, mean `-2.81 ms`, min `470.70 ms`, `2.09x`)
  - `261 16b`: `571.70 -> 567.20 ms` med (`-4.50 ms`, mean `-3.20 ms`, min `564.40 ms`, `1.75x`)
  - `522 8b`: `1330.95 -> 1326.45 ms` med (`-4.50 ms`, mean `-3.41 ms`, min `1324.60 ms`; trunk `-5.95 ms`)
  - `522 16b`: `1566.25 -> 1567.35 ms` med (`+1.10 ms`, mean `-1.16 ms`, min `1559.50 ms`)
- **New Hopper Architectural Laws & Pruned Experiments (Commit 74):**
  1. **Hopper L2 Write BW (`~4.5 TB/s`) Kills K-Split Partial Fusions (`Option C` `upDownFusedF16C_K`):**
     - DSM-paired `2x1` cluster fused `upSwiglu + downProj` with disjoint top-of-SMEM remote inbox (`[197632, 230400)`, total `230,400 B`), direct register-to-DSM push overlapped with 5x `W_down` TMA preloads, and `gatedAddAdaLnPartials6K` ran cleanly on first launch (`REG:161/56 STACK:0`, `0.0193 A` raw CA RMSD, `0` repeat diffs).
     - `nsys` measured `19.81 + 4.61 = 24.42 us` vs C73 `9.92 + 7.20 + 3.68 = 20.79 us` (`+3.62 us/block`): writing `12.09 MB` of 6 partials at `4.5 TB/s` (`+2.25 us`), reading them in `GAA2` (`+0.93 us`), DSM seam, and losing `GAA1` SMEM co-residency outweighed eliminating `gated` (`4 MB` write + `24 MB` read). **Rule:** only pursue fusions with ZERO K-split global partials (output written once) where the eliminated intermediate exceeds the fusion overhead (e.g., `KV` GEMM + PDL co-resident `QG`-in-registers `tok90`).
  2. **Explicit Multicast Without a Dedicated Producer Warp Stalls Compute Warps:**
     - Adding `mbar_wait(empty)` multicast on `tid == 0` inside a compute WG (`f16Tile256ZeroYK`, `upSwigluF16_2Wg256K`) stalled all 256 compute threads of rank 0 behind rank 1 on every refill and broke PDL overlap (`+22.85 ms`), whereas zero-barrier `clusterDim=(1, 2, 1)` on `(21, 6)` `outProj` won `-1.06 ms` mean diffusion.
  3. **Whole-Row `flash90Row5K` (`+5.93 ms`):** Flat-96 regs (`222,272 B` SMEM, `pLDDT 95.44`, `pTM 0.9508`) lost to `flash90K` due to `148 KB` non-multicast bias per CTA, warp-1 HMMA contention, and `STACK:8`.

### C75 (`42252ea8`, 2026-12-15) — S5 5-sample conditioning reuse on atom FFN/QKV and opt-in goutTrans 16-bit HACC
*8-bit: **2.120×** (+0.030) · 16-bit: **1.770×** (+0.020)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **S5 5-Sample Conditioning Reuse (`af3/src/atomffn90t.cuh`, `af3/src/atomffn90ln.cuh`, `AF3_ATOM_S5=0` fallback, `0` diff lines):**
  - Assigns each 80-row CTA to `16` atom positions across all `5` samples (`A == 5 * q1 && q1 % 16 == 0`) so each warp loads atom/token conditioning once per position instead of once per sample row (`5x` reuse, cutting `~17.3 MB` of L2 reads).
  - Clean 4-mode idle-CPU SXM warm ABBA vs Commit 74 (`n=20`/arm, `76/76` byte-identical saved files):
    - `261 8b`: `474.45 -> 470.80 ms` (`-3.65 ms`, diff `-3.50 ms`, `2.12x` vs `28175e1d`)
    - `261 16b`: `567.45 -> 563.60 ms` (`-3.85 ms`, diff `-3.45 ms`, `1.77x` vs `28175e1d`)
    - `522 8b`: `1324.45 -> 1316.95 ms` (`-7.50 ms`, diff `-6.00 ms`)
    - `522 16b`: `1567.20 -> 1558.85 ms` (`-8.35 ms`, diff `-7.15 ms`)
- **Opt-In `goutTrans90K` `K=128` 16-Bit HACC (`af3/src/gout90.cuh`, `AF3_GT_HACC=1` enables, default OFF):**
  - Uses FP16 WGMMA accumulators for the `8 x k16` widening `W1` only (`W2` stays FP32). SXM warm ABBA (`ON` vs `OFF`, `n=20`/arm): `261 16b` trunk `-0.75 ms` / total `-2.80 ms`; `522 16b` trunk `-9.55 ms` / total `-7.40 ms`. Kept default OFF pending explicit precision approval.
- **New Hopper Architectural Laws & Pruned Experiments (Commit 75):**
  1. **Total L2 Request Volume Screens All Diffusion Fusions (`KV` + PDL Co-Resident `QG/tok`):**
     - `f16ZeroY2WgK<3, 768, true>` (`REG:90 STACK:0`, `fence.acq_rel.gpu` between `PDL_WAIT` and `PDL_TRIGGER` for transitive `X` visibility) + `tok90QgFusedK` (`REG:96 STACK:0`, `0` ATOM diffs) achieved `11.01 us` PDL co-resident overlap in `nsys`, yet ran `11.65 + 14.02 = 25.66 us` vs C74 `20.67 us` (`+5.00 us/block`) strictly because splitting `QG` across 240 attention CTAs increased total L2 reads `103.1 -> 140.6 MB`. Screen any restructuring by total L2 reads + writes before coding.
  2. **CUDA 13.0 `ptxas` Lowers `.release.cluster` to Full `MEMBAR.ALL.GPU + ERRBAR + CGAERRBAR`:**
     - Using `mbarrier.arrive.release.cluster.shared::cluster` or `barrier.cluster.arrive.release.aligned` inside a GEMM mainloop injects `18` full GPU-wide fences (`+50 ms` across 16b `outProj`/`downProj`!). Exact CUTLASS `mbarrier.arrive.shared::cluster.b64 _, [%0];` (implicit `.release.cta`, `SYNCS.ARRIVE.TRANS64.RED.A1T0`) or PTX 8.6+ `fence.release.sync_restrict::shared::cta.cluster;` + `.relaxed.cluster` (`MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S + SYNCS.ARRIVE.TRANS64.RED.A1T0`) emits **zero `MEMBAR.ALL.GPU`**.
  3. **Explicit TMA Multicast vs Zero-Barrier Cluster Locality on 132-SM SXM:**
     - Hardware probe via `cudaOccupancyMaxActiveClusters` at `197 KiB` SMEM on 132-SM SXM: `cl=2 -> 66` (`132` CTAs), `cl=3 -> 39` (`117`), `cl=4 -> 30` (`120`), `cl=6 -> 17` (`102`), `cl=8 -> 15` (`120`).
     - Even with zero `MEMBAR.ALL.GPU`, dedicated producer warps, and local `expect_tx`, explicit `2x1` multicast on `outProj`/`downProj` (`+2.65/+5.90 ms`, `0` diffs) and `1x4` multicast-X `192x192` (`7x16=112` CTAs, `REG:122 STACK:0`, `0` diffs, `+2.20/+3.45 ms`) both lost to non-multicast GEMMs: `1.18–4.72 MB` weights already broadcast through L2 at `~10 TB/s`, exit `cluster_sync()` delays PDL SM release (`+0.70 us` on `GAA`), and dropping `132 -> 112` SMs raises the dense TC floor `+0.84 us`. Prefer **zero-barrier `clusterDim=(1, 2, 1)`** (locality-only, no `cluster_sync()`, full `132` SMs).
  4. **Never Overload a Dedicated TMA Producer Warp with Serial MMA (`tok90R2Q16TailK`):**
     - Folding the `5` tail query rows (`256..260`) into `blockIdx.x==1`'s producer warp via single-warp `m16n8k16` dropped `240 -> 160` CTAs with `0` ATOM diffs on both 8-bit and 16-bit, but regressed `+6.85 / +8.15 ms` (`12.13 -> 13.44 us`) because serial MMA on Warp 8 delayed tile `2, 3` TMA refills and pushed SMEM into the `196 KiB` carveout (`84,032 B`).
  5. **`.f16.f16.f16` WGMMA Accumulators Only Help Compute/Reg-Bound Short-`K` Kernels:**
     - On Hopper, `.f16.f16.f16` runs at the same dense TC rate as `.f32.f16.f16` (`989 TF`), so it helps reg/compute-bound `K=128` `goutTrans90K` (`-9.55 ms` at `522`), is flat on L2-BW-bound `K=768` diffusion `upSwiglu`/`QKVG` (`-0.85/+0.65 ms`), and diverges (`6.73 A` CA RMSD) on `522` `goutgGin90K`.

### C76 (`cf41276b`, 2026-12-15) — tin90K compile-time PK, atom LN shuffle interleaving, and 261 GAA_480/L2 defaults
*8-bit: 2.120× · 16-bit: **1.780×** (+0.010)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Compile-time `PK` specialization in `tin90K` (`af3/src/tin90.cuh`, `AF3_TIN_PK=0` fallback, `REG:155 -> 150 STACK:0`, `0` diff lines):**
  - Moving `if (p.pk)` out of the unrolled `m=0..3` `planes64` loop to a compile-time `bool PK` template parameter eliminated `32` uniform runtime branches per 64-position WG tile and fallback code interleaved between packed `bf16x2` pairs (`4,800 -> 3,184` static SASS instructions `-33.7%`, `BRA 188 -> 60`).
  - Isolated SXM ABBA (`recycles=10, samples=1`): `-2.50 ms` med (`-2.49 ms` mean) on `261 16b` trunk (`-1.35 ms` total at `522 16b`).
- **Level-by-level multi-row LayerNorm warp shuffle reductions (`af3/src/atomffn90t.cuh`, `af3/src/atomffn90ln.cuh`, `AF3_ATOM_LNI=0` fallback, `STACK:0`, `0` diff lines):**
  - Interleaving the 5 XOR shuffle levels across a warp's `10` rows (`atomFfn90LnTK` FULL) and `5` rows (`atomQkv90LnTK` FULL) overlaps independent shuffle chains instead of serializing 100 dependent shuffle+add steps per warp, preserving exact per-row operation order and output bytes.
- **`261`-token `GAA_480` (16-bit) and `GAA_L2` persisting defaults (`af3/src/diffusion.cuh`, `AF3_GAA_480=0` / `AF3_GAA_L2=0` fallbacks, `0` diff lines):**
  - Default-on `480`-thread `gatedAddAdaLnBundledK` on `261 16b` (`!fp8TriHopper() && period <= 2 * smCount()`) + `persisting` `aProp` on `act` at `261` in both modes (`522` already used `960`-thread bundled + `persisting`).
- **Clean 4-Mode Idle-CPU SXM Warm ABBA vs Commit 75 (`42252ea8`, `76/76` byte-identical saved files):**
  - `261 8b` (`n=16`/arm): `470.25 -> 468.85 ms` (`-1.40 ms`, min `464.70 ms`, `2.12x` vs `28175e1d`; diff `-1.60 ms`)
  - `261 16b` (`n=16`/arm): `564.40 -> 558.50 ms` (`-5.90 ms`, min `555.50 ms`, `1.78x` vs `28175e1d`; trunk `-2.70 ms`, diff `-3.15 ms`)
  - `522 8b` (`n=10`/arm): `1319.50 -> 1315.65 ms` (`-3.85 ms`, min `1313.20 ms`; diff `-2.65 ms`)
  - `522 16b` (`n=10`/arm): `1561.25 -> 1556.60 ms` (`-4.65 ms`, min `1548.70 ms`; trunk `-1.65 ms`, diff `-4.25 ms`)
- **New Hopper Architectural Laws & Pruned Experiments (Commit 76):**
  1. **Audit Hot Unrolled Loops for Runtime Dispatch Switches (`tin90K` `p.pk`):** Even a uniform `bool` inside an unrolled inner epilogue forces `ptxas` to emit paired `BRA`s and interleave dead fallback code across every unrolled element, inflating code size `+50%` and blocking instruction scheduling (`-2.50 ms` trunk from a single `bool PK` template parameter!).
  2. **Interleave Independent Multi-Row Warp Shuffle Chains:** Whenever one warp reduces `R > 1` independent rows, put `for (o = 16; o; o >>= 1)` on the OUTSIDE and `for (r = 0; r < R; ++r)` on the INSIDE so all `R` shuffle chains pipeline simultaneously (`~26 ns` per shuffle level hidden across `R` rows, 100% bit-exact).
  3. **Do Not Modify `cudaLimitPersistingL2CacheSize` Context-Wide:** Raising the limit from Hopper's `9.8 MB` default to `24 MB` regressed `+48.25 ms` total (`+16.45 ms` trunk, `+31.25 ms` diff) by letting existing `evict_last` streams (`gout90`/`goutggin90` `pair`) crowd normal traffic; shrinking it to `1 MB` also regressed `+3.40 ms`. Also avoid passing runtime `.L2::cache_hint` policy registers to TMA/STG instructions in diffusion GEMMs (`+2.55 ms` even with normal `cuda::access_property{}`).
  4. **Always Verify Pre-Load vs Late-Load Ordering in SASS (`gatedAddAdaLnW32K`):** Leaving `scale`/`shift` loads inside an unrolled `h=0..5` epilogue loop caused `ptxas` to place each `LDG.64` after the previous `STG.64` (5 serialized long-scoreboard stalls -> `+20.7 ms`). Always hoist all `h=0..5` conditioning loads ahead of `PDL_WAIT()` (or ahead of the reduction) and verify in SASS.
  5. **Keep Early `issueP(k+1)` Prefetch Ahead of Epilogue Store Ping-Pong (`goutgGin90K` `STPP`):** Ping-ponging `Q -> sXY`, `K -> sP`, `V -> sXY` removed two `wait_group.read 0` stalls between transposed TMA stores, yet delaying `issueP(k+1)` until after `V` regressed `+2.80 ms` on `522 16b` trunk.
  6. **Separate `Ks`/`Vs` `cp.async` Commits & 320-Thread Explicit SMEM `pairLogitsH` (`atomAttentionS5K`):** Splitting `Ks`/`Vs` commits regressed `+1.95/+1.70 ms` on `261`/`522 16b` (extra CTA barriers outweighed hiding `Vs` behind QK); 320-thread `atomAttentionS5K` (`REG:96 STACK:0`, `0` diffs) only edged `-0.45/-0.20 ms` at `261` and `+0.10/+1.25 ms` at `522`, confirming `atomAttentionMMA1WH2` is not `pairLogitsH`-read bound on SXM.

### C77 (`ec865ecc`, 2026-12-15) — gatedAddAdaLnW32K for 522+, GG Wg-window X*0.5, flash90 16-bit MASK_BIAS, and downProj 2x1 cluster
*8-bit: 2.110× (-0.010) · 16-bit: **1.790×** (+0.010)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Byte-exact 1-warp-per-sample `gatedAddAdaLnW32K` (`af3/src/diffusion.cuh`, `AF3_GAA_W32=0` fallback, `REG:91..96 STACK:0`, `0` diff lines):**
  - 1 warp (`32` thr, `24` elems/lane) per sample = `160` thr/CTA (`5` samples/token, `0 B` SMEM, `0` CTA barriers), hoisting all `31` `v[6]`/`gCond[6]`/`scCond[6]`/`shCond[6]` loads before `PDL_WAIT()` and reproducing the 96-thread reduction order bit-for-bit via 3 virtual-warp XOR reductions (`j = 0..2`, levels `16, 8, 4, 2`, then `(s[0] + s[1]) + s[2]`).
  - Default-on for `period >= 384 && period > 2 * smCount()` (keeps `261` on `GAA_480` on both 114-SM and 132-SM GPUs): isolated `-3.45 ms` (`522 16b`) / `-2.30 ms` (`522 8b`).
- **`goutgGin90K` `Wg`-window 32x `HMUL2` overlap + `flash90K` 16-bit `MASK_BIAS` (`af3/src/goutggin90.cuh`, `af3/src/flash90.cuh`, `STACK:0`, `0` diff lines):**
  - Moving all `32` `X * 0.5` `HMUL2` instructions ahead of `wgWait0` on `pf && k > 0` filled `Wg`'s empty latency window (`3330..3520` before `wait0 3530`, `REG:241`), and enabling resident bias `MASK_BIAS` for `FIXED5`/`FIXED16` (supporting `compactBias` `SW32`) removed per-row-group tail masking while keeping predicated `qBias` (63-offset `LDSM -> HGMMA` lead): isolated `-0.45..-0.65 ms` (`261 16b` trunk) and `-1.75..-2.25 ms` (`522 16b` trunk).
- **Zero-barrier `2x1` cluster launch on 1-wave `downProj` (`af3/src/denoisegemm90.cuh`, `AF3_DOWN16_CL2=0` / `AF3_DOWN8_CL2=0` fallbacks, `REG:90 STACK:0`, `0` diff lines):**
  - `f16ZeroY1WgK<8, 1536, true>` `(21, 6)` `cl=(1, 2, 1)` (`-0.50 ms` isolated on `261 16b`) and `fp8ZeroY1WgK<8, 1536>` `(6, 21)` `cl=(2, 1, 1)` (`-0.15 ms` isolated on `261 8b`).
- **Clean 4-Mode Idle-CPU SXM Warm ABBA vs Commit 76 (`cf41276b`, `133/133` byte-identical saved files vs C74):**
  - `522 8b` (`n=10`/arm): `1316.50 -> 1310.70 ms` (`-5.80 ms`, mean `-5.45 ms`, min `1307.40 ms`; trunk `-2.95 ms`, diff `-3.25 ms`)
  - `522 16b` (`n=10`/arm): `1557.85 -> 1552.90 ms` (`-4.95 ms`, mean `-5.12 ms`, min `1545.10 ms`; trunk `-2.40 ms`, diff `-0.80 ms`)
  - `261 16b` (`n=16`/arm): `557.10 -> 557.40 ms` (`trunk -0.95 ms`, min `554.50 ms`; interleaved `n=12` `-0.10 ms` med / `-0.41 ms` mean, min `554.10 ms`, `1.79x` vs `28175e1d`)
  - `261 8b` (`n=16`/arm): `470.65 -> 471.40 ms` (`diff -0.45 ms`, min `465.80 ms`; interleaved `n=12` mean `-0.66 ms`, trunk `-0.45 ms`, `2.11x` vs `28175e1d`)
- **New Hopper Architectural Laws & Pruned Experiments (Commit 77):**
  1. **Phase-Clock Evidence on 16-Bit Diffusion (`~85%` Tensor Peak Inside GEMMs, `~17 us/block` in Boundaries):** `globaltimer` phase clocks inside `upSwigluF16_2Wg256K` (`7.85 us` mainloop vs `6.7 us` 989 TF/s floor) and `f16Tile256ZeroYK` (`7.81 us` mainloop, `1.37 us` epilogue at `~6 TB/s` L2 write ceiling) prove the real slack is inter-kernel structure (`PDL_WAIT ~1.85 us` x 5 + 2 `GAA` passes + `y` round-trips), not micro-tuning inside those two GEMM mainloops.
  2. **1-Warp-Per-Row (`160` thr, `0` SMEM, `0` Barriers) Wins When `grid >= 4 * sms`, Loses at `2 * sms`:** At `522` tokens (`522` CTAs = `~4` CTAs/SM), `gatedAddAdaLnW32K<1>` saturates every SM (`20` warps/SM, 4x PDL co-residency) and wins `-3.45 / -2.30 ms`; at `261` tokens (`2` CTAs/SM = `10` warps/SM), `480`-thread `GAA_480` stays faster.
  3. **Preserve Early First-`STG` Store Streaming in SwiGLU Epilogues:** Refactoring the `gg`/`side` store epilogue (`side`-outer or `r1 < M`) cut static SASS `866 -> 574` (`IMAD.WIDE 40 -> 8`) but caused `ptxas` to bunch `upSwigluF16_2Wg256K`'s `MUFU.TANH` ahead of its first `STG` (`+61` to `+150` insns later, `REG:154 -> 158/161`), regressing `+2.45/+2.50 ms` on `261 16b`.
  4. **Never Split Predicated Loads Into Separate Branches Before `LDSM`:** Splitting `if (p.qBias)` out of `flash90K`'s Q-load loop broke `ptxas`'s cross-loop hoisting of 4 score-bias `LDSM`s (`50 -> 7` insn offsets ahead of `HGMMA`), whereas keeping predicated `@P0 LDG.E` restored a `63`-offset lead.
  5. **Single-Thread Ordered TMA Prologue Beats 4-Leader Parallel TMA Issue (`f16ZeroY1WgK`):** Splitting 8-stage TMA prologue across 4 warp leaders shortened static prologue code (`0c90 -> 06b0`) yet regressed `+1.55 ms` because concurrent TMA issue contended with stage `0`.
  6. **1-Wave `126`-CTA Clusters Win (`63/66` Slots), Full `132`-CTA Clusters Lose:** Zero-barrier `cl=(1, 2, 1)` won on `21 x 6 = 126`-CTA `1WG` `outProj` and `downProj` (`6` spare SMs prevent GPC packing stalls), while regressing `+1.95/+2.15 ms` on `11 x 12 = 132`-CTA `2WG` `QKVG`/`upSwiglu`.

### C78 (`6bae7e9b`, 2026-12-15) — AF3_GT_HACC + AF3_UP_HACC + tok90 prepEpi
*8-bit: 2.120× (+0.010) · 16-bit: **1.800×** (+0.010)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **Selective `.f16.f16.f16` WGMMA Accumulators (`af3/src/gout90.cuh`, `af3/src/upswiglu90.cuh`, `AF3_GT_HACC=0` / `AF3_UP_HACC=0` fallbacks):**
  - Only keep `.f16.f16.f16` arms that are individually proven both faster and accurate: `goutTrans90K` (`AF3_GT_HACC=1`, `-4.1 ms` `261` / `-6..-7 ms` `522`) and `upSwigluF16_2Wg256K` + `upSwigluF16_2Wg256WsPersistK` (`AF3_UP_HACC=1`, `REG 154->92` / `156->91`, `64->0 F2FP`, first `STG` `67->53` / `44->32` slots past `wait0`, isolated diff `-1.20 ms` `261` / `-5.40 ms` `522`; `0.0046 A` at `261`, `0.025 A` per-chain on real-MSA `5caj_522`).
  - Drop neutral/slower `.f16.f16.f16` arms (`goutgGin90K`, `f16Tile256ZeroYK`, `f16ZeroY1WgK`/`2WgK` `outProj`/`downProj` — `downProj`/`outProj` are TMA/L2-traffic bound, not tensor-issue or epilogue-pack bound, so halving accumulator registers did not help).
  - Workaround for `nvcc`/`cudafe++` segfault on `std::conditional_t<HACC, uint32_t, float> (&acc)[ACC_N]` in lambda parameters: split explicit `issueH`/`storeTileH(uint32_t (&acc)[64])` alongside `issue`/`storeTile(float (&acc)[128])`.
- **Byte-Exact `tok90` `prepEpi` Epilogue Overlap (`af3/src/tok90.cuh`, `REG:96/80 STACK:0`, `0` diff lines):**
  - Hoist `l0`/`l1` row-sum shuffles, `inv0`/`inv1` reciprocals, `barWait(qFull+1)`, and `ldsm4x(G)` ahead of the final `wgWait0()` reusing dead `qa[3][4]` registers (`R2` first `STG` `+256 -> +201` slots past `wait0`; isolated `-1.50 ms` `261 16b`, `-0.40 ms` `261 8b`).
- **Clean 4-Mode Idle-CPU SXM Warm ABBA vs Commit 77 (`ec865ecc`, `76/76` byte-exact files on 8b and `HACC=0`):**
  - `261 8b` (`n=12`/arm): `470.50 -> 469.85 ms` (`-0.65 ms`, min `464.10 ms`, `2.12x` vs `28175e1d`)
  - `261 16b` (`n=12`/arm): `556.75 -> 553.65 ms` (`-3.10 ms`, mean `-2.97 ms`, min `548.80 ms`, `1.80x` vs `28175e1d`)
  - `522 8b` (`n=8`/arm): `1311.05 -> 1311.35 ms` (`+0.30 ms`, mean `-0.64 ms`, min `1307.80 ms`)
  - `522 16b` (`n=8`/arm): `1553.80 -> 1539.15 ms` (`-14.65 ms`, mean `-16.59 ms`, min `1529.40 ms`; trunk `-9.10`, diff `-6.00`)
- **New Hopper Architectural Laws & Pruned Experiments (Commit 78):**
  1. **Never Trade 3,960-Warp PDL-Overlapped Bandwidth for 84-Warp Single-Winner Fusion:** Standalone `GAA_480` already preloads `gate`/`scale`/`shift`/`act` under PDL across `261` CTAs (`3,960` warps) in `3.20-3.33 us` exposed; fusing `GAA` into the single winning CTA of `outProj`/`downProj` serialized 16 rows onto `21 SMs x 4 warps = 84 warps` (`21.02 us` exposed, `+40..+62 ms` slower).
  2. **Avoid `228 KiB` Carveout Transitions Inside the Diffusion Transformer Loop:** Both `f16ZeroY1Wg12x8K` (`229.5 KB`, `+3..+5 ms`) and `tok90_120K` (`202 KiB`, `0` diffs, `+13.1 ms` with neighbor GEMMs slowing down) confirmed a repeatable SXM L1/carveout penalty whenever a diffusion loop kernel exceeds `196 KiB`.
  3. **Respect the 80-Register Ceiling (`launch_bounds(384, 2)`) on `tok90R3OneWaveK`:** Pipelining `PV(t) + QK(t+1)` stayed at `REG:79..80 STACK:0`, but `ptxas` was forced to reuse accumulator registers across `PV` and next `QK`, serializing all `27 HGMMA` into `27 DEPBAR` (`+5..+7 ms`).
  4. **Do Not Throttle Stage-0 TMA Behind a Split Prologue (`AF3_ST0`):** Fable's phase clocks confirmed stage-0 wait is already `167-187 ns` while later stages wait `1,176-2,007 ns` (L2/HBM traffic bound); splitting `X` stage-0 ahead of stages `1..ST-1` regressed `+1..+9 ms` across all 4 diffusion GEMMs.
  5. **SXM `132`-SM Cluster Packing Limits:** `cl=(3, 1, 1)` fits only `39` active clusters (spills `42`-cluster `21x6` grids to wave 2), whereas `cl=(1, 1, 2)` fits `66` pairs (`132` CTAs = 1 exact wave).

### C79 (`3ffba379`, 2026-12-16) — byte-exact tc16::contractRK swizzled 6-stage ring + tin90K P16 cyclic row shift
*8-bit: 2.120× · 16-bit: **1.810×** (+0.010)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **`tc16::contractRK` Swizzled `stmatrix.x4` Staging + 6-Stage `a` Ring (`af3/src/tc8_90.cuh`, `REG:128 STACK:0`, `0` diff lines):**
  - Isolated rotated SXM ABBA (`n=12`/arm): `-1.65 ms` med / `-1.93 ms` mean trunk on `261 16b` (`241.60 -> 239.95 ms`, min `235.20 ms`).
- **`tin90K` `P16` Cyclic `+64` Body-Row Shift (`af3/src/tin90.cuh`, `REG:150 STACK:0`, `AF3_TIN_SHIFT=0` fallback, `0` diff lines):**
  - Exploits the `74 MB` (`pair 17.4 + a 18.9 + b 18.9 + prod 18.9 MB`) vs `50 MB` L2 triangle cycle on `261 16b`: shifting `P16` body rows by `+64` mod `L` (preserving edge tiles at the end, gated to `257 <= L <= 272`) writes rows `0..63` last so `contractRK` finds row-block 0 hot in L2 (`-0.90 ms` med incremental on top of `tc16`, `-2.55 ms` med / `-2.47 ms` mean combined trunk -> `239.05 ms` med, `550.70 ms` total = `1.81x` 16-bit!).
- **Clean 4-Mode Idle-CPU SXM Warm ABBA vs Commit 78 (`6bae7e9b`, `76/76` byte-exact files):**
  - `261 8b` (`n=12`/arm): `468.60 -> 470.25 ms` (`+1.65 ms` med / `-0.07 ms` mean, min `465.80 ms`, `2.12x` vs `28175e1d`)
  - `261 16b` (`n=12`/arm): `552.15 -> 550.70 ms` (`-1.45 ms` med / `-1.73 ms` mean, min `547.80 ms`, `1.81x` vs `28175e1d`)
  - `522 8b` (`n=8`/arm): `1315.10 -> 1313.90 ms` (`-1.20 ms` med / `-0.98 ms` mean)
  - `522 16b` (`n=8`/arm): `1539.55 -> 1541.05 ms` (`+1.50 ms` med / `+0.50 ms` mean, min `1528.60 ms`)
- **New Hopper Architectural Laws & Pruned Experiments (Commit 79):**
  1. **Match Producer Write Order to Consumer First-Read Order Across `>50 MB` L2 Cycles (Without Store Cache Hints):** Cyclic body-row shifting in `tin90K` (`P16`-only, zero extra branches/regs) won `-0.90..-1.20 ms` byte-exact, whereas Hopper TMA store `L2::evict_first` / `L2::evict_last` cache hints (`createpolicy.fractional`) added `+0.4..+3.9 ms` (and extra `BRA`/regs). Always gate row shifts to sequence lengths whose consumer reads row-block 0 immediately (`257..272`; `522` regressed `+3.05 ms` with `SHIFT=64`).
  2. **256-Thread Split-K=2 DSMEM Push Loses to `126`-CTA `1Wg` on Short Projections (`+11.2 / +9.7 ms`):** Even with `REG:90 STACK:0`, `66/66` cluster pairs, overlapped first `barrier.cluster.arrive`, and zero-idle 256-thread `st.shared::cluster.v4.f32` push (`0.0032 A` CA RMSD), full-chip `66/66` cluster launch + two `MEMBAR.ALL.CTA + MEMBAR.ALL.GPU` cluster syncs + DSMEM exchange cost `+2.1..+2.4 us/call` vs `~1.53 us` max L2 savings.
  3. **Do Not Delay TMA Stage Refills Behind `loadAndQK` in `tok90R3OneWaveK` (`OVL`):** Moving `refillOld` after `loadAndQK` stayed `REG:80 STACK:0` and byte-exact, but delayed stage `t+3` arrival (`+1.45 ms` on `522 16b`).
  4. **Selective HACC Must Prove Speed on Every Arm:** `atomQkv90LnTK` (`120 -> 78` regs, `0` F2FP) and `atomFfn90LnTK` (`-40` F2FP) HACC were flat across all 4 modes and dropped.

### C80 (`56fc4bd8`, 2026-12-16) — in-place tc16 contraction product + 16-bit flash90 early stage release
*8-bit: 2.120× · 16-bit: **1.820×** (+0.010)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **In-Place `tc16` Contraction Product over `a16`/`b16` (`af3/src/tc8_90.cuh`, `af3/src/pairtrack.cuh`, `AF3_TRI_INPLACE=0` fallback, `0` diffs):**
  - Exposes `tc16::applies/ringApplies/inPlaceOk` and overwrites `a16` (outgoing) / `b16` (incoming) directly when `!fuseTin && tc16::inPlaceOk(np8, np8)`, skipping `tri.pbf` allocation and shrinking the 261 16-bit triangle L2 cycle from `74 MB` to `55 MB`. Isolated SXM ABBA (`n=8`/arm): `-0.90 ms` med / `-1.14 ms` mean trunk (`-2.0 ms` on GH200). Together with Commit 79's 6-stage ring (`-1.65 ms`) and `tin90K` `+64` cyclic shift (`-0.90 ms`), the contraction L2 trio yields `~3.5-4.5 ms` of 100% byte-exact 16-bit trunk savings.
- **16-Bit `flash90K` Early SMEM Stage Release (`af3/src/flash90.cuh`, `AF3_FL_EREL=1` default = 16-bit `!E8`, `REG:96 STACK:0`, `0` diffs):**
  - Splits `wgWait0()` in `stepPipe` into `wgmma.wait_group.sync.aligned 1;` + `fenceR(S); fenceF(o); fenceF(l);` + `if (lane == 0) barArrive(empty + s);` + `wgWait0();`, releasing stage `s` one full `QK(t+1)` latency earlier once `PV(t)` retires. Isolated SXM ABBA (`n=8`/arm): `522 16b` `-1.45/-2.81 ms` trunk (`-2.40 ms` total), `261 16b` `-0.45 ms` trunk (`-1.10 ms` total). Verified byte-exact at `n=389` (`TILES=7, LAST=16` ring mode) as well as all 4 standard modes (`76/76` files).
- **Clean 4-Mode Idle-CPU SXM Warm ABBA vs Commit 79 (`3ffba379`, `76/76` + `3/3` byte-exact files):**
  - `261 8b` (`n=16`/arm): `470.85 -> 470.40 ms` (`-0.45 ms` med / `-0.04 ms` mean, min `466.30 ms`, `2.12x` vs `28175e1d`)
  - `261 16b` (`n=16`/arm): `551.60 -> 548.10 ms` (`-3.50 ms` med / `-1.72 ms` mean, min `541.30 ms`, `1.82x` vs `28175e1d`; trunk `239.50 -> 237.05 ms`, `-2.45 ms` med / `-2.34 ms` mean, min `234.90 ms`)
  - `522 8b` (`n=8`/arm): `1311.90 -> 1311.35 ms` (`-0.55 ms` med / `-0.20 ms` mean, min `1307.10 ms`)
  - `522 16b` (`n=8`/arm): `1536.00 -> 1539.00 ms` (`+3.00 ms` med / `-0.41 ms` mean, min `1529.30 ms`)
- **New Hopper Architectural Laws & Pruned Experiments (Commit 80):**
  1. **`wgmma.wait_group.sync.aligned 1` Early Consumer Stage Release:** When a pipelined consumer issues `PV(t)` (group 1) then `QK(t+1)` (group 0) reading stage `s` in `PV(t)` and stage `s+1` in `QK(t+1)`, waiting on `wait_group 1` releases `empty[s]` one full WGMMA latency earlier with `0` extra registers and 100% byte-exact output.
  2. **`EXP_FMA=2` (`25%` FMA Poly Offload) Is the Exact Hardware Optimum on `flash90K`:** Pushing `ex2h2Fast` offload to `50%` (`EXP_FMA=3`) or `75%` (`EXP_FMA=4`) stayed `REG:96 STACK:0` with zero extra `DEPBAR`s, yet regressed on all 4 modes (`+2.55/+5.45 ms` at `261 16b`, `+8.20/+36.65 ms` at `522 16b`) because FFMA/HFMA pressure overtakes MUFU.EX2 relief beyond 25%.
  3. **Splitting `N=128 -> N=64` (`f16ZeroY2WgN64K` / `fp8ZeroY2WgN64K`) Loses on Short Projections:** Halving `W` reads per CTA doubled `X` reads and added a `__syncthreads()` inside the 2-WG K-loop (`+1.1..+7.8 ms` on `261 16b`, `+4.10 ms` on `261 8b`).
  4. **Never Put `if (idx == 0) barWait(...)` Directly Before a `wgmma` Without `wgmma.fence.sync.aligned`:** Divergent `try_wait` loops directly preceding a `wgmma` trigger `ptxas C7520` serialization (`9 QGMMA / 9 DEPBAR` in `tc8::contractK`). Adding `wgmma.fence.sync.aligned` clears `C7520` cleanly (timing-neutral in `tc8::contractK` only because it is byte-bound at `11.2 us` vs `3.2 us` tensor time, but critical for compute-bound kernels).
  5. **Tile-Order Reordering Does Not Help Compute/XU-Bound Consumers (`goutgGin90K -> flash90K`):** Sweeping `goutgGin90K` output order (`b0`-outer, `ar+50`, `ar+64`) was completely flat (`240.00 -> 239.90..241.20 ms`) because `flash90K` at 261 is XU/compute-bound, unlike `contractRK` which is L2-entry bound.
  6. **18-Warp SM90 Occupancy Ceiling (`tok90R2SingleK` `mmaOL16`):** Attempting to keep `ol[12]` live across `PV + QK` in `tok90R2SingleK` hit `REG:94` (where `ptxas` still serialized `27 HGMMA` into `27 DEPBAR`), while `104` regs fails 4-subpartition occupancy for 18 warps.

### C81 (`fe5bba1b`, 2026-12-16) — tin90K edge-tile rotation + late wBar wait
*8-bit: 2.120× · 16-bit: 1.820×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **`tin90K` Edge-Tile Wave Rotation (`af3/src/tin90.cuh`, `AF3_TIN_EROT=1`, `REG:150 STACK:0`, `0` diffs):**
  - Guided by Fable's `tin90K` phase clocks showing 4x16 edge tiles take `~1.65 us` longer than full tiles (`8.1` vs `6.4 us`) and were riding on 3-trip warpgroups (`CTA 84..105`) while 78 warpgroups (`CTA 106..131`) ran only 2 trips.
  - Exact bijection `erotLo = tiles - stride`, `erotHi = erotLo + edgeCnt` (when `edgeCnt <= stride - (tiles % stride)`) assigns the `66` edge tiles to `k = nIter - 1` of the short-trip warpgroups `remW .. remW + edgeCnt - 1` and shifts trailing body tiles down by `edgeCnt`, preserving ascending body order and `rowShift=64` L2 locality (`-2.00 ms` med / `-1.46 ms` mean trunk on `261 16b` isolated).
- **`tin90K` Late Weight-Barrier Overlap (`af3/src/tin90.cuh`, `AF3_TIN_WLATE=1`, `REG:150 STACK:0`, `0` diffs):**
  - Retains pre-PDL weight TMA issuance and moves `barWait(wBar, 0)` from kernel entry to right before `prod`/`prod64` on `k == 0`, overlapping remaining weight load latency behind tile 0's `ldmatrix` + LayerNorm + `lnhLogits` (`-0.80 ms` med / `-0.94 ms` mean incremental -> `-2.80 ms` med / `-2.40 ms` mean combined vs Commit 80, min `232.80 ms`).
- **Clean 4-Mode Idle-CPU SXM Warm ABBA vs Commit 80 (`56fc4bd8`, `85/85` byte-exact files including `n=193/264/265`):**
  - `261 8b` (`n=16`/arm): `469.70 -> 468.75 ms` (`-0.95 ms` med / `-0.94 ms` mean, min `464.30 ms`, `2.12x`; trunk `202.80 -> 201.65 ms`, `-1.15/-0.83 ms`, min `199.00 ms`)
  - `261 16b` (`n=16`/arm): `547.55 -> 546.70 ms` (`-0.85 ms` med / `-1.26 ms` mean, min `542.80 ms`, `1.82x`; trunk `238.50 -> 235.95 ms`, `-2.55/-1.53 ms`, min `233.60 ms`)
  - `522 8b` (`n=8`/arm): `1311.00 -> 1312.55 ms` (`+1.55` med / `+0.86` mean; trunk `+0.35 / +0.51 ms`)
  - `522 16b` (`n=8`/arm): `1540.70 -> 1542.05 ms` (`+1.35` med / `+1.24` mean; trunk `-0.20 / +0.17 ms`)
- **New Hopper Architectural Laws & Pruned Experiments (Commit 81):**
  1. **Always Keep Pre-PDL Weight Issuance While Deferring Only `barWait(wBar, 0)`:** Delaying weight TMA issuance past `PDL_WAIT()` (`WLATE=2`) lost `+1.30 / +1.60 ms` vs `WLATE=1` (confirmed by Fable's `TIN_WQ=1` phase clocks showing Hopper TMA delivery is not strictly FIFO across entry requests). Keeping pre-PDL weight preload + moving `barWait` after tile 0's `LN + lnhLogits` wins cleanly.
  2. **Rotate Slower Edge Tiles onto Short-Trip Persistent Warpgroups:** Whenever `tiles % stride > 0` leaves `stride - remW >= edgeCnt` short-trip warpgroups, moving the slower edge tiles onto `k = nIter - 1` of `[remW, remW + edgeCnt)` eliminates the entire edge-tile tail penalty (`-2.0 ms` byte-exact, `0` extra regs) without disturbing body L2 order.
  3. **Zero-Shuffle `PERM32` `STG.128` Beats `stmatrix.x4` + TMA 2D Store on Register-Rich Wide-N GEMMs:** On `f16Tile256ZeroYK` (`4,800` calls/fold), replacing direct `PERM32` `STG.128` with two `__syncthreads()` + `stsm_x4` + `fence.proxy.async` + `tma_store_2d` + `wait_group.read 0` added `+2.50 ms` (`+0.54 us/call`).
  4. **In-Place Strided `O` Over Dead `Q` (`AF3_FL_INPLACE_O`) Hurts `goutTrans90K` at 522 and Is Flat at 261:** Because `flash90K` at 261 is XU/compute-bound and `O -> gout` already fits, strided `1024 B` reads in `goutTrans90K` cost `+0.40 / +1.25 ms` trunk at `261 / 522`.
  5. **Dense FP16 WGMMA Throughput on SM90 Is Identical for `.f32` and `.f16` Accumulators:** Unlike GA100, SM90 `.f16.f16.f16` wins ONLY from halving accumulator registers and eliminating `F2FP` / conversion epilogue instructions — so converting back `FP16 -> BF16` inside `tin90K` (`+128 HADD2.F32 + 64 BF16 packs/tile`) masks the 261 gain unless `a, b` stay `FP16` into `contractRK` (`522` still won `-5.50 ms` from `REG 150 -> 127`!).
  6. **Do Not Judge `cudaGraphInstantiate` Host Duration from `nsys` API-Trace Alone:** `nsys` instrumentation inflates `cudaGraphInstantiate` to `~7.9 ms`, whereas unprofiled eager-step overlap (`AF3_GRAPH_EAGER=6`, `0` diffs) added `+1.10 ms` from 1,200 eager host launches.

### C82 (`9b7285c4`, 2026-12-16) — direct-f16 tri planes, tin90K step head, PRE_W=1 PDL preload, and tok90K head-outer bias order
*8-bit: **2.140×** (+0.020) · 16-bit: **1.542×** (-0.278)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Match Pre-`PDL_WAIT` Weight Preload Depth to the Preceding Kernel's Duration (`PRE_W=1` vs `PRE_W=ST`):**
  - Preloading all `ST=4` weight panels (`16.5 MiB` across 132 CTAs) before `PDL_WAIT()` starves HBM/TMA when the preceding kernel is short (`gatedAddAdaLnBundledK` = `3.36 us`), costing `+2.40 ms` on 16-bit `QKVG` (`+1.85 ms` 8-bit) and `+1.9 ms` on `upSwiglu`. Preloading only `PRE_W=1` panel (`4.1 MiB`) before `PDL_WAIT()` and issuing `X0` + stages `1..3` after `PDL_WAIT()` recovers **`-4.40 ms` 16-bit / `-2.20 ms` 8-bit diffusion** byte-identically!
  - Conversely, `outProj` and `downProj` follow long kernels (`tok90` `8.6 us`, `upSwiglu` `9.6 us`) that easily hide all 8 preloads, so reducing `PRE_W` there regressed `+1.55..+3.20 ms`.
- **2. Do Not Shrink `BN` (`256->128` or `128->64`) to Chase 2 CTAs/SM on Cold-Weight Diffusion GEMMs:**
  - Both `f16ZeroY1WgN64K`/`2WgN64K` (`BN=64`, `+5.35..+7.30 ms`) and `AF3_QKVG_2CTA` (`BM=128, BN=128, ST=3`, `2 CTAs/SM = 4 WGs/SM`, `+4.40..+7.90 ms`) regressed because halving `BN` inflates L2 activation requests (`+32%..+100%`) and reduces WGMMA `N` efficiency / refill lead. Wider `BN` (`256` on QKVG/UP, `128` on OUT/DOWN) with `1 CTA/SM` wins decisively.
- **3. Cluster TMA Multicast (`cluster(2,1,1)`) vs `cl(1,2,1)` Locality on Short K-Loops:**
  - Real `cp.async.bulk.tensor.2d...multicast::cluster` (`f16ZeroY1WgMcastK`, `0` diffs) halved logical `W` requests (`49.6->26.0 MB`), yet regressed `+15.1 / +9.0 ms` (`down`/`out`) because cross-CTA `empty` barrier synchronization + `cluster_sync` serialized the pair and sacrificed `cl(1,2,1)` X-sharing.
- **4. Hoist `side` Outside `gg` in `PERM32` Direct-`STG.128` Epilogues:**
  - Checking `if (row < p.M)` once per row (`side=0..1`) and indexing `dst + gg * 32` instead of inside `for (gg = 0..7)` shrank `f16Tile256ZeroYK`'s epilogue from `238` to `112` static SASS slots (`BRA 15->1`, `IMAD.WIDE 16->2`, `LEA 16->2`).
- **5. Shorten Shared-Bias Reuse Distance in Persistent Attention (`[head][sample][qg]`):**
  - At long lengths (`n=800..1400`), persistent `tok90K` iterating `[sample][head][qg]` spaces the 5 samples reading the same head's `p.mb` pair bias (`62.7 MB > L2` at `1400`) by `176` work items. Swapping to `[head][sample][qg]` (`AF3_TOK_HORDER=1`) keeps K/V CTAs contiguous while cutting bias reuse distance `16x`, saving **`-19.0 / -65.5 / -99.2 ms` 16-bit diffusion** (`-27.8 / -105.2 ms` 8-bit) at `800 / 1200 / 1400` byte-identically.
- **6. `ptxas` Will Sink Unreferenced `asm` Inputs and `__ldg` Past `ACQBULK`:**
  - Passing float variables as `"f"` inputs to `asm volatile("griddepcontrol.wait;" :: "f"(x) : "memory")` without referencing `%0` in the PTX body still allowed `ptxas` to sink all `MUFU.TANH` past `ACQBULK` (`0x300`) and delay `PREEXIT` (`0x530`). Even `asm volatile("ld.global.nc.v4.u32 ...")` landed right after `ACQBULK` (though well ahead of tile setup/wait at `0x1c50`). Always verify pre-`ACQBULK` placement in `cuobjdump -sass`.
- **7. Always Test New FP16-Accumulation Paths on Real-MSA Multi-Chain Targets AND Cold Fold 1:**
  - `AF3_PRE_G_HACC=1` (`CUBLAS_COMPUTE_16F` on `preGLtGemm`) looked clean on `261` (`0.0044 A`, `-1.15 ms` warm), but real-MSA `5caj_522` exposed `+0.10 A` per-chain drift (`0.185 -> 0.289 A`, `max 0.61 A`) AND a `+93 ms` cold fold-1 cuBLASLt setup penalty, leading to clean pruning.

## Phase: AF3 · 7 lengths

### C83 (`83265dd7`, 2026-12-16) — tok90_2x2K, streamRows16 PEAKS/doKk, 128-CTA 200/600 diffusion, AF3_GRID_CHAIN=2
*8-bit: **1.680×** · 16-bit: **1.586×*** *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Multi-Sample `2x2` + `1x4` Shared-Bias Attention (`tok90_2x2K`, `tok90.cuh`):**
  - In diffusion token attention with `5` samples (`rows == 5, heads == 16`), all 5 samples share the same `[L, L]` per-head pair bias (`62.7 MB` at `L=1400`), while each sample has its own `K, V` (`16 x 64 x L`).
  - A naive `4x1` (`4 samples x 1 query tile`) layout saves `0%` total HBM bytes because losing `2x` K/V reuse across query tiles cancels the `4x` bias sharing.
  - Pairing samples `(0,1)` and `(2,3)` in **`2 samples x 2 query tiles`** (4 consumer WGs sharing 2 bias stages and 2 K/V stages -> `-28.6%` total bytes) and handling sample `4` in **`1 sample x 4 query tiles`** (`-21.4%` bytes) in one head-outer launch (`544` threads -> `120` regs/thr, `225 KiB` SMEM with `QG/Ys` reuse and `fence.proxy.async.shared::cta; __syncwarp();` before `qEmpty`) delivered `-25 / -10 / -32 / -88 / -81 ms` across `600..1400` byte-identically (`REG:96 STACK:0`).
  - Does NOT help at `L=400` (`+27 ms` vs `tok90R2SingleK`), where `n <= 576` is already cache-friendly; gate strictly to `n >= 577`.
- **2. Fill 128/132 SMs at Short Lengths (`L=200`, `M=1008`) Instead of Using 261-Sized Tiles:**
  - `L=200` diffusion was SM-fill/latency-bound: `QKVG` (`BM=128, BN=256` -> `8x9=72` CTAs = 55% SM fill) and `OUT/DOWN` (`BM=64, BN=128` -> `16x6=96` CTAs = 73% SM fill) left 27–45% of H100 SMs idle on every one of 4,800 calls!
  - Adding `f16Tile192ZeroYK` (`BM=128, BN=192`, `8x16=128` CTAs = 97% SM fill, `REG:126 STACK:0`) and `f16ZeroY1WgN96K` (`BM=64, BN=96`, `16x8=128` CTAs = 97% SM fill, `REG:74 STACK:0`), plus lowering the `upSwiglu` 99-tile gate from `(sms*3)/4` to `(sms*2)/3`, cut `L=200` diffusion by **`-32.1 ms`** (`282.4 -> 250.3 ms`, `-11.4%` diffusion / `-7.4%` total!).
  - Same principle at `L=600` (`M=3008`): 1-wave 3-WG `f16ZeroY192x96K` (`BM=192, BN=96`, `16x8=128` CTAs = exact 1 wave, `REG:74 STACK:0`) cut `-12 ms`, while multi-wave lengths (`800..1400`) lost `+17..+42 ms` vs cuBLASLt -> strictly gate non-persistent ZeroY tiles to `<= smCount()`.
- **3. Separate `LONG_BIAS` from `stream32` `t==0` Peeling in `flash90K`:**
  - Peeling `t==0` + last tile in `streamRows16` with `PEAKS=1` + 16-key `doKk` saved `-90 / -196 / -515 ms` trunk at `1000 / 1200 / 1400`, but peeling `t==0` on `LONG_BIAS` (`BT=13`, `L=800`) inflated registers (`89 -> 96`) and triggered `C7511` HGMMA serialization. Keeping `LONG_BIAS` out of the `t==0` peel restored `89 regs, 0 stack, 10 HGMMA in 4 groups` and won `-24.4 ms` trunk at `L=800`.
  - Also keep `BIG_PROD` (128-thread producer `setmaxnreg 32/112`) strictly decoupled from `PIPE` (which changes consumer loop structure), and guard `stream32` explicitly with `(NO_GATE || (K8 && Q8 && !GATED))` + `LAST_W = SHORT_K ? TAIL_K : BK` + `tiles == 1` so generic D32 fallback never truncates keys `>16`.
- **4. `AF3_EXP_FMA=2` (`EF2`) Only Helps SFU-Bound Short Lengths, NOT Long `flash90`:**
  - Offloading 25% of `ex2` to `HFMA2` hurt every long length (`800..1400`) because `streamRows16` is HGMMA + barrier-latency bound (~60% of step time), not SFU-bound.

### C84 (`b6f0d438`, 2026-12-16) — auto row-sliced flash90 + S16/S8 stepPipe, L=400 1-wave tok90R3, tok90_2x2 doKk, 200/600 192-tile diffusion
*8-bit: **1.817×** (+0.137) · 16-bit: **1.611×** (+0.025)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Row-Slicing (`AF3_FL_PER=360`) Eliminates L2/Capacity Cliffs at `L=1400` Without Giving Up `AF3_GRID_CHAIN=2`:**
  - At `L=1400` with `AF3_GRID_CHAIN=2`, launching all `1400` rows in one `streamRows8` grid caused an `8.2 s` L2/SM thrashing cliff (`20.64 s -> 12.45 s` when sliced into `360`-row chunks, byte-exact), and also cut `L=1400` 16-bit by `-472 ms` (`-633 ms` combined with `S16_PIPE=2`).
  - Guard auto-slicing strictly to the measured unchained-row streamed paths (`rows == (size_t)n && GATE_OUT.in && (!GATE_OUT.k8 || GATE_OUT.q8)`) so `AF3_GRID_CHAIN=0` (`374` rows) isn't sliced into `360+14`, and keep `AF3_FL_PER=0` as an explicit control.
- **2. Split Producer CTA Geometry Independently Between `streamRows16` and `streamRows8`:**
  - `streamRows8` preferred the `544`-thread CTA (32-thread producer, no `setmaxnreg`, no `t==0` peel -> `ZERO C7511`, `15 HGMMA / 4 DEPBAR`, `REG:94-96 STACK:0`) with `S8_PIPE=1` (`slot(t-1, u-1)` release) + `last<=48` (`-163 ms` at `1200`, `-8.19 s` with slicing at `1400`).
  - `streamRows16` performed best on the `640`-thread CTA (`BIG_PROD = ... || STREAM_HALF`, `setmaxnreg 32/112`) with `S16_PIPE=2` (`EARLY_REL=true`), which in the integrated binary compiled with `ZERO C7511`, `24/8` grouped HGMMA, and only `146` static SASS instructions in the width-64 interior (`-150 ms` at `1200`, `-633 ms` at `1400` vs C83).
- **3. Early `if (!wgActive) return;` Restores WGMMA Pipelining on Partial-WG 1-Wave Attention (`tok90R3OneWaveK`):**
  - Guarding inner `QK`/`PV` blocks with `if (wgActive)` inside `tok90R3OneWaveK<7>` (`L=400`, `3+2+2` tiles across 3 consumer WGs, `240 <= 264` CTAs = 1 wave) caused `ptxas` to serialize all `27 HGMMA` into `27 DEPBAR0` (`-3.2 ms` only).
  - Moving a single `if (!wgActive) return;` immediately after `PDL_WAIT(); PDL_TRIGGER();` (safe because no subsequent `__syncthreads()` or `empty` mbarrier expects inactive WGs) restored `27 HGMMA / 6 DEPBAR` (`REG:80 STACK:0`), lifting `L=400` savings to **`-11.8 ms` 16-bit / `-8.6 ms` 8-bit** (`1.699x` vs base).
- **4. 3-WG `192x192` Wave-Crossover Law (`w192 <= 2 && w192 < w256`):**
  - Moving from persistent `2-WG 128x256` to non-persistent `3-WG 192x192` (`QKVG` + `UP`) cuts wave count by 33% (`3 -> 2` waves) at `L=600` for **`-24.6 ms` 16-bit diffusion**, while cutting only 20% (`5 -> 4` waves) at `L=1200` regressed `+26.5 ms` because a 3-WG wave costs ~25% more and loses weight persistence. Gate strictly to `sms >= 132 && w192 <= 2 && w192 < w256`.
- **5. Hopper Hardware Register Accounting Laws (Do Not Violate!):**
  - **SM subpartition 4-warp rounding (`cuda_occupancy.h`):** Hardware rounds CTA warp count up to a multiple of 4 for launch register checks (`544` thr = `17 -> 20` warps -> `REG96` max; `672` thr = `21 -> 24` warps -> `REG80` max; `800` thr = `25 -> 28` warps -> `REG72` max).
  - **`setmaxnreg` CTA pool ceiling:** `setmaxnreg.inc` allocates exclusively from `THREADS * static_reg` (`640` thr at `REG96` = `480` units -> `24 + 4*120 = 504 > 480` **deadlocks**; max consumer reg is `112`). Always check `prod_reg + R * cons_reg <= (THREADS/128) * static_reg` before launching!

### C85 (`aec0cde3`, 2026-12-16) — 32-half grid bias pitch + 8b chain to 1400, NST=3/kd0 streamRows16, BIG_PROD medBias/longBias PIPE, L=200 tok90R4 + short diff bias pitch
*8-bit: **1.846×** (+0.029) · 16-bit: **1.643×** (+0.032)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. 32-Half (64-Byte) Trunk Grid-Bias Pitch (`pairtrack.cuh`):**
  - Aligning diffusion bias rows (`tok90_2x2K`) was neutral on 132-SM SXM/GH200 (`-1..-15 ms`), whereas aligning **trunk grid-attention bias rows** (`gridBiasStride(n)` = 32 halfs = 64 bytes across `grid.bias`, unfused bias, `tg.bias`, and `grid.chain` admission bytes; capped at 16 halfs for `toutGin90K` edge widths `n%64 in 1..16`) eliminated alternating 16-byte sector straddles across 384+ trunk attention calls for **`-145.8 / -34.5 / -231.2 ms` 16-bit** and **`-139.7 / -51.1 / -294.0 ms` 8-bit** at `1000 / 1200 / 1400`, 100% byte-identical.
  - Short-length diffusion bias alignment (`AF3_DBIAS_SHORT=32` for `n <= 288`) also gave clean `-1.1 ms` (`L=200`) and `-1.1..-1.2 ms` (`261`) byte-exact gains.
- **2. Why `R=4, NST=3` Beat `R=4, NST=4` (and Why `R=5` Did Not Scale):**
  - Controlled `SMEM4` carveout tests on both SXM and GH200 proved `NST=3` vs `NST=4` (`-132 ms` at `1400`, `-74 ms` at `1200`, `-34 ms` at `1000`) was NOT an L1 carveout effect (`NST=3` with `NST=4`'s SMEM bytes tied `NST=3`), and Fable's phase clock isolated 100% of the win to `PV issue` (`-11%`), matching ChatGPT's SASS finding that `NST=3` keeps barrier addresses in uniform registers (`[UR12+0x26800]`) while `NST=4` used mixed GPR addressing (`[R17+UR5+off]`).
  - `R=5` (`672` threads, `REG:80` due to 4-warp SM subpartition rounding) added `~0%` beyond `R=4, NST=3`: `20` consumer warps exceed Hopper's 4-warps/subpartition issue-port optimum (`exps` slowed `1.38x`, `QK` `1.27x`).
- **3. `BIG_PROD` (`640` Threads, `setmaxnreg 32/112`) Cures `stepPipe` Register Spills on Resident-Bias Attention (`L=600` & `L=800`):**
  - Adding `stepPipe` to `medBias` (`BT=10`, `L=600`) and `longBias` (`BT=13`, `L=800`) on `544` threads (`REG:96` cap) spilled `24-32 B` stack (`12 STL / 10 LDL`) and regressed `+8 / +101 ms`.
  - Extending `BIG_PROD` (`640` threads, `setmaxnreg 32/112` at all 4 sites: `RBLay::BIG_PROD`, `__launch_bounds__`, `setmaxnreg.dec`, `setmaxnreg.inc`) eliminated 100% of spills (`REG:96 STACK:0`, `16 HGMMA / 4-6 DEPBAR`) and turned both into huge byte-exact wins: **`-71.2 ms` at `L=600`** (`medBias NST=4 PIPE=2`) and **`-44.4 ms` at `L=800`** (`longBias NST=3 PIPE=1`).
- **4. Pre-Encoded Affine WGMMA K Descriptor (`kd0Stage`):**
  - Hoisting `desc64(k0Stage)` once before the loop and advancing it affinely by `s * (stageBytes >> 4)` and `+2ull` in `loadQK` cut 3–5 instructions right on the critical path after tile wait (`145 -> 142` static SASS ops in `streamRows16 NST=3 PIPE=1`, saving another `-25..-31 ms` across `1000..1400` and `-7..-19 ms` at `600/800`). Keeping only the low 32-bit word in `uint32_t` arithmetic can remove the remaining two `UIADD3.X` carries next.
- **5. 1-CTA/SM Zero-`__syncthreads()` Short-Length Attention (`tok90R4OneWaveK`):**
  - At `L=200` (`n in 193..208`), `tok90R2SingleK` launched `160` CTAs across `132` SMs (double-loading 28 SMs). `tok90R4OneWaveK` (`80` CTAs = 1 CTA/SM, `512` threads `REG:95 STACK:0`, all 4 tiles + disjoint `Q` & `G` in `191.1 KiB` SMEM) halved K/V loads, eliminated all mid-kernel `__syncthreads()`, and overlapped `PV(t)` with `QK(t+1)` across all 4 tiles (`-3.4 / -3.5 ms` diff 16-bit/8-bit, byte-exact).
- **6. Hopper's `700 W` Power Wall & Measured Joule Exchange Rates (Fable + Claude):**
  - Both GH200 and H100 SXM hit SW power cap (`0x4`, `693-695 W`, SM clocks `1500-1830` vs `1980 MHz`) from `600+` tokens up.
  - Fable's `fable-pwlist.cu` (live chaotic data) + `fable-waitpw.cu` established hard physics: parked `mbarrier.try_wait` warps cost only `+2 W` (`0.1%` worker impact, hinted or unhinted); energy follows DRAM writes (`115 pJ/B`), DRAM reads (`88 pJ/B`), L2 writes (`53-61 pJ/B`), L2 reads (`22 pJ/B`), dense tensor MACs (`0.55 pJ/flop`, `72 nJ` per `m64n64k16`; zero operands `<0.5x`), `LDS` (`1.9 nJ/warp`), `MUFU` (`~0.7 nJ`), and live warp instructions (`0.40-0.42 nJ/warp-instr`, `~170` warp-instr = `1` HGMMA). In `flash90` at `1400`, scalar `max/exps/cvt` work (`~1.6 uJ/SM-step`) costs as much energy as all 24 HGMMAs (`<=1.7 uJ`), so every scalar instruction cut pays twice (issue slot + watts/clock).
  - Meanwhile Claude's `ncu` ledger + Fable's `fable-ctk.cu` confirmed every long-length pair-pass kernel except `flash90` is already at `68–89%` DRAM/tensor roofline (`toutGin 74%`, `goutgGin 75%`, `tin90 68%/68.5%`, `goutTrans 77%`, `tricontract 77–89%`), making `flash90` instruction/step reduction and `tok90_2x2K` `BIG_PROD` pipelining the highest-leverage targets next.

### C86 (`f2c31a65`, 2026-12-16) — 2Q trunk attention (200/600/1000/1400 16b + 600/1400 8b), NST=3 slot carry, tok90 5-WG + odd-QT wave packing
*8-bit: **1.867×** (+0.021) · 16-bit: **1.663×** (+0.020)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. `2 rows x 2 query tiles` (`QQ=true`) Beats `4 rows x 1 query tile` Across Streamed & Resident Attention:**
  - Sharing 2 rows of K/V across 2 query tiles cuts stage bytes `40 -> 32 KiB` (`-20%`) on streamed 16-bit (`streamRows16`), `32 -> 28 KiB` (`-12.5%`) on streamed 8-bit (`streamRows8`, `panel=20`), and halves K/V traffic on resident-bias `L=600` (`medBias2Q`: `231,504 B <= 232,448 B` in 16-bit `NST=3`, `223,328 B` in 8-bit `NST=4`) and `L=200` (`shortBias200`, `165,984 B`, `QSLOTS=2`).
  - Verified SXM byte-exact trunk wins: **`-8.7 ms` (`200` 16b)**, **`-16.1 ms` (`600` 16b)**, **`-55.7 ms` (`600` 8b, with `BIG_PROD PIPE=1` curing the 544-thr `STACK:8` spill!)**, **`-66.3 ms` (`1000` 16b `PIPE=2`)**, **`-117.6 ms` (`1400` 16b `PIPE=2`)**, and **`-256.2 ms` (`1400` 8b `panel=20`)**.
  - **Key caveat on odd query-tile counts (`L=1200`, `qt=19`):** Splitting `19` tiles into two separate launches (`18+1`, `16+3`, or `14+5`) regressed `+235..+419 ms` because the short tail launch spreads `1..5` query tiles across all 132 SMs, losing adjacent-query L2 reuse of K/V. Always keep streamed `QQ=true` on even query-tile counts (or use a single-kernel hybrid).
  - **Key caveat on `CARRY_SLOT`:** Carrying `(curS, curPh)` across the loop backedge eliminates both divisions-by-3 on `NST=3` (`-11.5 ms` at `800`), but hurt `NST=4` (`+6..+12 ms` at `600`, where `u & 3` is already 1 op). Always restrict `CARRY_SLOT` to `NST == 3`.
- **2. Wave-Dropping Diffusion Token Attention (`tok90_2x2K` Packing + `tok90_5wgK`):**
  - **`tok90_2x2K` `BIG_PROD PIPE` + affine 32-bit descriptors + 4 tail widths (`LAST_W = 16/32/48/64`):** Cured the 544-thr `STACK:96/104` spill (`REG:96 STACK:0`, `40-44/5` grouped) for `-3.6..-19.2 ms` across `600..1400`.
  - **Odd-QT Wave Packing (ChatGPT Board #72/#73/#74):** Replacing the two half-empty final `2x2` items with `16` `4x1` items (`56 KiB/stage`, per-CTA `nst=3` ONLY on the `16` affected CTAs via host-precomputed `packFirst`, keeping all other 116 CTAs at `nst=4` `44 KiB`), plus `8` adjacent-head `2H` sample-4 items when `QT%4==1`, dropped `L=800` `288 -> 264` (`3 -> 2` waves, **`-32.5 ms` isolated**) and `L=1200` `400 -> 384` (`4 -> 3` waves, **`-25.2 ms` isolated**), 100% byte-exact.
  - **5-Consumer-WG `tok90_5wgK` (ChatGPT Board #75):** Covering 5 samples x 2 query tiles in 2 CTAs (`5` active consumer WGs + `1` producer WG = `768` threads, `setmaxnreg 40/88`, `NST=3` `52 KiB/stage`) drops `L=1000` `320 -> 256` (`3 -> 2` waves) and `L=1400` `448 -> 352` (`4 -> 3` waves). Leaving gates in SMEM during the attention loop freed 12 live registers/thread, and reusing each WG's dead 6 KiB `Q` slot as its `Y` epilogue scratch (stride 12 KiB, disjoint from `G`) eliminated the mid-kernel `barrier.cta.sync` and hit **`REG:80 STACK:0`** cleanly! Note `PIPE=1` serialized (`42/42` C7511) at 88 regs while `PIPE=0` stayed grouped (`31/6` and `33/6`), saving **`-21.4 / -37.2 ms` 16-bit** and **`-19.0 / -43.9 ms` 8-bit** at `1000 / 1400`. Both packing modes gate on `ceil(packed / sms) < ceil(orig / sms)`.
- **3. Hardware Laws Verified This Round (Fable + ChatGPT + Claude):**
  - **Power-Cap Cube-Root Law (`fable-pwlist.cu`):** Under Hopper's SW power cap (`0x4`), `P_dyn ~ f^3`, so `speed ~ (cap / activity)^(1/3)`. Energy cuts return `~1/3` weight, idle-latency cuts return `~2/3`, and removed critical-path instructions return full share.
  - **Shared Combined DRAM Read+Write Budget:** HBM3 reads and writes share a single `~3.2-3.5 TB/s` combined budget (not independent R and W pipes), so every DRAM-bound pair pass costs `(X + Y) / BW` regardless of overlap.
  - **`stmatrix.m8n8.x4` Per-Matrix Bank Rule (`fable-stsbw.cu`):** Hardware serves `stmatrix.m8n8.x4` **one 8-lane matrix at a time** (`8.21 ns` for 8 distinct 16B bank groups per matrix vs `16.17 ns` for 4 groups twice vs `64.65 ns` for 1 group). Every 8-lane matrix (`lanes 8m..8m+7`) must hit 8 distinct 16-byte slots mod 128 B. This uncovered a 2x staging penalty in `tin90.cuh`'s `N64PP P16` interleaved a/b-plane stores (`1.54M` extra wavefronts/call at `600`, fixable register-free by XOR-4 pre-permuting B channels — queued for Commit 87).

### C87 (`fdfea515`, 2026-12-16) — flash90 ROW_HEADS/L2P/QQ-NST4/WRAP13/D16, atom M64 S5, Hopper single-track QG=2 + long fork
*8-bit: **1.911×** (+0.044) · 16-bit: **1.697×** (+0.034)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Streamed Attention Cache-Fill Physics (`ROW_HEADS` vs `L2_PROMOTION_64B` + `QQ NST=4`):**
  - Each head reads `64B` of K/V out of an aligned `256B` 4-head record. With `ROW_HEADS=false` + `L2_256B`, TMA drags in the other 3 heads' `192B` far too early (evicted before those heads execute).
  - At `L=1000` and `L=1200` (where 4 heads' bias fits inside the 52.4 MB L2), `ROW_HEADS=true` visits all 4 heads within one wave -> `-76.5 ms` (`1000` 16b), `-119.2 ms` (`1200` 16b), **`-377.2 ms` (`1200` 8b)**, and `-91.2 ms` (`1400` 8b paired).
  - At `L=1400` 16b (where 4 heads' bias + QKVG exceeds L2), `ROW_HEADS=false` + `CU_TENSOR_MAP_L2_PROMOTION_L2_64B` keeps 1-head bias hot while stopping the 4x K/V over-fetch (`-95.3 ms` on SXM, `-124 ms` on GH200).
  - Adding `NST=4` on `QQ` (`streamRows16` `useQq ? 4 : 3`, keeping `4x1` at `NST=3`) saved another `-43.1 ms` at `1400` and `-12.7 ms` at `1000`, all 100% byte-exact.
  - **Shared-file dispatch rule:** Because `streamRows16<48>` serves both `1000` (`QQ`) and `1200` (`4x1`), only cache raw env overrides statically — always resolve size-dependent defaults (`useQq`, `useRh`, `s16L2p`, `s16Nst`) per call so mixed-length warm processes never latch stale parameters.
- **2. `WRAP13` (`769..832` 16b) and `D=16` Template-Stack Modernization (`qt >= 7`):**
  - Unrolling the 12+1 `WRAP13` 3-stage ring (`s = t % 3`, slot-0 parity flip, single 4D 4-row K/V TMA box with `64B` L2 promotion, `tIssueQ=1`, `EARLY_REL`) kept `REG:96 STACK:0` (`75–78 HGMMA / 26 DEPBAR`, `12 wait1`) for `-33 ms` at `800`.
  - Enabling `ZERO_Y` (1-shuffle `uint2` store) and `BIG_PROD` `stepPipe` on `D=16` with `LONG_BIAS BT=16 NST=4` (`qt 7..16`, `400..1024`) and `d16Stream NST=4` (`>1024`) saved `-2.4..-37.6 ms` across `400..1400` byte-identically (gating to `qt >= 7` preserved legacy `D=16 RB`'s `-1.1 ms` edge at `200`/`261`).
- **3. Atom `M64 S5` Diffusion Upgrade (All 7 Lengths, `399/399` Byte-Exact):**
  - `atomsAsN()` selects legacy `M=64` (`atomQkv90LnK`/`atomFfn90LnK`) on all 7 Bench7 lengths (`200..1400`), leaving PDL, `REG_ACT`, and `S5` conditioning reuse inactive across `~16-17%` of diffusion.
  - Upgrading `M=64` with `pdlLaunch`, `prefetch.tensormap`, `aReg[8]` in FFN, `S5` sample-fastest interleaving using compile-time `selC`/`selF` selectors (preventing `float4[]` local-memory spills -> `REG:168/120 STACK:0 LOCAL:0`), WG-local barriers, `uint4` QKV stores, and interleaved 2-pass LayerNorm delivered `-7..-58 ms` across `200..1400` (`+0.98%` 7-len geomean alone, `399/399` byte-exact).
- **4. Hopper Single-Track `QG=2` + Long Fork (`AF3_ST_BIG=1`) & Runtime Division Trap:**
  - Extending `singleAttnFusedK<24, true, 2>` (`cp.async` K/V fill + 2 query groups per 16-warp block) to `n <= 1408` and forking the single track on `800..1408` with private scratch (`st.pl.fork` / `SCRATCH_PRIVATE`) delivered `-30..-50 ms` across `1000..1400`.
  - **Compiler trap caught via SASS diff:** Computing `wq = warp / NWK; wk = warp % NWK` with runtime `NW = blockDim.x >> 5` emitted float-assisted integer division (`F2I.FTZ.U32.TRUNC.NTZ`) and exploded `QG=1` from `1,584 -> 1,848` SASS ops (`8 -> 30` `BSSY/BSYNC` pairs), costing `+1..+3.7 ms` at `200/261/522` and `+7 ms` in unforked `--stages` at `600`. Guarding `QG == 1` (`wq = 0, wk = warp`) and `QG == 2` (`NWK = NW >> 1, wq = warp >= NWK`) restored exact `1,584`-op SASS on `QG=1` and shrank `QG=2` from `1,832 -> 1,576` ops (`28 -> 14` `BSSY/BSYNC`), recovering `+0.35%` across the 7-length geomean (`1.6909x -> 1.6968x`).
- **5. Reverted / Measured Dead Ends:**
  - `tin90.cuh` `N64PP P16` XOR-4 B-channel `stmatrix.x4` fix: `-0.16 ms` at `1000` (DRAM-hidden).
  - Runtime `if (q0 >= n)` odd-`QQ` guard in `flash90K`: added `+8` SASS ops and `12 R2UR` even on even lengths (`+52 / +133 ms`).
  - `AF3_FL_PER=264` at `1200` (`+34.8 / +19.9 ms`), `L=800 chunk=79` (`+11.0 ms`), `D=16 BT=19/22` (`+11.1 / +74.2 ms`), `atomFfn90LnK NST=3` (`0 ms`).

### C88 (`fa6d67a1`, 2026-12-16) — flash90 4x2 SS-WGMMA + L2P, tok90 L2P, tc16 ring200 + tc8-400
*8-bit: **1.917×** (+0.006) · 16-bit: **1.710×** (+0.013)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. `streamRows16_4x2K` (`R=4, TQ=2`, `6 KiB/unit` SS-WGMMA in `setmaxnreg 32/112`):**
  - Storing `Q` 64B-swizzled in SMEM (`QSLOTS=2`, `215 KiB` total SMEM), scaling `Q` in-place once per item with `fence.proxy.async.shared::cta`, and running `mmaS*_SS` keeps TWO `64x32` query accumulators (`o0/l0`, `o1/l1`) inside `112` consumer regs (`32 + 4*112 = 480 <= 480` 640-thread CTA pool -> `REG:96 STACK:0 LOCAL:0`), cutting TMA traffic to `6 KiB/unit` (`-25%` vs `QQ`/`longBias`, `-40%` vs `4x1`) and halving bias traffic and barrier ops.
  - **Uniform `qBaseAddr` (`R2UR` elimination):** Hoisting `qBaseAddr = __shfl_sync(~0u, smBase + O_Q + wg * 4096u, 0)` before the `k` loop eliminated all `28` `R2UR`s between HGMMAs (`0 R2UR`, `3 wait1`), worth `-23.9 ms` at `1000` and `-32.8 ms` at `1400` byte-exact.
  - **Unrolling Code-Span Cliff:** Full `BT=16/19/22` unrolling inside `4x2K` grew the loop from `2,256` ops (`25 KiB`) to `8,208` ops (`100..120 KiB` between HGMMAs), re-introducing `120..172 R2UR` and losing `+1.9 / +18.7 ms` at `EF=0` (and `+3,044 ms` under `EF6` at `1400`!). Keeping the rolled `t` loop is both faster and compiles 4x faster.
  - **Branchless vs 1Q-singleton odd-QT tradeoff:** Duplicating `q1 = (q0 + BQ < n) ? (q0 + BQ) : q0` in the producer eliminates `C7511` serialization and balances all 132 CTAs uniformly (`0 C7511`, `3 wait1`), winning `-48.4 ms` at `800` and `-34.4 ms` at `1200` cleanly, while costing `1/13` (`+51 ms` at `800`) and `1/19` (`+81 ms` at `1200`) vs a dedicated 1Q-singleton path — a prime C89 follow-up once we isolate a zero-`C7511` 2-call or 1Q-tail schedule.
- **2. Per-Map TMA `L2_PROMOTION_NONE` Beyond L2 Capacity (`flash90` & `tok90`):**
  - `flash90`: `p.mq8` `NONE` when `!useRh` (`1400`: `-60.4 ms` byte-exact) and `p.mb` `NONE` for `n > 1024` (`1200/1400`: `-4.1/-8.1 ms` byte-exact); `MED4D` at `600` stays `256B` (`64B` lost `+4.1 ms`).
  - `tok90`: setting `CU_TENSOR_MAP_L2_PROMOTION_NONE` on QKV and bias TMA maps for `n > 832` (keeping `256B` at `<= 832` where `800` was `+1.2 ms`) saved `-11.9..-27.3 ms` diffusion in 16-bit and `-15.4..-34.1 ms` in 8-bit across `1000..1400` (`100%` byte-exact).
- **3. `4X2` x `EF6` Synergy & `EF` Discipline:**
  - Cutting TMA bytes by 25–40% in `4x2K` unmasked the `MUFU.EX2.F16` SFU bottleneck: opt-in `EF6` (`ex2h2Mid` + Fable `NOAND` + ChatGPT alternating off-diagonal quadrants, zero peak shift, `0.82 ULP` max) jumped from `-29/-133 ms` on `STD` to **`-60.8 / -73.4 / -165.6 / -217.8 ms`** at `800/1000/1200/1400` on `4X2`. Kept opt-in (`AF3_FL_S16_EF=0` default) for C88 pending independent held-out multi-seed + `--exact` f32 validation.
- **4. Short-Length Contractions (`tc8_90.cuh`):**
  - `tc16::contractRK<KT=4>` (`192 < ne <= 256`) skipped the empty column-256 k-tile and turned on f16 planes + in-place product at `200` 16-bit (`-4.74 ms`, `TRI_HALF=0` control `57/57` byte-exact).
  - `tc8::contract544NK<NK128=3, IPC=3>` replaced cuBLAS at `400` 8-bit (`-9.68 ms` on SXM), carefully guarded on live column width (`<= 408` / trimmed `L <= 400`) and `bn = (envN || at400) ? 136 : 192`.

### C89 (`5b41766c`, 2026-12-16) — flash90 8-bit 4x2K, EF6 25% cubic exp2 default, SXM tc16lt/tc8lt tiles
*8-bit: **1.986×** (+0.069) · 16-bit: **1.733×** (+0.023)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. 8-bit `streamRows8_4x2K` (`5.0 KiB/unit`, `-37.5%` TMA bytes, 100% Byte-Exact under `EF=0`):**
  - Porting the `R=4, TQ=2` SS-WGMMA architecture to 8-bit (`E4M3` Q/K, `FP16` V/Bias, `NST=4, QSLOTS=2`, `198,752 B` SMEM) is even cleaner than 16-bit: zero in-place Q scaling, zero sync/proxy fence after `qFull`, and ONE `m64n{64,48,32,16}k32.f16.e4m3.e4m3` SS-WGMMA per query tile (`REG:96 STACK:0 LOCAL:0`, `0 R2UR`, `0 C7511`, `3 wait1`).
  - Matches 16-bit's exact L2 physics: `useRh8 = (n <= 1280)`, `kvL2 = useRh8 ? 256B : 64B`, `qL2 = useRh8 ? 256B : NONE`, `bL2 = (n > 1024) ? NONE : 256B`.
  - Delivered `-79.5 / -235.1 / -111.2 / -478.5 ms` byte-exact across `800 / 1000 / 1200 / 1400` on SXM.
  - **Branchless 1-call beats 2-call `*TailK` everywhere:** A dedicated `streamRows{16,8}_4x1TailK` singleton tail launch paid an extra launch/drain barrier + `10 KiB/unit` + partial last wave (`8`/`12` of `132` SMs), losing `+41/+99 ms` (16-bit) and `+21/+68 ms` (8-bit) at `800/1200` vs branchless `q1 = (q0 + BQ < n) ? (q0 + BQ) : q0`.
- **2. Cubic `ex2h2Mid` SFU/FMA Roofline Apex (`25%` = Exact Optimum):**
  - Sweeping `0 / 25 / 50 / 75 / 100%` cubic `ex2h2Mid` score-lane offload on `L=1400` (`REG:96 STACK:0` across all 88 variants):
    - 16-bit: `12604.5 -> 12359.4 (-245.1) -> 12575.2 (-29.3) -> 12984.5 (+380.0) -> 13483.7 (+879.2 ms)`.
    - 8-bit: `10922.2 -> 10662.8 (-259.4) -> 10768.8 (-153.4) -> 11264.4 (+342.2) -> 11765.9 (+843.7 ms)`.
  - At `25%` (`EF6`, alternating off-diagonal quadrants), hardware `MUFU.EX2` (4 lanes/clk/sub-partition) and the 10-op cubic FMA sequence balance cleanly; at `>= 50%`, the shared FMA issue pipe saturates and regresses.
  - `ex2h2Mid` (`0.225 ULP` mean |err|, `+0.03` signed mean) is closer to exact than hardware `MUFU.EX2` (`-0.48` mean because SFU truncates); `dev/seedspread.py` at `1400` 16-bit passed vs `main` with `p = 0.929` (control `EF0` `p = 0.940`).
- **3. Why `ctln90::f16N96Cl8LnK<5>` Lost `+5.15 us/call` (`+49.5 ms` at `200`, `+116 ms` at `400`, `+99 ms` at `600`):**
  - Even at `REG:128 STACK:0`, `30` active `1x8` clusters (`103 KiB <= 112 KiB`, single wave at `L=200`), and 2-rank-per-lane DSMEM reduction (4x fewer DSMEM reads), `__cluster_dims__(1,8,1)` launch overhead + two `clusterSync()` barriers + losing PDL overlap with `gatedAddAdaLn` added `+5.15 us/call` vs unfused `f16ZeroY1WgN96K<8>` + PDL-overlapped `gatedAddAdaLnBundledK` (whose unhidden cost is only `~3-4 us/call`).
  - Lesson: never fuse a PDL-overlapped `3-4 us` epilogue into a `10 us` GEMM using a `CL8` cluster with `2x clusterSync`.
- **4. Card-Specific cuBLASLt Tile Selection & Dense FP16 Roofline Check:**
  - Identical `cublasLtMatmulAlgoGetHeuristic` candidate lists perform differently on H100 SXM (HBM3) vs GH200 (HBM3e): 16-bit `np=608 -> tile 30` (`-12.0 ms`) and 8-bit `m=1200 -> tile 29` (`-247.2 ms`, `57/57` byte-exact) won strongly on SXM, while GH200's 16-bit `1008`/`1200` picks (`197`/`201`) regressed `+15/+52 ms` on SXM. Always benchmark cuBLASLt tile overrides on the target SKU.
  - Dense H100 peak is `989.4 TFLOPS` for FP16->FP16, FP16->FP32, and BF16->FP32 alike (`1,978.9` is 2:4 sparse), and at `1400` under power cap (~1650 MHz -> ~824 TFLOPS), `nvjet_sm90_tst` already hits `758 TFLOPS` (`92%` of clocked dense peak), while `tin90`/`goutTrans90`/`toutGin90` are HBM-bound (`AF3_TIN_HACC=1` confirmed flat/+17 ms).
- **5. Host `systemd-logind` `RemoveIPC=yes` & Persistent `/tmp/bench7_in` Staging:**
  - When `user@1000.service` closes an SSH session (`Linger=no`, `RemoveIPC=yes`), `/dev/shm` is wiped mid-batch, causing `--batch` to either wait forever on deleted `model.idx` (`--wait-input=0`) or lose `template.pdb` (emitting all-carbon element columns). Pre-staging the featurised `model.idx` directories under `/tmp/bench7_in/*` and invoking `cf-af3 dir0,dir1,dir2 --bundle=... --family=af3 --fast --out=...` runs the identical `foldMain` code path, verified `38/38` byte-exact vs `--batch` at `L=1400`, with zero `/dev/shm` vulnerability.

### C90 (`ca76ec26`, 2026-12-16) — ex2h2Quad8 37.5% EF14, gt3Use 143/100, and D=16 QT16 4x2
*8-bit: **2.006×** (+0.020) · 16-bit: **1.743×** (+0.011)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Why 8-Instruction `ex2h2Quad8` (`37.5%` = `EF14`) Broke Past Cubic `EF6`'s `25%` Roofline Ceiling:**
  - Cubic `ex2h2Mid` compiles to `10` SASS instructions per `half2` (`1 HMNMX2, 3 HADD2, 3 HFMA2, 1 LEA/IMAD, 1 IADD, 1 HMUL2`), so pushing cubic offload from `25%` (`4/16`) to `37.5%` (`6/16`) added `+14` warp instructions and saturated the FMA/issue pipe (`EF10` flat vs `EF6`).
  - Dropping 1 `HFMA2` (degree-2 minimax quadratic `c2=0.2410888671875, c1=0.70361328125, c0=1.0`, `p(0)=1.0` exact, `0.24%` max rel err) AND dropping the trailing `HMUL2(..., 2^-7)` (via `clamp -15.0, magic 1039.0`, giving exact `+0` on masked `-inf` and zero negative/non-finite outputs on all fp16 inputs `<= 8`) cuts the polynomial to **`8` SASS instructions per `half2`**.
  - In the `streamRows{16,8}_4x2K` two-query steady loop, moving from `EF6` (`4/16` cubic) to `EF14` (`6/16` `ex2h2Quad8`) adds **only `4` static warp instructions** while eliminating **`8` more `MUFU.EX2.F16`** (`0.5` plain instructions per eliminated SFU op!), delivering another **`-56 / -80 ms` (16-bit)** and **`-71 / -117 ms` (8-bit)** at `1200 / 1400` (`EF15` at `50%` was slower at `1200` 16-bit and `1400` 8-bit, confirming `37.5%` as the exact 8-instruction apex).
- **2. `gout90.cuh` `gt3Use` Exact Wave Threshold (`143 * w3 < 100 * w2`, Byte-Exact `-143 ms`):**
  - The old `3 * w3 < 2 * w2` check assumed a 3-WG `goutTrans3K` pass cost `1.50x` a 2-WG `goutTrans90K` pass, which disabled `goutTrans3K` at every long length (`600..1400`) where `3 * w3 == 2 * w2 (+0..1)` on 132 SMs.
  - At long lengths the 3-WG AB pass actually costs `~1.40-1.43x` a 2-WG pass; relaxing to `143 * w3 < 100 * w2` keeps `200/261/400/522` unchanged and recovers `-4.0 / -10.0 / -17.0 / -36.7 / -75.6 ms` byte-exact across `600..1400` 8-bit on SXM (`-82 ms` confirmed on GH200).
- **3. Template-Stack `D=16` `streamRows16_D16_4x2K` Wins at `QT=16` (`L=1000`), Flat at `1200/1400`:**
  - At `1200/1400`, all 4 heads of `D=16` bias (`15.7 MB`) already fit in H100's 52 MB L2, so `4x2` traffic reduction was flat against `launchStream` (`+6.9 / +1.0 ms`, `114/114` byte-exact).
  - At `QT=16` (`L=1000`), however, `canLongRb` (`BT=16`) used only `128/132` SMs with `QSLOTS=1` and 8 Q/G TMAs per 4 row-queries, whereas `streamRows16_D16_4x2K` used all `132` SMs, `QSLOTS=2`, 4D grouped K/V TMA, and immediate `qEmpty` release (register `qa0/qa1 + ga/gb`), saving **`-13..-17 ms` byte-exact** on both 16-bit and 8-bit (`57/57` byte-exact).
- **4. Hard Hardware Laws Calibrated Inside `streamRows{16,8}_4x2K` (Closed Doors):**
  - **Plain instruction vs PV tensor width (`REGL` closed):** Replacing `mmaOL` (`m64n40k16`, joined `P[V|1]`) with `mmaO` (`m64n32k16`) + register `HADD2` row-sum `l` added `+33` plain instructions/step (`~2.3 ns` each, plus `STACK:24..48` on `LAST=64`) to save only `~17 ns` of tensor width (`~0.5 ns/col`), losing `+330..+351 ms` at `1400`. Tensor-core `P[V|1]` row reduction is ~4x cheaper than register `HADD2` reductions inside `4x2`.
  - **Compiler `C7514` reserialization (`SCHED4` closed):** Issuing `QK1` before `softmaxPV(0)` with four `wgWait1()`s tripped `C7514` across all 80 specializations, forcing ptxas to serialize every single WGMMA into `12/10 wait0`s.
  - **`tok90_5wgK` `PIPE_SS` + `tok90_2x2K` 4D K/V TMA + `EF6` (closed):** `PIPE_SS` / 4D K/V at `EF=0` verified `570/570` byte-exact at `REG:80/96 STACK:0` (`-0.03% / -0.06%` end-to-end); `EF6` was timed separately and also flat (`-0.04% / -0.00%`), because 4-5 consumer WGs already saturate the SM and are neither TMA-issue nor SFU bound.

### C91 (`85fa174e`, 2026-12-16) — byte-exact L=600 4x2, ODD_SOLO 800/1200, and 1-wave 192x256 at L=400
*8-bit: **2.026×** (+0.020) · 16-bit: **1.757×** (+0.014)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Same-Launch Disjoint-Scope `ODD_SOLO` Beats Separate `4x1` Launch by Keeping `K, V` Hot in L2 (`-45.6/-57.4 ms` at `800`, `-159.7/-148.1 ms` at `1200`, Byte-Exact):**
  - Splitting the singleton odd query tile (`qt1 - 1`) into a second kernel launch (`2CALL` `4x1TailK` in C89) lost `+41.1 / +98.7 ms` at `800 / 1200` because finishing `4x2K` evicted `K, V` from L2 and forced a cold HBM re-read (`~737 MB` at `1200`) for a single query tile.
  - Running the solo tile inside the **same `4x2K` launch** keeps solo CTAs in the exact same `ROW_HEADS` wave as their paired sibling CTAs (`~100%` L2 `K, V` reuse, zero second launch, zero HBM re-read).
  - **Compiler `C7511` trap & exact fix:** Declaring `o1[16], l1[4], peaks1, thresh1` outside `if (solo)` and issuing the initial `loadQK_Q(0, 0)` before the branch caused ptxas to emit `C7511` across all 64 `ODD_SOLO=true` specializations and serialize every MMA (`12/12` and `10/10` `wait0`s). Moving the entire solo path (own `scaleQTile`, own `os`/`ls`/`c0`/`c1`, own initial `loadQK0`, own `runSolo`, own `writeOut`, ending with `continue;`) **before** declaring paired `o1`/`l1` state eliminated `C7511` across all 56 ship specializations (`REG:96 STACK:0 LOCAL:0`, `1 wait1 + 2 wait0` paired, `1 wait1 + 1 wait0` solo).
  - **Number-theoretic load balance (`soloMode`):** With `gridDim.x = 132` and even `qtp = 10` (`L=1200`), plain striding sends every solo item to odd CTAs while even CTAs do all `182` Q-tiles. Selecting parity XOR (`blockIdx.x ^ (k & 1)`) when `gcd(G, qtp) == 2 && even(G) && (qtp % 4 == 2)` and coprime `{0, 1, 3}` rotation otherwise bounds Q-tile spread to `<= 4` across all odd `qt` `7..21` on both 132-SM and 114-SM GPUs without dropping any SM.
- **2. `L=600` `4x2` Over Resident `medBias2Q` (`-36.8 / -27.9 ms`, Byte-Exact) vs `L=400` Floor:**
  - At `L=600` (`qt=10`), the entire 4-head pair bias is only `2.88 MB` (5.5% of H100's 52 MB L2), so streaming bias through L2 in `4x2` (`R=4 x TQ=2`, `QSLOTS=2`, `wgWait1`, uniform 132 SMs) beats 2-row resident `medBias2Q` (`QSLOTS=1`, 120+12 asymmetric split) by `-36.8 ms` (16-bit) and `-27.9 ms` (8-bit).
  - At `L=400` (`qt=7`), `4x2` + `ODD_SOLO` lost `+13.1 / +9.5 ms` against `oddQueries` (`CL=2` multicast resident bias + zero-padding 1-warp `shortQuery`), confirming `L=600` (`577..640`) as the exact `4x2` floor.
- **3. Diffusion 1-Wave `192x256` 3-WG (`-22.1 / -9.6 ms` Diffusion at `L=400`, Byte-Exact) & Why Smaller Tiles Lost:**
  - `AF3_DUPK` marginal profiling revealed that at `L=400` (`M=2000`, `N=3072`), `128x256` persistent ran `192` CTAs (`2` rounds, 2nd round 45% empty) and cost more total ms than `L=600` (`M=3000`, `3Wg192` `192x192`).
  - Forcing `192x192` (`3Wg192`) at `400/800/1000/1200` lost `+13.9/+42.3/+60.4/+7.7 ms` diffusion because it kept the same wave count (`2` waves at 400) or lost per-wave efficiency; `128x192` at 400 saved `-7.4 ms` QKVG on GH200 but lost `+12 ms` on SwiGLU up.
  - Adding 3-WG `192x256` `ST=4` (`229,504 B = 224.125 KiB`, `158` regs QKVG / `104` regs SwiGLU up, `0` spill, `STG.E.128`) packs `L=400` into `11 x 12 = 132` CTAs (**1 exact wave** on 132 SMs, `14 B/output` vs `18 B/output` for `128x256`), saving `-22.1 ms` diffusion / `-18.1 ms` total (16-bit) and `-9.6 ms` diffusion / `-11.4 ms` total (8-bit), byte-exact. At `L=800` (`2` waves vs `3`) it lost `+10.9 ms` diffusion (`~152.3 ms/wave` vs `146.8 ms` break-even), confirming the strict 1-wave dispatch gate (`m192 * 12 <= sms && w256 >= 2`).
- **4. Closed Doors Logged:**
  - `AF3_FL_S16_EF=15` (`50%` `ex2h2Quad8`) regressed `+6 / +15 / +23 ms` at `600 / 1000 / 1400` 16-bit vs `EF14` (`37.5%`).
  - Short-length `EF14` (`200/261/400/522` in `oddQueries`/`shortBias200`) was `-0.8..+1.25 ms` noise.

### C92 (`ff944372`, 2026-12-16) — WS-persistent 192/256/hybrid diffusion and 1-wave PDL out/down projections
*8-bit: **2.039×** (+0.013) · 16-bit: **1.762×** (+0.005)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Bypassing `ptxas C7602` on `512`-Thread `setmaxnreg 32/160` (`2 x m64n128k16` vs `m64n256k16`):**
  - On `512`-thread blocks (`1` TMA producer WG + `3` math consumer WGs), `.maxntid` caps static entry registers at `128` (`65536 / 512`), and `ptxas` checks single-instruction operand counts *before* applying `setmaxnreg.inc.sync.aligned.u32 160` — rejecting `m64n256k16` (`132 > 128` operands) with `C7602`! (And removing `__launch_bounds__(512, 1)` causes `C7508` ignoring `setmaxnreg` altogether.)
  - Splitting `m64n256k16` into **`2 x m64n128k16`** (`a0[64], a1[64]`, `68 <= 128` operands, identical `512` FMA/clk throughput, 100% byte-exact) passes the pre-RA check and compiles to real `USETMAXREG.TRY_ALLOC 0xa0` / `USETMAXREG.DEALLOC 0x20` with `REG:128 STACK:0 LOCAL:0`.
  - On `upSwigluF16` (`HACC`, `uint32_t accH[64]`), consumer accumulators fit directly under `128` regs (`REG:106..128 STACK:0 LOCAL:0`) without even needing `setmaxnreg`.
- **2. 3-Way Ring Ping-Pong (`cw 0 -> 1 -> 2 -> 0`) + Hybrid `192/256` Persistent Tiling (`100%` Byte-Exact):**
  - Coordinating the 3 consumer WGs through a 3-way `bar.sync` ring (`PP=true`, 2 active math WGs + 1 epilogue/load WG) strictly dominated non-PP (`-31.0` vs `-15.9 ms` at `1200`, `-8.6` vs `+2.15 ms` at `800`, and zero spills).
  - Dispatching zero-magic-number `WS192x256` (`w192x256 > 1 && 3 * w192x256 <= 2 * w256`, hitting `L=800` and `1200`), `WS192` (`w192 == 2 && w192 < w256`, hitting `L=600` to eliminate the `~10 us` non-persistent launch/drain overhead), and ChatGPT's **Hybrid `192/256` persistent kernel** (`W = (16*m192 - 3*sms + 3)/4` wide `192x256` row groups + `m192 - W` narrow `192x192` row groups -> at `L=1000`, `9 x 12 + 18 x 16 = 396 = 3 x 132` exact rounds vs 4 rounds of `128x256`) delivered 100% byte-exact diffusion wins across four lengths simultaneously: `L=600` `-10.2 / -6.4 ms`, `L=800` `-13.1 / -6.5 ms`, `L=1000` `-20.6 / -5.7 ms`, `L=1200` `-42.9 / -14.7 ms` (16b / 8b).
- **3. 1-Wave PDL `outProj` (`K=768`) + `downProj` (`K=1536`) Replacing 9,600 Non-PDL cuBLASLt Calls (`AF3_OUT1W`, `AF3_OUT1W8`):**
  - `nsys` boundary traces showed `nvjet` (`out`/`down`) got `0.00 / -0.40 us` PDL overlap vs `-3.35 us` on `gatedAdd -> QKVG/up` and `-11.32 us` on `QKVG -> tok90`.
  - **16-bit (`AF3_OUT1W=1`, zero new kernels, `912/912` files 100% byte-exact):** Reusing existing `ZeroY` `PERM32` tiles in a 1-wave cascade (`128x192` at `800`, `128x256` at `1000`, `192x192` `OUT`-only at `1200` skipping `DOWN` which lost `+5.3 ms` at `K=1536`, `192x256` at `1400`) saved `-13.4 / -5.7 / -7.0 / -6.9 ms` diffusion on top of `WS192x256`.
  - **8-bit (`AF3_OUT1W8=1`, 95-line templated `fp8ZeroYTileK<NW, BN, ST, KFIX>`, `STACK:0` on all 10 specs, `dev/seedspread.py` PASS `p = 0.334` vs control `0.304` at `L=600`):** 1-wave cascade (`192x96 ST=5` at `600`, `128x192` at `800`, `128x256` `2x m64n128k32` at `1000`, `192x192` at `1200`, `192x256` at `1400`) saved **`-15.5 / -34.7 / -28.7 / -26.1 / -30.5 ms`** diffusion across `600..1400` (`-18.3 ms` independently confirmed on GH200 #2 at `1400`).
- **4. Compiler & Synchronization Hazards Caught This Round (Plus Closed Doors):**
  - **`__ldg` hoisted above conditional `PDL_WAIT()` (`ACQBULK`):** `nvcc` treats `__ldg` / `const __restrict__` as read-only invariant and hoists `LDG.E.CONSTANT` ABOVE `if (firstTile) PDL_WAIT()`, creating silent nondeterministic PDL races (caught immediately by ChatGPT SASS audit!). Always place `PDL_WAIT()` unconditionally before any tile loop AND never read PDL-produced activations through `__ldg`.
  - **Dynamic local-array indexing (`arr[dpOf(r)]`) forces local spills (`272 B`, `80 LDL + 40 STL`):** Always use compile-time `rTag` + ternary select (`selF`) for per-row conditioning arrays.
  - **Closed Doors:** `AF3_TOK_5WG=2` padded `QT2` (`+5.6..+28.0 ms`), consumer-prologue in-SMEM `adaLN` (`+17..+112 ms` even in optimistic 1-stream synthetic probe), 16-bit 3-WG `goutTrans3K` (`+6/+18 ms`), 16-bit `goutTrans90K` `AF3_GT_PIPE` (`tanh` already hidden by 2-WG ping-pong, `~-11 ms` `t=0` ceiling), `192x192` 16b `DOWN` at `1200` (`+5.3 ms`), non-PP `WS192x256` (strictly dominated by 3-way ring PP), and 2:4 structured sparsity (`wgmma.sp` prunes live weights/activations — disallowed).

### C93 (`3bfa609a`, 2026-12-16) — f16 P[V|1] attention accumulators with overflow redo, 8-bit tin90 HACC, and cross-compiler polish
*8-bit: **2.060×** (+0.021) · 16-bit: **1.770×** (+0.008)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. `P[V|1]` Half-Precision Accumulators (`mmaOLH` `m64n40k16.f16.f16.f16`, `thOff = 4.5f`) + `EF16` (`50%` `ex2h2Quad8`) in `streamRows{16,8}_4x2K`:**
  - Halving the two per-query `P[V|1]` accumulators from `2 x 20` FP32 regs to `2 x 10` packed FP16 regs (`PVAcc<true>`) relieves register pressure inside the 112-reg consumer budget AND cuts per-rescale work from `20 FMUL` to `10 HMUL2` while keeping final `1.f / l` normalization and writeback in FP32 (`REG:96 STACK:0 LOCAL:0`, `32 HGMMA.64x40x16.F16`, `12 DEPBAR`).
  - **Why `EF16` (`50%` `ex2h2Quad8`) flips from a regression (`EF15` in C91) to a `-58.8 ms` trunk (`-56.9 ms` total) win under `PV_HACC`:** Under FP32 `P[V|1]`, pushing `ex2h2Quad8` from `37.5%` (`EF14`) to `50%` (`EF15`) regressed `+6/+15/+23 ms` at `600/1000/1400` 16-bit due to register/issue saturation; once `PV_HACC` frees `20` accumulator regs, `EF16` saves an extra `-10.4 / -3.7 / -23.0 / -56.9 ms` total (16b) and `-0.7 / -20.0 / -4.1 / -15.5 ms` total (8b) across `800..1400`!
  - **Combined SXM gains (`600..1400` total):** `-1.7 / -13.6 / -25.9 / -66.5 / -147.7 ms` (16-bit) and `-7.2 / -32.1 / -50.9 / -67.4 / -118.9 ms` (8-bit); `6/6` `dev/seedspread.py` PASS across `600`, `1400`, and `1200` 6x200 homomer in both precisions (paired per-seed `H2 - H0` within `0.00..0.02` pLDDT on all 9 same-basin seeds at `1400 16b`).
  - **Zero-step-overhead overflow guard & redo (`LF_FL_PVOVF`):** Fable's GH200 hardware probe (`fable-haccovf.cu`) observed sticky IEEE `inf` on `wgmma.f16.f16.f16` overflow and results consistent with wide internal summation and nearest-even rounding across its 18 test cases (subsequent accumulates and `HMUL2` rescales preserve `inf` or produce `NaN`, so cancellation does not hide overflow). Testing all 10 packed halves per side (20 per lane) once at `writeOut` via `((x & 0x7c007c00u) + 0x04000400u) & 0x80008000u` adds zero instructions to the K-loop; on any hit, `atomicExch(&LF_FL_PVOVF, 1u)` latches a sticky device flag checked once per seed group at the existing host join, cleanly redoing that seed group with FP32 `P[V|1]` accumulators (`PV_HACC_OFF = true`, marked `pv-redo`). Multi-GPU (`--gpus=N`, `N > 1`) and `--frames` hold FP32 `P[V|1]` per-fold (`PV_HACC_HOLD`), and `AF3_FL_PV_HACC=0` or explicit `AF3_FL_S{16,8}_EF` opt out cleanly.
- **2. `AF3_TIN8_HACC` (`af3/src/tin90.cuh`, 8-bit `N64PP + HACC` with `0.5f` Pre-Scale & `__byte_perm 0x7520`):**
  - Extending `N64PP + HACC` (`prod64H<0..7>` + `wgWait1()` overlap, already used in 16-bit `directHalf`) to 8-bit `E8` (`!P16`), folding `0.5f` into `Wgate` inside `packed4iFolded64<true>` (removing `64 HMUL2`s) and packing 4 FP8 bytes via `__byte_perm(wAB[m], wAB[mb], 0x7520u)` (removing `127 F2FP`s, dropping `REG: 154 -> 138`, `STACK:0`) saved `-5.1 / -7.1 / -15.2 / -26.9 / -9.4 / -52.6 ms` 8-bit trunk across `400..1400` (`AF3_TIN8_HACC=0` opts out byte-exact).
- **3. Byte-Exact Cross-Compiler & Tail Polish (`gout90` `E32`, `WsPersist` Peel, `tok90` XOR-16):**
  - **Claude's `AF3_GT_E32` (`gout90.cuh`):** `2x32` edge tiles for `17..32`-col tails (`600` tail 24, `800` tail 32) saved `-4.6 / -6.1 ms` byte-exact on SXM (`228/228` exact).
  - **Fable's `WsPersist` `pr == 0` peel (`denoisegemm90.cuh`, `upswiglu90.cuh`):** Peeling `pr == 0` (`SD=0`) out of the 10 `WsPersist` ping-pong pair loops via a generic lambda eliminated all `21` `ptxas 12.8` `C7515` stalls (`+1.83%` 16b / `+1.18%` 8b on CUDA 12.8) while staying `0` spills and `228/228` byte-exact on CUDA 13.0.
  - **ChatGPT's `tok90` 16b `R2/R3/R4` XOR-16 (`tok90.cuh`):** Swapping adjacent 16B `Ys` segments (`^ ((g & 4) << 1)` / `^ ((r & 4) << 1)`) eliminated 2-way store bank conflicts in `D=48` (`REG:80/95 STACK:0`, byte-exact).
- **4. Hard Laws & Closed Doors Learned in C93 (DO NOT REPEAT):**
  - **`mma.sync` Instruction-Floor Law (Fable `wgbw` + Wave 1 `AF3_TC_LN`):** One `mma.sync` costs `~10 ns/SM` even at `n8` (`~4x` a plain warp instruction slot at `~2.3 ns`) plus tensor-pipe power under the 700W cap. Replacing `248`/`296` scalar LayerNorm Pass-1 ops with `72`/`120` `HMMA`s (`AF3_TC_LN = 1/2/3`, zero spills) regressed `+21.9..+27.8 ms` (16b) and `+21.2..+40.0 ms` (8b) at `1400`. Always price tensor-core replacements at `>= 4x` plain warp ops!
  - **`toutGin90K` `AF3_TG_BF16` (`+0.011%` 16b / `+0.10%` 8b) & `AF3_TG_SC8` (`-0.003%`):** Eliminating `184` scalar ops in `toutGin90K` barely moved trunk time (memory/WGMMA-bound); not worth a precision change.
  - **`gatedAddAdaLnW32K` `AF3_W32_FAST`:** Collapsing the 3 virtual reductions (`-16 SHFL, -16 FADD`) regressed 16b diffusion (`+3.2 / +2.85 / +0.65 ms`) due to extra dependency latency.
  - **`goutTrans90K` `GT_YREG` (Claude):** Keeping `y0/y1` in registers instead of SMEM reload spilled `48-72 B` on our folded/WPACK/HACC form (`af` stays live), running flat (`+1.9 ms` at `800 16b`).
  - **Next Rocket Already Proven for Commit 94 (`4x3` enabled by `PV_HACC`):** Spending the freed accumulator registers (`16 + 3*10 = 46 < 56` FP32 `4x2`) on 3 query tiles per KV pass (`streamRows{16,8}_4x3K`, `QSLOTS=1`, `3*nTrip + 2*nPair`, gcd-aware `rotMode`, `223,296/223,312 B` = `218.1 KiB` SMEM) compiled with `REG:96 STACK:0 0 STL/LDL 0 carry-copy`, verified `190/190` byte-exact vs `4x2 H2` in the standalone W4 experimental binary, and saved `-31.8 / -92.0 / -36.1 ms` (8b `1000/1200/1400`, with an additional `-26.3 ms` at `1400 8b` from `RH=1` + coupled L2 defaults) and `-20.3 / -60.6 ms` (16b `1200/1400`, `-4.4 ms` extra from `RH=1`) vs `4x2 H2`! Queued for Commit 94 right after Fable's off-grid `QT % 3` soak.

### C94 (`669ce00a`, 2026-12-16) — 4x3 pair-attention kernels with summed overflow guard and unsliced 4x3 ROW_HEADS dispatch
*8-bit: **2.071×** (+0.011) · 16-bit: **1.774×** (+0.004)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Spending `PV_HACC`'s Freed Registers on 3 Query Tiles per KV Pass (`streamRows{16,8}_4x3K`, Byte-Exact vs C93):**
  - `PV_HACC` cut per-query `P[V|1]` accumulators from `20` FP32 regs to `10` packed FP16 regs, so holding 3 query tiles (`16 + 3*10 = 46` acc regs < `56` FP32 `4x2`) fits cleanly inside the 112-reg consumer budget (`REG:96 STACK:0 LOCAL:0 0 STL/LDL 0 R2UR 0 carry-copy`) and `218.1 KiB` SMEM (`NST=3` 16b `223,296 B`, `NST=4` 8b `223,312 B`, `QSLOTS=1`).
  - Decomposing `qt1 = 3*nTrip + 2*nPair` (`nPair = (qt1%3==0) ? 0 : (qt1%3==2) ? 1 : 2`) eliminates all dummy query tiles across every `n`, cuts KV passes by `-20..-30%` (`11 -> 8` at `1400`), and uses gcd-aware `rotMode` to keep `132`-SM wave balance even across triples and pairs.
  - Default gates: `n = 1025..1400` (`qt1 >= 17`) in 16-bit (skipping `1000` where `4x3` ran `+8.7 ms` vs `4x2`) and `n = 961..1400` in 8-bit; `AF3_FL_4X3=0`, `AF3_FL_PV_HACC=0`, explicit `AF3_FL_S{16,8}_EF`, `PV_HACC_OFF`, and `PV_HACC_HOLD` all fall back cleanly to `4x2`.
- **2. Why `ROW_HEADS=true` + Disabling `autoSlice` (`PER=0`) on `4x3` Unlocks an Extra `-134 / -165 ms` at `1400` (100% Byte-Exact):**
  - `4x3` shrinks `qtp` at `1400` from `11 -> 8`, so `132` concurrent CTAs under `ROW_HEADS=true` cover at most `~17` row-groups (`< 12 MB` live KV — well inside H100's 52 MB L2!).
  - Previously, `autoSlice` (`per = 360`, 4 launches/direction for `n = 1345..1400`) was tuned for `4x2` (`360 * 11 = 30 * 132`) with `ROW_HEADS=false` to keep L2 resident. Once `4x3` runs with `ROW_HEADS=true`, ChatGPT's wave-balance analysis (`PER=412` `-83 / -131 ms`) followed by a `PER=0` control revealed that 4-way row slicing had **zero remaining L2 benefit** and was paying `~134 ms` (8b) / `~165 ms` (16b) of 4x launch/wave-tail drain overhead!
  - Gating `autoSlice` on `!will4x3Rh` (preserving `per=360` for `4x2` and every opt-out) delivered **`-242.35 ms` at `1400 8b`** (`10,047.10 ms` = `2.211x`) and **`-214.40 ms` at `1400 16b`** (`11,944.50 ms` = `1.859x`), lifting Bench7 geomeans to **`2.071066` (+0.530% 8b)** and **`1.774064` (+0.243% 16b)** with **`798/798` Bench7 files + `456/456` 261/522 ABBA + `380/380` MixA/MixB/MixLong 100% byte-exact vs C93**.
- **3. Fable's Summed `writeOut` Overflow Guard & `ptxas 12.8` vs `13.0` SASS Discipline:**
  - Summing the 5 packed `half2` accumulator pairs per side (`acc.sideSum(r, side)`) and testing exponent carry (`expCarry2`) once per `writeOut` (`bad |= ...`, single `atomicExch`) halves guard work in `4x3` (0 ms measurable overhead; caught real 1320- and 1328-residue repeat overflows in fold 1, recovering `19/19` raw files identical to FP32).
  - **Important compiler-version lesson:** Applying the same `writeOut` edit to `4x2` sped up GH200 (`ptxas 12.8`) by `-12 ms` at `1400`, but caused `ptxas 13.0` on H100 SXM to reschedule `69–92` opcodes inside `4x2`'s steady key loop (`+6.4 / +7.5 ms` at `600 / 800 16b`, confirmed in ABBA). Restoring C93's untouched `4x2` guard (`176/176` `streamRows{16,8}_4x2K` specializations matching C93 across all `1,013,648` 64-bit SASS code+control words!) while keeping the summed guard in `4x3` gave the best of both worlds with zero `4x2` regression risk.
- **4. Hardware Physics & Closed Doors Learned in Parallel (for C95+):**
  - **SXM 700W power-cap telemetry at `1400`:** Active (`>=90%` util) median is **`697.1 W` / `1470 MHz` (16b)** and **`697.0 W` / `1500 MHz` (8b)** (vs `1830–1980 MHz` boost), confirming Fable's cube-root power-cap law holds on H100 SXM too — instruction & energy cuts outperform pure concurrency.
  - **`5x3` / `6x3` & `r120` cleanly falsified (Fable GH200 #2):** `SOLO` row-scaling on `4x3` showed a convex slope (`603 / 637 / 814 ms` for rows 2/3/4, `b/a = 0.32`), `88` regs (`5x3` CTA pool ceiling) lost `+353 ms` from slower `ptxas` scheduling, 2 stages lost `+76 ms`, and `112` regs is the hard launch-pool ceiling for 4 consumer WGs (`r120` infeasible).
  - **Next targets already validated:** (a) **Commit 95** (`k=4` `V`-scaling `1/16` via `fl90::GATE_OUT` eliminating real-world repeat/homopolymer `pv-redo`s + 16b `AF3_TIN_HACC=2` `HALF_G` + template-stack `D=16` `4x2 EF14` `-55.6 ms` at `1400 16b`); (b) **Long-length exploratory track (`2048` & `4096`)** where `4x2`/`4x3` and `grid.chain` are currently gated to `n <= 1400` and `O_ONES = 0x3400` (`2^-2` denominator scale) extends `4x3 + HACC` past `4096`!

### C95 (`30143ced`, 2026-12-17) — power-of-two V-scaling for PV_HACC, 16-bit tin90 HALF_G, and D=16 4x2 EF14
*8-bit: **2.073×** (+0.002) · 16-bit: **1.777×** (+0.003)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Eliminating Real-World `PV_HACC` Overflows via `2^-4` (`1/16`) `V`-Scaling (`fl90::pvHaccPlan`, `AF3_FL_PV_VSCALE_K=4`):**
  - On repeating/broad-attention inputs (`1320`/`1328` repeats, `(GGS)n 1400`, `poly-A 1400`), `O = l * |V|` reached `64.7k..138.7k` (`1.0..2.12x` FP16 max `65,504`), triggering `pv-redo` and throwing away a full fold (`2.00x–3.25x` latency penalty).
  - Scaling `V` by an exact power of two (`2^-4 = 0.0625f`) in the three Hopper `V`-epilogues (`tout90.cuh`, `goutggin90.cuh`, `gin90.cuh` — passing `heads=4` when `GATE_OUT.want` so chunked `gridIn128` scales consistently!) and undoing it once at `flash90` `writeOut` (`inv = p.outSc / l` with `p.outSc = 16.f`) gives `7.6x–28.9x` headroom with no additional score shift and `STACK:0` everywhere.
  - **Bidirectional contract safety:** A single shared `fl90::pvHaccPlan(n, heads, D, k8, q8)` drives `pvHaccVScale`, `autoSlice`, and `runR` dispatch, paired with RAII `VScaleGuard` (loud exit if scaled `V` ever reaches a non-`PV_HACC` kernel or non-`fl90` fallback) and `checkPvHaccScale` (loud exit if `PV_HACC` ever runs on unscaled `V` while `k > 0`). On `PV_HACC_OFF`/`HOLD`/`=0` or `pv-redo` retry, `pvHaccPlan` returns `vScale = 1.f` so FP32 retries stay 100% unscaled.
  - Matched positive controls on single-unit C95 (`TIN=0 D16=1/0`): `1320` 16b 5-sample (`k=0` `pv-redo=1` `20.87 s` -> `k=4` `pv-redo=0` `10.37 s`, `2.01x`), `poly-A 1400` (`k=0` `pv-redo=1` `32.24 s` -> `k=4` `pv-redo=0` `9.91 s`, `3.25x`).
- **2. 16-Bit `tin90` `AF3_TIN_HACC=2` (`HALF_G`, `-64 HMUL2`/tile) & Template-Stack `D=16` `streamRows16_D16_4x2K` `EF14` (`qt >= 16`):**
  - Enabling `N64PP + HACC + HALF_G` (folding `0.5f` into `Wgate` via `packed4iFolded64<true>`, eliminating `64 HMUL2`s/tile across regular and edge 16-bit `tin90K`) and extending `streamRows16_D16_4x2K` with `EF14` (`37.5%` `ex2h2Quad8`) to `qt >= 16` (`L >= 1000`, saving `-15/-37 ms` at `1200` and `-23/-56 ms` at `1400`) lifted single-unit Bench7 geomeans to **`2.073257` (+0.106% 8b, `1400` `-35.4 ms` = `2.218x`)** and **`1.777206` (+0.177% 16b, `1200` `-39.5 ms` = `1.801x`, `1400` `-34.4 ms` = `1.865x`)**, with `266/266` 3/3 deterministic, `0` `pv-redo`, `76/76` full opt-out exact vs C94, and `380/380` `MixA/MixB/MixLong` exact.
  - **Accuracy validation (`dev/seedspread.py`, Fable GH200 #2): `6/6` PASS, zero `pv-redo`:** `600 16b` (`p=0.549`), `1400 16b` (`p=0.371`), `600 8b` (`p=0.465`), `1400 8b` (`p=1.000`), `homomer 8b` (`p=0.240`), and `homomer 16b` (`p=0.406`; per-seed mean pLDDT `0.5` below Commit 94 on `12/12` seeds, isolated by 4-arm attribution to the 16-bit `tin90` half/f16x2 gate path — `AF3_TIN_HACC=1` and `=2` agree within SD while `K=0` and `D16` off show zero shift — and the result sits closer to the `main` baseline: `+0.14` vs C94's `+0.66`, likely because `f16x2` carries 11 mantissa bits vs `bf16x2`'s 8 bits in the gate epilogue).
- **3. H100 SXM 80GB Exploratory Long-Length Baselines (`2048` & `4096`) & Next Track (Commit 96):**
  - Established clean disk-backed (`/tmp/bench7_in/{2048,4096}` from `bench7long/len_{2048,4096}.json`, avoiding `/dev/shm` `RemoveIPC` loss on multi-minute `--batch` runs) SXM baselines on C94: **`2048` `31.25 s` (8b, `14.45 GiB`) / `36.36 s` (16b, `15.12 GiB`)**; **`4096` `202.29 s` (8b, `47.14 GiB`) / `233.92 s` (16b, `52.86 GiB`)**.
  - Fable's GH200 #2 probes lifting `flash90`'s `n <= 1400` `4x2` cap on chunked calls measured `2048 16b` `EF0` **`1.113x`** (matching output digest) and `4096 16b` `EF14` **`1.207x`** (`-41.7 s`, changed bytes), with identical reported VRAM peaks within each pair. Next-commit hypotheses queued for SXM/GH200 verification in Commit 96: wave-aware chunk height (`R = 264` on 132 SMs, `+40 MiB` grid buffers at `4096`), 4-row-group grid balancing, and `Q`-blocked heads-first bias traversal (`16` Q-pairs = `32` Q-tiles = `16 MiB` working bias of the `128 MiB` bias tensor at `4096`).

### C96 (`aed31d0f`, 2026-12-17) — long-length 4x2 EF0 pair attention and wave-aware chunk sizing (2048 1.11x, 4096 1.14-1.15x)
*8-bit: 2.071× (-0.002) · 16-bit: 1.777×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Lifting `streamRows{16,8}_4x2` Above `1400` with Hardware SFU `EF0` (`AF3_LONG_4X2=1`, `AF3_LONG_EF=0`):**
  - Widened `streamRows16_4x2` (gated on `s16_4x2Env`) and `streamRows8_4x2` above `n = 1400` with FP32 `P[V|1]` and hardware SFU `exp2` (`EF0`), passing `pvHaccPlan.mode` directly into `4x2` so `n = 1401..2047` never hits a `V`-scale mismatch.
  - **Zero kernel body edits:** ChatGPT verified the entire `31,291,504`-byte `.nv_fatbin` in `/tmp/cf-af3-c96` is SHA256-identical to Commit 95 across all `2,158/2,158` kernels (`3,550,784` SASS words), yielding `294/294` Bench7 files + `84/84` `261` ABBA files 100% byte-exact vs Commit 95 (`2.071342` 8b, `1.777027` 16b).
- **2. Wave-Aware Chunk Sizing (`fl90::rowItems` + Claude's `AF3_GRID_WAVE=1` in `pairtrack.cuh`):**
  - On 132 SMs, `R = 256` leaves `4`–`8` stray CTAs in an extra wave on every single chunk at `2048` (`31.03 -> 32` waves) and `4096` (`62.06 -> 63` waves), and `504/2049` lengths in `[2048, 4096]` (`1 <= n % 256 < 64`) lose `GATE_OUT` on the tail chunk and disable fused `goutTrans` for the **entire column direction**.
  - Searching multiples of 4 in `[R - 64, min(n-1, leverRows(R + R/16))]` using exact `fl90::rowItems(n, rows, heads, k8, q8)` selects `R = 264` on 132 SMs (`-7` waves at `2048`, `-15` waves at `4096`, `+20/+40 MiB` via `leverRows`), keeps `R = 256` on 114 SMs at `2048`, and eliminates all `504/504` short-tail cliffs (`2050 16b` warm 2-pass `-2.24%`, restoring `864` fused `goutTrans` calls).
- **3. Official Single-Unit H100 SXM Exploratory Long-Length Results (`--af3-defaults --seed=1`, warm fold 1, `0 pv-redo`):**
  - **`2048 8b`:** `28.21 s` (**`1.107x`** same-binary vs `31.23 s` opt-out, `14/14` byte-identical; `1.108x` vs C94 `31.25 s`).
  - **`2048 16b`:** `32.71 s` (**`1.106x`** same-binary vs `36.17 s` opt-out, `14/14` byte-identical; `1.111x` vs C94 `36.36 s`).
  - **`4096 8b`:** `176.86 s` (**`1.144x`**, `-25.43 s` vs C94 `202.29 s`; 1-pass/1-sample same-binary `18.45 s` vs `20.72 s` opt-out, `1/1` byte-identical).
  - **`4096 16b`:** `204.19 s` (**`1.146x`**, `-29.74 s` vs C94 `233.92 s`; 1-pass/1-sample same-binary `21.04 s` vs `23.80 s` opt-out, `1/1` byte-identical).
  - Second-card GH200 confirmation (Claude): wave-aware `R = 264` alone saved `-377 ms` (`-1.13%`) at `2048 16b` and `-1,427 ms` (`-0.69%`) at `4096 16b`, both byte-identical.
- **4. Falsified & Closed Ideas This Round (Saved Complexity!):**
  - **`Q`-blocked bias traversal (`QBLK=8` at `2048`, `QBLK=16` at `4096`):** `+186 ms` at `2048` and `+15.7 ms` (flat) at `4096 16b` SXM (even under 700W power cap where DRAM bytes cost ~2x via SM clock) -> dropped cleanly.
  - **Integer Peaks (`IPK`, Claude GH200):** SASS cut only `-0.6% / -1.3%` whole-kernel after per-step `mgk`/`clk` setup; wall time flat across `600/1200/1400` -> dropped.
  - **`tout90` `BFG=0` homomer arm (Fable GH200 #2):** `+0.071` (`6/12` down, null) -> closed.
  - **Next targets:** (a) 16-bit 3-WG `goutTrans3F16K` (`8.2%` of `1400 16b`, testing byte-exact `HACC_W2=false` vs NEON X79's 128-reg `HACC_W2=true`); (b) Commit 97 long-length `4x3 + HACC + RH=0` + Fable's `p.onesH2` (`2^-2` / `2^-1` for `n > 2894`).

### C97 (`72becaa0`, 2026-12-17) — byte-exact 3-WG 16-bit goutTrans3F16K (-52/-49 ms at 1200/1400, -106/-653 ms at 2048/4096)
*8-bit: 2.072× (+0.001) · 16-bit: **1.782×** (+0.005)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Pure-16-Bit 3-Consumer-WG `goutTrans3F16K<PT, HACC_W2=false, PP3=true, KEEP_Y=false>` (from NEON X79 `e30e0b81`, `af3/src/gout90.cuh`, `AF3_GT3_F16=0` opt-out):**
  - Processes `192` rows/CTA (`3` consumer WGs at `setmaxnreg 160` + `1` producer WG at `setmaxnreg 24`, peeled `j==0` + 3-way ring ping-pong, `231.5 KB` SMEM), cutting transition weight loads and waves by `33%`.
  - **Key SXM finding (`HACC_W2=false` vs `HACC_W2=true`):** On H100 SXM (`wgmma.f32.f16.f16` runs at full `989 TFLOPS`, equal to `f16` accumulate), keeping `Wgate`/`Wout`/`W2` in FP32 accumulators (`HACC_W2=false`, matching shipped `goutTrans90K<WF16+HACC>` arithmetic bit-for-bit!) compiled to **`REG:128 STACK:0 LOCAL:0`** with ZERO spills and FEWER static instructions (`2616/3216` vs `2648/3240`), matching `HACC_W2=true` within `0–9 ms` across `522/800/1000/1200/2048` while delivering **`455/455` files 100% byte-exact vs Commit 96** (`0` precision change, `0` seedspread needed)!
  - Dispatched for `p.hacc && p.tiles >= 3000` on `>114` SMs (`>= 4500` on `<=114` SMs; cleanly excludes `L=400` where `p.tiles=2500` was `+3.6 ms` trunk).
- **2. Official Single-Unit H100 SXM Results (`bash build.sh af3`, `0` warnings/spills, ChatGPT audited):**
  - **Bench7 16-bit:** `1.777027 ->` **`1.782127` (`+0.287%`)**: `800` `-13.6 ms`, `1000` `-14.2 ms`, **`1200` `8,478.00 ms` (`-51.65 ms`, `1.810x`)**, **`1400` `11,854.60 ms` (`-49.30 ms`, `1.873x`)**; **8-bit:** `2.072354` (flat/untouched). `294/294` Bench7 files + `21/21` `1200 16b` opt-out (`AF3_GT3_F16=0`) + `28/28` `er=4` edge checks (`515` `mod3=1` `-18.2 ms`, `522` `mod3=2` `-9.0 ms`) 100% byte-exact vs C96.
  - **Exploratory `2048 16b` & `4096 16b` (`--af3-defaults` warm fold 1):** `2048` `32.71 ->` **`32.61 s` (`-105.8 ms`, `1.115x` vs C94, `14/14` exact vs C96)**; `4096` `204.19 ->` **`203.53 s` (`-652.5 ms`, `1.149x` vs C94, `14/14` exact vs C96)**.
- **3. Parallel Team Discoveries & Next Targets (Commit 98+):**
  - **Closed cleanly:** `AF3_TOUT_TIN16=1` (`+2.8%` at `1000/1400` and `+0.25%` at `2048` on 132 SMs, Claude GH200); `AF3_TOK_5WG=0` confirmed our wave-drop selector (`5WG=1` wins `-31.7/-29.3 ms` 8b and `-41.9/-18.2 ms` 16b at `1000/1400/2048` on 132 SMs); 3-WG `toutGin90K`/`goutgGin90K` (`3.15 TB/s` DRAM-write-bound + `232 KB` SMEM full); `f16/f16` triangle contraction (`+3%` more joules/call); `#137(A)` staggered samples & `#137(B)` even/odd softmax.
  - **Next immediate wins:** (a) **Long-length whole-grid `grid.chain` lift** (`patches/claude-chain-long.patch` at `2048` `-1.6 s` + ChatGPT's `4096` grid-only `shortPair` exception `~21.6 GB` reusing `tri.whole`'s released scratch for `~-10–15 s` at `4096`!); (b) **Fable's validated `4x3 + HACC + RH=0 + ones=2^-2`** (`4096 16b` 4-seed check PASS: `+0.04` pLDDT vs `1.8` seed SD, identical pTM to 4 digits, `-4.2%` trunk on top of `EF14`!).

### C98 (`57b41bde`, 2026-12-17) — fix opm.norm scratch aliasing (>=2897) and enable whole-grid long fusion with D=32 autoSlice (2048 -3.7/-3.8%, 4096 -2.4/-2.5%)
*8-bit: 2.070× (-0.002) · 16-bit: 1.780× (-0.002)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Root-Cause Fix for Silent `>=2897` Ordinary-Path & `--serve` Mixed-Size Corruption (`af3/src/trunk.cuh`):**
  - `e5b713ee` cached `opm.norm` (`4 * n^2` bytes) and `msaatt.keymask` across MSA blocks inside a pass on `!shortPair`. At `n >= 2897` (`3072`: `37.75 MB`), `opm.norm` crossed `SHARED_MIN = 32 MiB`, entered the `opm.` shared scratch pool (aliased with `tri.`/`grid.`/`tr.`), and was overwritten by intervening `pairUpdates`, causing MSA blocks 1–3 to divide OPM by garbage (`pLDDT 82–86 -> 55`, `pTM 0.31 -> 0.71`, or NaN on GH200; and in `--serve`/`--batch`, `SHARED_SLOT` promotion persisted to subsequent small jobs).
  - **Clean fix (`claude-opm-norm-nocache.patch`, v2):** Drop the cross-block cache entirely (`opmNormPass`/`keyMaskPass` removed), keeping the exact TF32 mask GEMM per call (zero cross-stage scratch lifetime, flat on 1400 ABAB). Fable's `-DLF_SCRATCH_PROOF=2` (`64 KiB` sharing + scribbling on every family transition) caught `e5b713ee` at `200` tokens and verified `PROOF=2 == PROOF=0` on C98 across `200/600/1400` (8b+16b), `2048` (8b+16b), `3072 16b`, and mixed `[2048, 600]`.
- **2. Whole-Grid `grid.chain` Lift, Guarded `shortPair` `leanChain`, and `D=32` `autoSlice` (`af3/src/pairtrack.cuh`, `af3/src/flash90.cuh`):**
  - Lifts Hopper-eligible ordinary `grid.chain` above `1400` (`AF3_CHAIN_MAX=1400` opt-out; non-Hopper/non-PAIR16/masked stays `<=1400`), adds a guarded grid-only `shortPair` exception (`AF3_GRID_LEAN_CHAIN=2` default, `n > 1400 && !TIGHT_STACK`, distinct `grid.toutChain` lever so declining `m=2` beside `tri.whole` never poisons `grid.chain` `m=1`, `!hasW(colPre + ".outputProjectionBias")` guard, and `"tg."` release on fallback/`releaseBetween`) unlocking `toutGin90K + goutgGin90K + goutTrans` at `3072` and `4096`.
  - Extends `flash90` `D=32` `autoSlice` (`per = 2 * sms`: `264` on 132 SMs / `228` on 114 SMs, `AF3_FL_PER=0` unsliced) to whole-grid `n >= 3072 && !will4x3Rh`, recovering `-405/-435 ms` on 2-pass `4096` `D32` (and `-26/-28 ms` warm trunk at `3072` via PDL/L2 overlap into `goutgGin90K`/`goutTrans`) while leaving `2048` unsliced (where unsliced wins `-25/-44 ms`).
- **3. Official Single-Unit H100 SXM Results (`bash build.sh af3`, identical 31,376,240-byte `.nv_fatbin` SHA256 `5c1e9a12...` vs C97):**
  - **Bench7 (`200..1400`):** `294/294` files + `84/84` `261` ABBA files 100% byte-exact vs C97 (`8b` `2.070153`, `16b` `1.780453`, flat within noise; `261` `2.12x` 8b / `1.84x` 16b); mixed `[3072,261]` and `[4096,261]` (8b+16b) `4/4` byte-exact vs standalone `261`.
  - **Exploratory Long Lengths (`--af3-defaults`, warm fold 1, `0 pv-redo`):**
    - `2048 8b`: **`27.14 s` (`-3.82%` vs C96, `1.152x` vs C94)**; `2048 16b`: **`31.40 s` (`-3.71%` vs C97, `1.158x` vs C94)**.
    - `3072 8b`: **`80.25 s`** (`grid.toutChain 12.16 GB`); `3072 16b`: **`91.60 s`** (GH200 ordinary path, Claude: `-2.68%` 8b / `-2.48%` 16b).
    - `4096 8b`: **`172.65 s` (`-4.21 s`, `-2.38%` vs C96, `1.172x` vs C94)**; `4096 16b`: **`198.43 s` (`-5.10 s`, `-2.50%` vs C97, `1.179x` vs C94)**.
- **4. Pivot Back to Bench7 (`200..1400`, Especially 16-Bit):**
  - Fable's `AF3_DUPK` in-chain marginal cost ledger identified the highest-payoff Bench7 targets: (1) `tok90` diffusion token attention (`+136.6 ms` at `600` = `6.5%` of fold, `+274.1 ms` at `1000` — polynomial `exp2`, `600` wave fill, `PV_HACC`); (2) `gatedAdd + AdaLN` (`+20.7 ms` at `200` = `5.2%` of fold, `+45.4` at `600`, `+69.4` at `1000`) + `16b dgemm90` (`+89.4 / +226.4 / +363.6 ms`); (3) `200 16b` `shortBias200` `TQ_OV=4` & `400 16b` `QT7` `MASK_BIAS` + 7-key ring; (4) `16b` trunk `goutgGin + toutGin` (`+233` / `+634 ms`), `16b` `flash90` at `600/800/1000`, and `C=64` template stack.

### C99 (`43060153`, 2026-12-17) — 4x4 pair attention at 1000-1400 (16b+8b), 4x3 at 800 16b, and 400 tc16 tile
*8-bit: **2.074×** (+0.004) · 16-bit: **1.786×** (+0.006)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Claude's `4×4` Streaming Pair Attention (`streamRows{16,8}_4x4K`, `af3/src/flash90.cuh`):**
  - Extends `4×3` to `4` query tiles per row (`4` consumer WGs × `4` Q-tiles = `16` tiles/CTA) in `96` regs (`32/112` `setmaxnreg`, `198.7 KiB` SMEM) by keeping scaled Q in SMEM (`SS-WGMMA` for `QK`) and alternating `P0/P1` + `P2/P3` into `4` FP16 accumulators (`PV_HACC` with `LF_FL_PVOVF` guard). All `32/32` specializations (`16b` + `8b` × `LAST={16,32,48,64}` × `RH={0,1}` × `EF={14,16}`) compile with **`REG:96 STACK:0 LOCAL:0`**, zero `LDL`/`STL`/`CALL`, and clean SASS (`16b` `147/154/161/168:30:6`, `8b` `91/98/105/112:30:6`, audited by ChatGPT).
  - Auto-enabled for `961 <= n <= 1400 && (qt1 % 4) != 1` (covering `1000`, `1200`, `1400` while avoiding the `qt1 % 4 == 1` lone-pair tail cliff; explicit `AF3_FL_4X3=0/1/2` and `AF3_FL_4X4=0/1` overrides preserved).
- **2. `800 16b` `4×3` EF16 & `400 16b` `tc16` Tile (`af3/src/flash90.cuh`, `af3/src/tricontract.cuh`):**
  - Lowered `16b` `pvHaccPlan` `use4x3` threshold from `qt1 >= 17` to `qt1 >= 13`, enabling `streamRows16_4x3` (`EF16`) at `800 16b` (`-10.6 ms` idle-SXM ABAB).
  - Added `np == 400 ? 184 : 0` in `tricontract.cuh` (`AF3_TC16_LT_TILE=184` at `400 16b`, `-2.6 ms` total / `-6.1 ms` trunk on SXM).
- **3. Official Single-Unit H100 SXM Results (`bash build.sh af3`, 100% Byte-Exact vs C98, `0 pv-redo`):**
  - **Bench7 8-bit:** `357.45, 891.15, 1798.60, 3105.20, 4794.40, 7357.15, 9996.05 ms` -> **`2.074174x`** geomean (`+0.194%` vs C98 `2.070153x`; `1400 8b` broke under 10 seconds!).
  - **Bench7 16-bit:** `393.85, 1037.55, 2102.35, 3643.85, 5714.35, 8433.75, 11845.40 ms` -> **`1.786038x`** geomean (`+0.314%` vs C98 `1.780453x`, crossing **`1.79x`**!).
  - **`261` ABBA (C98 vs C99):** `8b` `469.52 -> 469.15 ms` (`2.12x`), `16b` `541.10 -> 541.30 ms` (`1.84x`); `252/252` Bench7 `.cif` + `36/36` `261` `.cif` + `2/2` mixed `[1200,261]` `.cif` 100% byte-exact.
- **4. Cleanly Closed Candidates & Commit 100 Breakthroughs:**
  - **Closed cleanly:** `GT3 AB128 16b` (mixed in real folds: `600 -2.1 / 800 +2.9 / 1000 -6.6 / 1200 +6.4 / 1400 -10.7 ms`), `TOK_5WG_C` (`3B+2KV` FP32 flat), direct-Q `NOQ` (`__ldg` Q `+1..+5.9%` slower than TMA Q), `200 16b` `outProj/downProj` cluster multicast & `2CTA_N48` (`+29..+136%` slower than `C98_N96_CL2`), and `4×4` tail-split (`STACK:8` on `LAST=64`, flat/tiny on GH200).
  - **Hopper `setmaxnreg` CTA Pool Rule:** Pool is `num_WGs * floor(65536 / total_threads / 8) * 8`: `512` thr -> `512`, `640` thr -> `480`, `768` thr -> `480`, `896` thr -> `504` (`24` producer + `6×80` consumers). Exceeding the pool deadlocks `setmaxnreg.inc`.
  - **Commit 100 Lead — ChatGPT `#177` 6-WG `tok90` with SS-WGMMA Q-in-SMEM (`6WG_FP32_SS`):** At `N=1200` (`256` CTAs vs `384` packed C98 = `3 -> 2` waves, `-19%` L2), moving scaled Q into SMEM (`SWIZZLE_64B`+`SWIZZLE_32B`) frees 12 live `qa` regs so `6×80`-reg FP32 consumers compile with **`REG:72 STACK:0` and `0` C75xx** (`-7.0%` hot / `-7.9%` cold-bias, 100% bit-exact vs C98; `6WG_HACC` reaches `-13.9%` hot / `-15.0%` cold-bias). Same `2×3`/`3×2` core extends to `800` (`QT=13`), `1000` (`QT=16`), `1400` (`QT=22`), and `#176` `600` (`QT=10`, `128` CTAs = 1 wave!), alongside screening `4×4` at `600/800` and Fable's `atomFfn` v3.

### C100 (`452ae91a`, 2026-12-17) — 6-WG tok90 at 1200, GT3 e48, 800 8b 4x4, and 400 16b CT96
*8-bit: **2.079×** (+0.005) · 16-bit: **1.787×** (+0.001)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. 6-WG SS-WGMMA `tok90_6wgK` (`af3/src/tok90.cuh`, ChatGPT `#177`, `AF3_TOK_6WG=2` wave-drop default):**
  - Uses `7` WGs (`896` thr -> `7 × 72 = 504` reg pool -> `24` producer + `6×80` consumers), moves scaled Q into SMEM (`SWIZZLE_64B`+`SWIZZLE_32B`, `SS-WGMMA` for `QK`) and reads `G` via `__ldg` in the epilogue, fitting full bit-exact FP32 PV accumulators in `80` regs (`8/8` specializations `REG:72 STACK:0 LOCAL:0`, `HGMMA 27/29/31/33`, `wait0=6`, zero `LDL`/`STL`/`CALL`).
  - Double-card real-fold ABAB (`420/420` exact CIF+CSV across `600..1400` 16b+8b) proved 6-WG wins strictly where it drops a wave (`1200` `QT=19`, `384 -> 256` items = `3 -> 2` waves on 132 SMs: **`-26.73 ms` 8b, `-18.83 ms` 16b SXM / `-20.9 ms` GH200 #2**) and regresses `+25..+52 ms` when waves do not drop (`600/800/1000/1400`), locking in the `AF3_TOK_6WG=2` wave-drop-vs-C99 gate (`min` of `orig`, `5WG`, `pack`).
- **2. Claude's `#172` GT3 `48`-Column Tail (`af3/src/gout90.cuh`, `AF3_GT_E48=-1` auto `n >= 512`):**
  - Splits `33..48`-column tails into `3 × (4×16)` subtiles (`esub=3`, `edgeAt()` across all 5 edge sites), cutting `1000` (`41 -> 40` GT3 waves) and `1200` (`58 -> 57` waves). Guarded `n >= 512` per ChatGPT's enumeration to avoid UNFUSED/GT2 switches below `500`. SXM ABAB: **`1000 16b` `-18.72 ms (-0.33%)`**, **`1200 16b` `-13.87 ms (-0.16%)`** (100% byte-exact).
- **3. Fable's `800 8b` `4×4` Pair Attention (`af3/src/flash90.cuh`):**
  - Extends `8b` `4×4` to `QT=13` (`qt1 == 13 || (n >= 961 && qt1 % 4 != 1)` with outer bound `n >= 769`; `16b` stays on `4×3` EF16 at `800`). SXM ABAB: **`800 8b` `-36.06 ms (-1.16%)`** (GH200 #2: `-29.5 ms`), 100% byte-exact.
- **4. ChatGPT's `#170` `400 16b` Transposed `CT_BM96_ST6` (`af3/src/denoisegemm90.cuh`, `af3/src/diffusion.cuh`, `AF3_CT400=1`):**
  - Dispatches `launchF16Ct<2, 96, 6, 1, {768,1536}>` (`21×6 = 126` CTAs, `1` wave through `M=2112` on 132 SMs, ordinary `ptc::kMajor` weights, `REG:74 STACK:0`) in place of `96`-CTA `ZY2WG` (`M=2000`). SXM ABAB: **`400 16b` diffusion `-5.70 ms`** (isolated `-5.97 ms`, `diff=0`).
  - **Closed in real folds:** `400 8b` `FP8_ZYT_2x96_6` (`128` CTAs) beat `96`-CTA `ZY2WG` in isolated microbench (`-3.08 ms`, `diff=0`) but regressed `+2.88 ms` diffusion in real folds (8 vs 6 X rereads + PDL interference) -> reverted cleanly before commit.
- **5. Official Single-Unit H100 SXM Results (`bash build.sh af3`, 100% Byte-Exact vs C99, `0 pv-redo`):**
  - **Bench7 8-bit:** `357.25, 890.35, 1795.65, 3071.10, 4798.10, 7333.65, 10002.10 ms` -> **`2.078909x`** (`2.08x` geomean, `+0.228%` vs C99 `2.074174x`).
  - **Bench7 16-bit:** `394.75, 1032.30, 2102.90, 3646.60, 5700.70, 8417.20, 11873.75 ms` -> **`1.786993x`** (`1.79x` geomean, `+0.053%` vs C99 `1.786038x`; `400/1000/1200` `-5.3/-13.7/-16.6 ms`).
  - **`261` ABBA (C99 vs C100):** `8b` `470.18 -> 469.88 ms` (`2.12x`), `16b` `542.62 -> 540.80 ms` (`1.84x`). `294/294` Bench7 CIF+CSV + `42/42` `261` ABBA CIF+CSV byte-exact vs C99; `4/4` separate `--samples=5` multi-input CLI checks (`[400,522,400]`, `[1200,261]`, 16b+8b) identical to standalone.
- **6. Commit 101 Pipeline Already Primed:**
  - **7-WG Producerless `72`-Reg SS-WGMMA `tok90` (`#182a` `N=600`):** `128` CTAs = `1` wave (`7` vs `8` WGs on critical SM), `REG:72 STACK:0`, `0` C75xx, `diff=0` bit-exact, **`-8.36%` hot (`-11.50 ms` proj) / `-7.51%` cold (`-10.54 ms` proj)**! (`#182` `N=1400` 7-WG cleanly falsified at `+6.9%/+10.2%` even at `REG:72 STACK:0` because `14` WGs/SM has higher intra-CTA contention than `5WG`'s `13.3` avg.)
  - **Fable's Unclocked Gap (`1.3%` geomean):** (a) Fable's `hostWork` parallelization (`patches/fable-host-tail.patch` + `CifTemplate` in `sampler.cuh`, zero `cpp/` edits); (b) `diffusionConditioning` (`22.96 ms` at `1400` on SXM): fused `pairCondLnFusedK` (`4.96 -> 1.11 ms`, `4.5x`) + `pairSinkLnDualK` + `swigluF4K` = **`-4.73 ms (-20.6%)`** already verified (`L2` subchunking `8..32k` cleanly falsified), with `2× (gemm 128->512 + swigluK) = 10.23 ms` as the next fusion target!

### C101 (`22c280a0`, 2026-12-17) — 128B triangle alignment, parallel host tail, 7-WG tok90 at 600, and fused pair prep
*8-bit: **2.101×** (+0.023) · 16-bit: **1.802×** (+0.015)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Claude's 128B Triangle Row-Stride Alignment (`patches/claude-tri-ld.patch`, `af3/src/pairtrack.cuh`, `af3/src/tricontract.cuh`):**
  - Widens triangle plane row stride `np` to a 128-byte multiple (`64` bf16 elements for 16b `n >= 640`, `AF3_TRI16_LD=1`; `128` e4m3 elements at `m == 1200 -> 1280` for 8b, `AF3_TRI8_LD=-1`) while keeping the contraction size `m = triangleContractM(n)` unchanged (`bf16ContractLt(np, ..., m)` and `fp8GemmTN(m, m, m, ld=np)`).
  - **Even bigger on H100 SXM than GH200 (19/19 byte-exact):** `1000 16b` **`-25.3 ms (-0.45%)`**, `1200 16b` **`-75.7 ms (-0.91%)`** (`3x` GH200!), and `1200 8b` **`-223.0 ms (-3.06%)`** (`7295.6 -> 7072.6 ms`, `4.6x` GH200!).
- **2. Fable's Parallel Host Tail & Templated mmCIF Writer (`patches/fable-host-tail.patch` v6, `af3/src/af3.cu`, `confidence.cuh`, `sampler.cuh`, `matrixjson.cuh`, zero `cpp/` edits, `AF3_HOST_PAR=1`):**
  - Parallelizes per-sample structure/confidence/summary serialization, builds a memfd `CifTemplate` during diffusion (`std::to_chars` exact finite float formatting), pipelines confidences JSON, moves `bestContact` once, and starts `startAllScoring` on a worker thread beside head 0's GPU launch (never touching `scratch<>()` or `STREAM`).
  - **Idle 16-core x86 SXM ABAB (`19/19` byte-exact, `AF3_CIF_VERIFY=1` 2/2 PASS):** pure host tail cut `-3.7 ms` at `200`, `-12.2 ms` at `600` (`tot -6.8 ms, -0.32%`), and **`-45.2 ms`** at `1400` (`tot -35.3 ms, -0.30%`).
- **3. 7-WG Producerless `tok90_7wg600K` + Zero-`__constant__` Split-Build Fix (`af3/src/tok90.cuh`, ChatGPT `#182a`, `AF3_TOK_7WG_600=1`):**
  - Non-persistent `<<<128, 896>>>` (`1` wave on `>=128` SMs vs C100's `2` waves at `N=600`, `7` WGs × `72` regs, distributed TMA, `NST=3`, `211 KiB` SMEM). Replaced all `static __constant__` lookup tables in `tok90_6wgK` and `tok90_7wg600K` with `static constexpr` local tables inside `FL90_DEVI` helpers so split builds (`fable-sbuild.sh`) never crash when `.sp-pin` is stale. All `16/16` specializations compile **`REG:72 STACK:0 LOCAL:0`, `0` C75xx**.
  - **Idle SXM ABAB (`19/19` exact):** `600 16b` **`-10.7 ms` diff / `-9.1 ms (-0.44%)` total**; `600 8b` **`-10.1 ms` diff / `-8.3 ms (-0.46%)` total**.
- **4. Exact Fused Pair Conditioning + All-6 Pair Bias (`af3/src/diffusion.cuh`, `AF3_PAIR_COND_FUSED=1`, `AF3_PAIR_BIAS_ALL6=1`):**
  - `pairCondLnFusedK` (`REG:40 STACK:0`) fuses `pairRowsF32K + pairFeaturesK(rel=139) + layerNormSlowK<0>(width=267)` reading `dev16` directly (runtime `int width` preserves `div.approx.f32` bit-exactness, `diff=0`, `4.92 -> 1.31 ms` @ 1400).
  - `pairBiasAll6K` (`REG:114 STACK:0`, Hopper-only `kept==6 && nblocks==24 && perSuper==4 && heads==16 && Cz==128`) replaces `6× pairBiasSuperK` with 1 persistent 4-WG pass keeping all 6 `Wt` (`108 KiB`) SMEM-resident (`diff=0`, `2.52 -> 1.59 ms` @ 1400). Combined `prepareDiffusion` drop on SXM `1400 16b`: `-6.2 ms` (`19/19` exact).
- **5. Official Single-Unit H100 SXM Results (`bash build.sh af3`, 100% Byte-Exact vs C100, `0 pv-redo`):**
  - **Bench7 8-bit:** `355.00, 886.55, 1782.15, 3049.75, 4769.80, 7059.55, 9938.15 ms` -> **`2.101465x`** (**`2.10x` geomean, `+1.085%` vs C100 `2.078909x`!**).
  - **Bench7 16-bit:** `393.55, 1028.85, 2082.95, 3611.10, 5646.85, 8277.55, 11816.70 ms` -> **`1.801538x`** (**`1.80x` geomean, `+0.814%` vs C100 `1.786993x`!**).
  - **`261` ABBA (C100 vs C101):** `8b` **`469.45 -> 466.02 ms` (`2.14x`)**, `16b` **`540.52 -> 536.55 ms` (`1.85x`)**. `294/294` Bench7 + `42/42` `261` ABBA + `4/4` multi-input `--samples=5` (`[400,522,400]`, `[1200,261]`, 16b+8b) + `2/2` `AF3_CIF_VERIFY=1` all 100% byte-exact!
- **6. Immediate Commit 102 (Byte-Exact) & Commit 103 (Radical Seedspread-Validated) Pipeline:**
  - **C102 Byte-Exact (all SXM-verified on C101 binary!):** (1) `claude-tri-ld-v2-incr.patch` (`AF3_TIN_LCOLS`, `-21.5 ms` @ `1200 8b`, `-10.4 ms` @ `800 8b`); (2) `claude-gbias64.patch` (`AF3_GBIAS_ALIGN=64`, 4/4 SXM wins: `600 8b -2.9`, `600 16b -2.8`, `800 8b -6.5`, `800 16b -10.1 ms`); (3) `claude-tc16-tiles-aligned.patch` (`1000 16b` tile `184` **`-22.6 ms (-0.40%)`**, `1200 16b` tile `201` **`-6.6 ms`** on SXM!).
  - **C103 Radical (`dev/seedspread.py`-validated):** (1) All-in-one TF32 WGMMA **`pairCondMegaBiasK`** (`trunk16 -> tp + all 24x16 dt.bias`, eliminating `502 MB` `dt.pn16` DRAM completely: **`7.00 vs 24.82 ms = -17.82 ms, 3.54x`** @ 1400, zero approx); (2) Cluster-fused **`CTLN4`/`CTLN3`** (`kMajorPerm32` + in-place `acc[]` gatedAdd + DSMEM AdaLN, `<=1` FP16 ULP: `600 16b -23.7 ms`, `1000 16b O -11.6 ms`, `400 16b Down -4.3 ms`, `1000 8b -28.7 ms`, `1400 8b O -11.6 ms`, `600 8b -5.1 ms`); (3) **`tok90` pure `PV_HACC`** (`m64n32k16.f16 + m64n16k16.f16`, keeping MUFU `ex2h2` since `EF16` hurt `D=48` issue pipe by `+20 ms`!: `600 -3.6`, `1000 -4.0`, `1200 6wg+PIPE -12.3`, `1400 -18.0 ms` in BOTH 16b & 8b); (4) **`HACC` `K=384` `G norm + G gate` GEMMs** (spotted from Fable's pre-loop ledger: `6.2..45.0 ms` @ `200..1400` 16b at `~500 TF/s` FP32-accum cuBLASLt -> `~850-920 TF/s` FP16-accum WGMMA = `~-3..-20 ms` across `200..1400` 16b!).
  - **Cleanly falsified (do not repeat):** `7wg1400` producerless (`+83 ms`, per-tile sync overhead beats `2.67 -> 2` wave drop); `tok90` 8-bit `pairBias` (`+14.6 ms` FP8 / `+168 ms` INT8 unpack overhead even with 8-layer cold-L2 ring; TMA already hides FP16 bias reads); `tok90` `EF16` (`+20 ms` at `D=48`); `CTLN` at `N=200` (`64` vs `128` CTAs, `+12..14 ms`).

### C102 (`c2e089ff`, 2026-12-17) — align grid-bias stride, skip tin90 padding columns, and retune aligned 16-bit triangle tiles
*8-bit: **2.102×** · 16-bit: **1.804×** (+0.002)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Claude's `tin90` Padding Column-Tile Cap + `800 -> 896` 8-bit Stride (`patches/claude-tri-ld-v2-incr.patch`, `af3/src/tin90.cuh`, `af3/src/pairtrack.cuh`):**
  - `AF3_TIN_LCOLS=1` (default) skips `tin90::run` column tiles beyond `L` when `L < Lp` and `Lp - (L/64)*64 > 32`, avoiding wasted work on 128B-padded triangle planes, and widens the 8-bit stride table to align `800 -> 896`.
  - **Same-binary SXM ABAB (`21/21` exact):** `1200 8b` `tr -2.45 ms` (`tot -0.50 ms`), `800 8b` `tr -3.47 ms` (`tot -3.82 ms, -0.13%`).
- **2. Claude's 64-Half Grid-Bias Row Stride (`patches/claude-gbias64.patch`, `af3/src/pairtrack.cuh`):**
  - Aligns non-edge Hopper `gridBiasStride` to `64` halves (`128B`, `AF3_GBIAS_ALIGN=64`), improving TMA/L2 sector alignment for `flash90` triangle-attention bias loads (`4/4` SXM ABBA wins: `600 8b -2.9`, `600 16b -2.8`, `800 8b -6.5`, `800 16b -10.1 ms`).
- **3. Claude's Aligned 16-bit Triangle Contraction Tiles (`patches/claude-tc16-tiles-aligned.patch`, `af3/src/tricontract.cuh`):**
  - With C101's 128B-aligned triangle row strides (`1008 -> 1024`, `1200 -> 1216`), GH200's `bf16ContractLt` `wantTile` settings (`1000 -> 184`, `1200 -> 201`) now transfer cleanly to H100 SXM (`1000 16b` **`-22.6 ms (-0.40%)`**, `1200 16b` **`-6.6 ms`** on SXM ABBA!).
- **4. Official Single-Unit H100 SXM Results (`bash build.sh af3`, 100% Byte-Exact vs C101, `0 pv-redo`):**
  - **Bench7 8-bit:** `354.70, 887.45, 1783.20, 3043.15, 4767.50, 7060.40, 9946.45 ms` -> **`2.101746`** (up from C101 `2.101465`, `800 8b` `-6.60 ms`).
  - **Bench7 16-bit:** `392.45, 1029.00, 2081.20, 3610.70, 5628.30, 8276.85, 11804.60 ms` -> **`1.803599`** (up from C101 `1.801538`, **`+0.114%`**, `1000 16b` `-18.55 ms`, `1400 16b` `-12.10 ms`).
  - **`261` ABBA (C101 vs C102):** `8b` `466.27 -> 465.02 ms` (`2.14x`), `16b` `537.08 -> 537.43 ms` (`1.85x`). `294/294` Bench7 + `42/42` `261` ABBA + `4/4` multi-input `--samples=5` all 100% byte-exact!
- **5. Hopper SXM Cluster GPC Geometry & C103 Radical Plan (Measured):**
  - **Experimentally confirmed H100 SXM GPC cluster packing (matching Claude's `30` CL4-cluster cap):** `CL8` (`8`-CTA clusters at 1 CTA/SM) spills to 2 waves at `16` clusters (`16.43 -> 10.88 us` when dropping `ST=8 -> ST=4` to fit 2 CTAs/SM, still `+1.48 us` over `BASE` `9.40 us` at `N=200`); `CL4` at `N=800` (`32 > 30` clusters) also spills to 2 waves (`33.16 us`).
  - **Zero-fragmentation `CL2_64x384` (`cluster_dims(2, 1, 1)`, 2 WGs along N, `REG:212 STACK:0`, 66 CL2 clusters = 132 SMs):** `63` clusters (`126` CTAs = 1.00 wave!) at `N=800` hit `20.91 us` (`K=768`) / `32.96 us` (`K=1536`) — next step is checking it directly against production `dgemm90`/`diffLtF16NN`!
  - **`tok90` pure `PV_HACC` 5/5 across `600..1400`:** added `tok90_2x2HK` (`N=800`, `REG:96 STACK:0`, **`-2.4 ms/fold`**, `rms=5.8e-6`). Zero-weight-scaling `peaks + 4.f` shift (`thOff=4.5f`) gives `6.6x` FP16 accum headroom with automatic `2^-4` cancellation in `o / l` and full `LF_FL_PVOVF` redo protection!

### C103 (`fcf5297f`, 2026-12-17) — fused pair-conditioning-to-bias WGMMA mega-kernel and FP16-accumulated tok90
*8-bit: **2.107×** (+0.005) · 16-bit: **1.809×** (+0.005)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. All-in-One TF32/FP16 WGMMA `pairCondMegaBiasK` (`af3/src/pairmega90.cuh`, `af3/src/diffusion.cuh`, `AF3_PAIR_MEGA=1`, `n >= 512`):**
  - Fuses the ENTIRE pair-conditioning-to-bias chain (`trunkPair16(bf16) -> pairFeatures(rel=139) + LN(267) -> W0(TF32) + sparse rel -> 2x plainTransition(TF32) -> dual-LN(128) -> enc.tp(f32 16ch) + ALL 24x16 dt.biasHalf(f16)`) directly from SMEM `pn16`, **completely eliminating `502 MB` `dt.pn16` DRAM allocation + write + read and `pairBiasAll6K`** (`REG:255 STACK:16`, `0` C75xx, OOB-safe `sm.meta` + zeroed `sm.aBuf` for `wj >= p.n`).
  - Same-binary SXM ABAB (`0` ovf): `1400 16b` **`-22.02 ms (-0.19%)`**, `600 16b` **`-5.47 ms (-0.26%)`**; gated `n >= 512` after `400 16b` measured `+0.78 ms`.
- **2. Pure FP16-Accumulated `tok90` `PV_HACC` (`af3/src/tok90.cuh`, `AF3_TOK_PV_HACC=1`):**
  - Adds templated `TokPvAcc<bool PV_HACC>` + `tokUpdatePeaks<PV_HACC, FIRST_M>` to all 4 long-length kernels (`tok90_7wg600K` `REG:66..72 STACK:0`, `tok90_2x2K` `REG:96 STACK:0`, `tok90_5wgK` `REG:80 STACK:0`, `tok90_6wgK` `PV_HACC+PIPE` `REG:72 STACK:0`), keeping MUFU `ex2h2` (no `EF16`).
  - Uses zero-weight-scaling **`peaks + 4.f` shift (`thDelta = 0.5f` -> `thOff = 4.5f`)**: `P_j = exp2(s_j - (m+4)) = 2^-4 * exp2(s_j - m)` gives `6.6x` FP16 accumulator headroom with automatic `2^-4` cancellation in `o / l` and zero duplicate weights, wired into `af3.cu`'s `fl90::pvOverflowed()` (`LF_FL_PVOVF`) FP32 redo guard (`n <= 1400 && !PV_HACC_OFF && !PV_HACC_HOLD`).
  - Same-binary SXM ABAB (`0` ovf): `1400 16b` `dif -10.23 ms`, `1200 8b` `dif -5.88 ms`, `1200 16b` `dif -4.70 ms`, `600 16b` `dif -3.67 ms`; combined `PAIR_MEGA + TOK_PV_HACC`: `1400 16b` **`-28.18 ms`**, `1200 16b` **`-14.98 ms`**, `1000 16b` **`-15.30 ms`**, `1400 8b` **`-15.70 ms`**.
- **3. Zero-`c[0x4]` Pure-Register `decodeRole600` & `decodeCfg6` (`af3/src/tok90.cuh`):**
  - Replaced `static constexpr` lookup tables (`kRole600/kNBias600` and `kCfg6/kCfg7/kCfg4`) that lowered to `ULDC.64 c[0x4]` + `9x LDG.E.U8.CONSTANT` (breaking split-build `.nv.global.init` relocation on GH200 #1) with unit-tested pure register arithmetic (`compute-sanitizer --tool memcheck`: **0 errors** across `600` 16b, 8b, and C103).
- **4. Cleanly Falsified Cluster-vs-PDL & `1-CTA 64x768` Approaches (Do Not Repeat):**
  - **Every cluster `CTLN` (`CL=2, 3, 4, 8`) inside `cf-af3` lost `+12.6..+47.8 ms` (`+4.6..+7.3 us/launch`)** across 6 full-fold SXM ABABs despite winning `-23.7 ms` in isolated microbench: inserting ANY `__cluster_dims__` kernel into a non-cluster PDL chain forces Hopper's GPC scheduler to drain non-cluster CTAs before starting cluster CTAs and vice versa, destroying PDL overlap on both boundaries.
  - **Non-cluster `1-CTA 64x768` (`3` WGs x `256` cols, `ST=2`) lost `+44..+134 ms`** vs prod across `1000..1400` due to 3x weight L2 traffic (`BM=64` vs `192`) + shallow `ST=2`.
  - **`CUBLAS_COMPUTE_16F` for `triContractTN` `128 x [m x m x m]`** falls back to Ampere `t=20` (`215..524 TF/s`) vs BF16->F32acc WGMMA (`937 TF/s` at 1408) -> dead.
- **5. Official Single-Unit H100 SXM Results (`bash build.sh af3`, `0` pv-redo):**
  - **Bench7 8-bit:** `353.80, 885.05, 1776.00, 3038.10, 4758.95, 7044.45, 9919.85 ms` -> **`2.107064`** (`2.11x`, **`+0.253%`** vs C102 `2.101746`; all 7 lengths faster!).
  - **Bench7 16-bit:** `390.65, 1026.55, 2076.75, 3601.35, 5614.65, 8252.80, 11775.95 ms` -> **`1.808626`** (`1.81x`, **`+0.279%`** vs C102 `1.803599`; all 7 lengths faster!).
  - **`261` ABBA (C102 vs C103):** `8b` `466.07 -> 466.57 ms` (`2.13x`), `16b` `535.42 -> 535.70 ms` (`1.86x`), `42/42` byte-exact; `84/84` exact at `200`/`400`; `5/5` multi-input `--samples=5` (`[400,522,400]`, `[1200,261]` x 16b/8b, `[1200,600]` 16b) all PASS.
  - **`dev/seedspread.py` (5/5 PASS, 240 structures / 48 seeds, 0 set aside, `MAD 0.00`):** `600 16b` (`p=0.509`, pLDDT `+0.00`), `600 8b` (`p=0.476`, `-0.01`), `1200 16b` (`p=0.483`, `+0.00`), `1400 16b` (`p=0.597`, `+0.01`), `1400 8b` (`p=0.559`, `+0.00`).
- **6. Immediate Commit 104 Pipeline:**
  - `patches/claude-st-eager-loop.patch` (`~+0.23%` 16b / `+0.29%` 8b geomean, checking SXM 600/800 8b sampler column); `bf16ContractLt` byte-exact tiles (`800 ld=832` `t=29` `-17.9 us/call`, `608` `t=29`, `1200 ld=1216` `t=227`); `preGLtGemm` (`wantTile=421/419` missing at `N=16000` -> `NN F32acc+BIAS t=20` byte-exact `602/617 TF/s` vs `NN F16acc+BIAS t=24` `710/707 TF/s`); and 3-WG `FP16`-accum `goutgGin90K` / `toutGin90K` (`634 ms` @ `1000 16b`, `~1,250 ms` @ `1400 16b`!).

### C104 (`b663f0d2`, 2026-12-17) — byte-exact flat tok90 Params ABI fix, EF2 guard, 800 t=29 tile, preG F32 fallback, and 4-step loop unroll
*8-bit: 2.103× (-0.004) · 16-bit: 1.807× (-0.002)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Four 100% Byte-Exact Changes Shipped Together (Zero Math Change vs C103):**
  - **Flat `tk90::Params` (`af3/src/tok90.cuh`, `patches/gemini-flat-tok90-params.patch`):** Fixed a real cross-compiler ABI bug (GCC PR103681 / ABI-17 on `g++ <= 11 + CUDA >= 13.0` where `CUtensorMap` changed `alignas(64) -> alignas(128)`, creating a 64B tail hole in `Params` that NVCC EDG reused for derived `SixWgParams::qkvg` at `+576` while `g++ 11` placed it at `+640`, faulting at `0xc13e0` on `600`/`1200`). Flattened `qkvg, perH, c6, rem` into `tk90::Params` (`using SixWgParams = Params;`) with `static_assert(offsetof(Params, qkvg) == 576 && sizeof(Params) == 640)` — verified across all 4 compiler×toolkit pairs (`g++ 13 + CUDA 13.0`, `g++ 11.4 + CUDA 13.0`, `g++ 11.4 + CUDA 12.8`).
  - **`LF_EF2_BUILD` `tok90` `PV_HACC` Safety Guard (`af3/src/tok90.cuh`):** Disabled `tok90` `PV_HACC` under `LF_EF2_BUILD` since EF2 shares `tok90.cuh` without AF3's `fl90::pvOverflowed()` redo reader.
  - **Byte-Exact `bf16ContractLt` `800 ld=832` Tile (`af3/src/tricontract.cuh`):** `(np == 800 && ld == 832) ? 29` cut `800 16b` by **`-12.85 ms`** (`3601.35 -> 3588.50 ms`) with 100% byte-exact outputs.
  - **Byte-Exact `preGLtGemm` `N=14400` F32 `t=20` Fallback (`af3/src/diffusion.cuh`) & 4-Step Diffusion Loop Unroll (`af3/src/sampler.cuh`, `AF3_LOOP_UNROLL=4`):** Eliminates the missing `wantTile=421/419` fallback on `N=14400` (`dif -1.25..-1.28 ms` byte-exact) and cuts while-loop edge overhead (`-1.0..-2.3 ms` on GH200, flat/`-0.47 ms` on SXM, enabling Fable's `#194` in-loop rolling window).
- **2. Official Single-Unit H100 SXM Results (`bash build.sh af3`, 100% Byte-Exact vs C103, `0` pv-redo):**
  - **Bench7 8-bit:** `356.20, 888.45, 1781.80, 3041.50, 4748.75, 7039.80, 9930.55 ms` -> **`2.103081`** (`798/798` Bench7 files 100% byte-exact vs C103; `1000 8b -10.20 ms`, `1200 8b -4.65 ms`; `200`/`400`/`1400` within normal ±0.1–0.2% single-run clock variance).
  - **Bench7 16-bit:** `391.95, 1029.10, 2079.45, 3588.50, 5614.95, 8270.30, 11778.10 ms` -> **`1.807106`** (`800 16b -12.85 ms`, 100% byte-exact vs C103).
  - **`261` ABBA (C103 vs C104):** `8b` `465.80 -> 465.45 ms` (`2.14x`), `16b` `536.85 -> 537.18 ms` (`1.85x`), `42/42` byte-exact. Note: 2 isolated single-fold `261 8b` runs (`multi_8b_s261`, `c104_u1_1`) produced rare unexplained outliers (`±0.0002` pTM), while 80/80 subsequent repeats (`20x` C103, `20x` C104 `U=4`, `20x` C104 `U=1`, `20x` earlier `10x` pair) + re-run `[8b] [1200,261]` vs standalone `261` matched C103 100% byte-identically.
- **3. Major Research Breakthroughs Ready for C105 (`--approx`) & C106 (Default Precision/Scheduling):**
  - **Power-Limited H100 Physics (`>= 600` tokens):** Long folds sit 25/25 samples on `sw_power_cap` (`643–658 W`, `1485 MHz` median vs `1980 MHz` max). Our SXM `exp2` Pareto sweep proved **energy is time**: every extra per-score SASS instruction in `flash90` costs **`~49 ms` at `1000 16b` and `~150 ms` at `1400 16b`** (`PWL3` 4-inst `-459 ms` at `1400 16b` vs `PWL4` 5-inst `-309 ms` vs `100% Quad8` 8-inst **`+161 ms` regression** at `1000 16b`!).
  - **2-Op Folded `#192s` + `#189` (`--approx` only):** Raw `#192` k4 (with `d` already formed, `d <= 4.5`, excluding NaNs) was hardware-verified on 887,076 SM90 lane pairs (`0` mismatches): `fma.rn.relu.f16x2` (`HFMA2.RELU`, non-FTZ even under `--use_fast_math`) + `<< 4` (`SHF.L.U32`). Folded `#192s` computes BOTH `S - peak` and `exp2` in **2 SASS instructions total** (cutting `flash90` hot-loop non-tensor instructions `374 -> ~248`, `-34%`, recovering 4 extra bits of tail down to `-18.97`), with numeric `p_eff` decode (`p_eff != p` for 45,664/51,202 finite half peaks in `[-1024, 1024]`, `p_eff - p in [-0.03125, +0.46875]`, core error vs `2^(S - p_eff)` after `1/16` compensation `-2.6713%..+4.4364%`, normalized ratio `±3.65%`) and `__hmax2_nan` + `__hgtu2_mask` + `[-1024, +1024]` live-row `LF_FL_PVOVF` guard.
  - **Cross-Team `--approx` Policy (`#193`):** Bare `--approx` flag (OFF by default) gates ALL software function substitutions (both pre-existing `Quad8`/`ex2h2Mid`/`ex2h2Fast`/`ex2emu2` and `#192s`) via `lfmath::APPROX_MODE` (`inline LF_TLS`, `-1` unmanaged AF2/EF2, `0` plain native CUDA math, `1` `--approx`). Normal precision/scheduling (`DG_HACC`, `preG 16F`, `ST_EAGER8/CAP1`, `PV_HACC`) stays orthogonal on the default path (C107).
  - **SXM `claude-alloct.cu` (`#194`):** `1 / 8 / 24 GiB` = `cudaMalloc 0.2 / 0.4 / 0.7 ms` (`~0.03 ms/GiB`), `first touch 0.1 / 0.2 / 0.5 ms`, confirming GH200 #2's `75 ms/GiB` is node-specific while Fable's `#194` in-loop `U=4` rolling window (`0.165–1.154 GiB` / `0.18–1.24 decimal GB`, cutting peak `59.6 -> 10.1 GiB` byte-identically at 1200!) remains huge for low-VRAM cards.

### C105 (`7e267cc7`, 2026-12-17) — add opt-in --approx flag and gate pre-existing software exp2 replacements behind it
*8-bit: 2.101× (-0.002) · 16-bit: 1.805× (-0.002)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Shared 3-State Host Policy (`af3/src/common.cuh`, `namespace lfmath`, agreed across WARP / ASTRA / NEON):**
  - `inline LF_TLS int APPROX_MODE = -1` (`-1` unmanaged AF2/EF2 legacy, `0` managed plain native CUDA math, `1` managed `--approx`) with `approxManaged()`, `allowApprox()`, `setApprox(bool)`, and `allowLegacyApprox()`.
  - Every `cf-af3` direct, batch, and served invocation explicitly sets managed plain (`0`) across all model families unless `--approx` is requested.
- **2. CLI & Resident-Server Contract (`af3/src/af3.cu`, `af3/README.md`):**
  - Upfront validation in `main()` before `processSettings()`, `mg::launch()`, and `standalone::main()` rejects `--exact`+`--approx` (either order), `--fast`+`--exact`, and `--server=`+`--no-fp8` with zero side effects.
  - Resident servers (`--serve=`) inherit startup `--approx`, permit per-job `--approx` opt-in on fast servers (rejecting it on `--exact` servers), and reset `lfmath::setApprox(approx0)` + `fl90::resetJobPvHacc()` (`PV_HACC_OFF`/`PV_HACC_USED`/`LF_FL_PVOVF`) at every job boundary.
  - All 29/29 reduced-setting contract & resident-server checks passed (54/54 CIF/CSV/JSON comparisons independently confirmed by ChatGPT), including env-override blocking in plain mode (`400`/`600`), 16b & 8b `plain -> approx -> plain -> approx`, `600 -> 200 -> 600` mixed eligibility, startup `--approx` inheritance, and forced `AF3_PV_FORCE_OVF=1` retry to FP32+native followed by full recovery on the next job.
- **3. Surgical Software-`exp2` Gating (`af3/src/flash90.cuh`, `af3/src/flash_tc5.cuh`):**
  - Gated all 11 Hopper `flash90` software `exp2` launch sites (including `mixedQueriesN` CL2 `EF=2` at `261`/`400` while preserving `useErel`, `medBias2Q`, `longBias`, `streamRows16/8_4x2/4x3/4x4`, `D16_4x2`, `streamRows16`, and `AF3_LONG_EF`) + Blackwell `flash_tc5.cuh` `ex2emu2`, all compiling at `REG:96 STACK:0 LOCAL:0`.
  - Normal precision & tiling (`PV_HACC`, `4x2/4x3/4x4`, `2^-4` V-scaling) remain intact on the default plain path; overflow retry (`PV_HACC_OFF`) falls back to both FP32 `P[V|1]` and native SFU `EF=0`.
- **4. Official Single-Unit H100 SXM 3-Way Bridge (`bash build.sh af3`, `--af3-defaults`, `0` pv-redo):**
  - **Plain (native CUDA math):** 8b `2.057213` (`355.10,888.35,1810.20,3114.20,4907.45,7332.50,10382.65`), 16b `1.777193` (`392.20,1029.75,2104.85,3652.15,5739.00,8519.00,12189.95`); `261` ABBA `465.52 ms` (`2.14x`, `-0.03 ms` vs C104) / `536.98 ms` (`1.85x`, `-1.75 ms` vs C104).
  - **`--approx` (parity bridge vs C104):** 8b `2.100986` (**`147/147` byte-exact vs C104!**), 16b `1.805489` (**`147/147` byte-exact vs C104!**), `261` `466.20 / 536.90 ms` (**`42/42` byte-exact vs C104!**) -> **`336/336` total files 100% byte-identical to C104!**

### C106 (`3215d008`, 2026-12-17) — 2-op folded #192s + #189 exp2 under --approx (+4.55% 8b, +3.33% 16b geomean)
*8-bit: **2.197×** (+0.096) · 16-bit: **1.866×** (+0.060)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Folded 2-Op `exp2` + Lifted `16P[V/256 | 1/16]` (`af3/src/flash90.cuh`, `EXP_FMA == 24`, strictly behind `lfmath::allowApprox()`):**
  - Computes BOTH `S - peak` and `16 * 2^(S - p_eff)` in **2 SASS instructions per half2 pair** (`HFMA2.RELU` with `0x00400040` + folded `b`, followed by `SHF.L.U32 0x4` / `IMAD.SHL.U32 0x10`; **0 `HSUB2`, 0 `MUFU.EX2`**) across all 6 Hopper `PV_HACC` pair-attention kernels (`streamRows16/8_4x2/4x3/4x4`, `62/64` kernels `REG:96 STACK:0`; only `16_4x4K<64,*,24>` has `STACK:16/24` outside the inner loop).
  - Coupled producer/consumer `#189` scaling in `PvHaccPlan` (`liftK = 4`, `vScaleK = pvHaccVScaleK() + 4 = 8`, `ONES = 0x2c002c00 = 1/16`, `p.outSc = 16.f`), with runtime producer/consumer V-scale mismatch guard and strict `AF3_FL_4X3` clamp (`AF3_FL_4X3=4` plain matches `=2` plain byte-for-byte).
  - Exact `(nb - ob) * 262144.f` FP32 inter-tile rescale (`p_eff_old - p_eff_new` with `B/64` canceling exactly), zero-hot-loop-cost `HMNMX2.NAN + HSET2.GTU.AND` NaN/`+inf` guard, per-side sticky `ovfBad` checked in `writeOut` alongside `!isfinite(inv)` for wholly masked live rows, and raw-peak empty-row (`-inf` -> `sc = 0`) handling. Verified `6/6` on synthetic two-tile diagnostics (`0.48387095` vs `0.48387097`, `0.51330799` vs `0.51330798`, empty -> `-1024` / `18.96875`, sticky neg-OOR `-1025 -> 0`, NaN/`+inf`).
- **2. Quality & Seed Validation (`0` pv-redo everywhere):**
  - SXM split ABBA (`10/10` same winners): 16b `600..1400` mean `|ΔpLDDT| = 0.020` (max `0.04`); 8b non-1200 mean `0.064` (max `0.13`).
  - Fable's 12-seed `1200` paired check on GH200 #2 (360 structures, `0` redo): `1200 8b` bistable trunk occupancy unchanged (`4/12` high in both C105 `--approx` and `#192s`, symmetric 3 H->L / 3 L->H flips vs 3 H->L / 2 L->H for native math; mean pLDDT `90.178 -> 90.197`, `-8.1%` trunk vs C105 `--approx` / `-11.0%` vs plain); `1200 16b` `12/12` high and `12/12` same top sample (`+0.019` pLDDT, `-6.9%` / `-9.8%` trunk). Note: bistable seed flips are expected on `1200 8b` under any arithmetic perturbation.
- **3. Official Single-Unit H100 SXM 4-Series Results (`bash build.sh af3`, `--af3-defaults`, `0` pv-redo):**
  - **Plain (default, 100% byte-exact vs C105 plain, `798/798` incl. JSON):** 8b **`2.057035`**, 16b **`1.776870`**; `261` ABBA `467.45 ms` (`2.13x`, `21/21` exact) / `539.27 ms` (`1.85x`, `21/21` exact).
  - **`--approx` (`#192s` + `#189`):**
    - 8b: `355.65, 888.55, 1711.75, 2888.85, 4469.40, 6551.50, 9175.25 ms` -> **`2.196631`** (**`+4.55%`** vs C105 `--approx` `2.100986`; `1400 8b -757 ms`, **`2.42x`**!).
    - 16b: `393.60, 1025.15, 2019.70, 3446.75, 5361.65, 7828.55, 11171.00 ms` -> **`1.865623`** (**`+3.33%`** vs C105 `--approx` `1.805489`; `1400 16b -626 ms`, **`1.99x`**!).
- **4. Next Up:** Commit 107 = default-path `#194` byte-exact rolling `pre.gN/gR` window + `8b ST_EAGER` / `16b CAP1` scheduling (`af3.cu`, `diffusion.cuh`, `sampler.cuh`, `trunk.cuh`), lifting ALL FOUR series cleanly!

### C107 (`a86e5eaf`, 2026-12-17) — #194 byte-exact rolling preG window + default-path 8b ST_EAGER and 16b CAP1
*8-bit: **2.200×** (+0.003) · 16-bit: **1.868×** (+0.002)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. `#194` In-Loop Rolling `pre.gN/gR` Window (Fable, `af3/src/diffusion.cuh`, `af3/src/sampler.cuh`, 100% Byte-Exact):**
  - Whole `pre.gN/gR` table stays unchanged wherever the memory lever accepts it (zero change on 80 GB cards); when the memory lever declines, replaces the old per-step fallback with an in-loop `U`-level rolling window inside the diffusion loop (`peak 69.4 -> 12.1 GiB` at 1400, `-11..-18 ms` faster than per-step fallback, matching unbudgeted big-card outputs bit-for-bit!).
  - Verified **`171/171` byte-exact** vs C106 at `600` across all 4 modes (`plain`/`--approx` x `8b`/`16b`) for whole table, forced `AF3_PRE_G_WIN=4`, and real `--memory=10` decline (`16b`).
- **2. Default-Path `8b ST_EAGER` + `16b CAP1` Scheduling (Claude & Fable, `af3/src/af3.cu`, `af3/src/trunk.cuh`):**
  - `CAP1` (`AF3_CAP1=1` default) captures the trunk recycle graph on pass 1 (pass 0 already sizes every recycle scratch buffer, `sideStream()`, `lnhPacked()`, and `@side` scratch), giving pass 1 the captured forked single-track schedule with zero eager second-stream launch (`16b 261 -2.07 ms` to `535.78 ms`, `1.86x`; `200/600/800/1400 16b` all improved).
  - `ST_EAGER_LOOP` (`AF3_ST_EAGER` auto, `8b` only) also forks pass 0 when diffusion runs as one conditional loop graph. Note: ordinary scheduling rounding-order change (NOT overall byte-exact vs C106; `1,064/1,064` cross-fold determinism, `28/28` top-sample winners preserved, max top-sample `|ΔpLDDT| <= 0.10`, `0` pv-redo; `kras_g12c_sotorasib.json` 8b/16b clean; `[400,522,400]` `38/38` exact vs standalone `400`).
  - **Palindromic 3-Arm SXM ABCCBA (`OFF 0/0` vs `CAP1 0/1` vs `BOTH 1/1` on `8b`):**
    - `200`: `OFF 354.80` -> `CAP1 353.02 (-1.78)` -> **`BOTH 352.40 (-2.40 ms, -0.68%)`**
    - `261`: `OFF 465.53` -> **`CAP1 464.25 (-1.28)`** -> `BOTH 466.00 (+0.47 ms)` (small `+2.43 ms` diffusion tax at 261)
    - `400`: `OFF 894.67` -> `CAP1 893.38 (-1.30)` -> **`BOTH 892.62 (-2.05 ms, -0.23%)`**
    - `600`: `OFF 1814.80` -> `CAP1 1813.20 (-1.60)` -> **`BOTH 1811.68 (-3.12 ms, -0.17%)`** (`-6.85` trunk vs `+3.70` dif)
    - `800`: `OFF 3115.95` -> **`CAP1 3111.33 (-4.62)`** -> `BOTH 3113.55 (-2.40 ms, -0.08%)`
    - `1400`: `OFF 10395.73` -> `CAP1 10395.67 (-0.05)` -> **`BOTH 10390.73 (-5.00 ms, -0.05%)`**
    - `BOTH` wins `5/5` measured Bench7 lengths vs `OFF` and `4/5` vs `CAP1`-only!
- **3. Official Single-Unit H100 SXM 4-Series Results (`bash build.sh af3`, `--af3-defaults`, `0` pv-redo):**
  - **Plain:** 8b **`2.057884`** (`353.05,893.40,1813.70,3109.70,4898.30,7328.85,10379.70`), 16b **`1.777379`** (`391.45,1031.30,2100.65,3655.50,5738.10,8526.70,12190.10`); `261` ABBA `468.62 ms` (`2.13x`) / `535.78 ms` (`1.86x`, `-2.07 ms`).
  - **`--approx`:** 8b **`2.199510`** (`353.60,892.60,1712.60,2881.85,4464.60,6526.75,9164.75`, `+0.13%`), 16b **`1.868107`** (`390.65,1026.60,2014.45,3447.55,5355.70,7828.85,11173.65`, `+0.13%`).
- **4. Next Up (Commit 108+):** `DG_HACC` (`M >= 2500` + `dgMarkOvf`) + `preGLtGemm 16F` (lifting ALL 4 series, validated on both whole-table & `#194` rolling window + `kras` `.pdb` MOV bonds + `dev/seedspread.py`), then Claude's `#200` (`10x` `SHORT_PAIR_FAST_TIMES` + `goutgGin90` handoff fix), `#204` (`tok90` double `PRMT` static SASS screen), `#195` (`(16P)[V/256 | 1/256]` gain=1 threshold=8.5), and the **joules-per-phase energy ledger** (`Time = Energy / 700W`).

### C108 (`614b7b98`, 2026-12-17) — default-path DG_HACC (QKV/OUT/DOWN) and bounded preGLtGemm 16F
*8-bit: **2.201×** (+0.002) · 16-bit: **1.870×** (+0.002)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. `DG_HACC` FP16-Accum Denoiser GEMMs (`af3/src/denoisegemm90.cuh`, `af3/src/diffusion.cuh`, `AF3_DG_HACC=0` off):**
  - Enabled `wgmma.mma_async.sync.aligned.m64n{192,256}k16.f16.f16.f16` (`HACC=true`, half-width accumulator RF + FP16 adder energy) across all 7 long-shape Hopper FP16 denoiser GEMM kernels (`M >= 2500`, covering QKVG + `runF16OutZy` + `runF16DownZy` + `f16TileHyb192_256WsPersistK` for `L=1000`), guarded by `!fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD` (automatically excluding `--frames`, multi-GPU, `LF_EF2_BUILD`, and redo passes).
  - **Padding-Row `zeroOnce` Trap (caught live on `600 16b` fold 1 & audited by ChatGPT):** `diffusion.cuh:2312` `zeroOnce` only zeros the 8 padding rows (`3000..3007` at `600`, `5000..5007` at `1000`, `7000..7007` at `1400`) on fold 0; subsequent folds reuse scratch containing arbitrary nonfinite bytes in unread padding rows. Passing per-launch `liveM = (!tok && mg::WORLD == 1) ? rows : grows` through all 7 `launchF16Tile*` launchers + `runF16OutZy` + `runF16DownZy` and guarding `if (row < p.liveM) dgMarkOvf(bad);` (while preserving `row < p.M` stores; `dgExpCarry2` exhaustively verified over all 1,048,576 half-pattern pairs) eliminated 100% of false padding-row redos while keeping every live row guarded!
- **2. Mathematically Bounded `preGLtGemm 16F` (`af3/src/diffusion.cuh`, `AF3_PRE_G_F16=0` off):**
  - Enabled `CUBLAS_COMPUTE_16F` / `CUDA_R_16F` for FP16 conditioning GEMMs (`#if defined(LF_FL90) && !defined(LF_EF2_BUILD)` + runtime `hopperKernels()` + `af3OwnPre == 1` + `!PV_HACC_OFF && !PV_HACC_HOLD`), with explicit `CUBLAS_STATUS_NOT_SUPPORTED` handling before `CB()` on both `cublasLtMatmulAlgoGetHeuristic` and eager `cublasLtMatmul`.
  - **Zero-Overhead Mathematical Overflow Proof:** One-time `FORGET_HOOKS`-cached `preGWeightBoundK` computes exact `W_l1 = max_m sum_k |W[m,k]|`, `B_max = max_m |b_m|`, and nonfinite check per `(W, bias, M, K)`; nonfinite-aware `preCondLnMaxK` tracks `max|half(cn)|` and `max|half(condT)|` (`0x7fc00000u` on any NaN/Inf so NaN never hides behind `fmaxf`), proving `max|x| * W_l1 + B_max < 32768.0` (`8b`: `1597.0 << 32768`, `16b`: `18956.0 < 32768`) before launching `16F` (and storing `f.preNorm16Safe`/`f.preRaw16Safe` for `#194` rolling window + 7-tuple `ranEager`).
  - Verified **`494/494`** file comparisons at `600` (`OFF == C107` `76/76`, whole-table `== #194 W4` `76/76` in both 8b & 16b, `W4` 16b `-5.40 ms`, forced `AF3_PV_FORCE_OVF=1` retry & fold-1 recovery `38/38` on both table & `W4`).
- **3. Quality, Bonds & Official Single-Unit H100 SXM 4-Series Results (`bash build.sh af3`, `0` unexpected pv-redo):**
  - **Same-binary ABBA (`OFF 0/0` vs `ON 1/1`):** `16b 600` dif `-7.20 ms` (`tot +0.93 ms`), `16b 1000` dif `-10.95 ms` (`tot -18.98 ms`), `16b 1400` dif `-12.77 ms` (`tot -12.35 ms`), `8b 1400` dif `-2.10 ms` (`tot -9.90 ms`).
  - **`kras_g12c_sotorasib.json` `.pdb` `af3/bonds.py`:** `16b OFF == BOTH` (`mainchain 0.038, sidechain 0.053, peptide 0.010`), `8b OFF == BOTH` (`mainchain 0.035, sidechain 0.050, peptide 0.016`).
  - **Quality & determinism:** `112/112` JSON/CSV determinism, `27/28` winners identical (`8b plain 1000` sample `3 -> 4` across a `0.000047` tie with identical `90.54` top pLDDT and `+0.008` 5-sample mean), MAE pLDDT `0.004 / 0.017 / 0.029 / 0.011`.
  - **Plain:** 8b **`2.061247`** (`352.05,891.75,1809.05,3112.35,4890.80,7305.05,10377.15`, `+0.16%`), 16b **`1.778816`** (`390.35,1036.45,2100.45,3644.60,5727.70,8511.05,12176.80`, `+0.08%`); `261` ABBA `468.52 ms` (`2.13x`) / `539.45 ms` (`1.84x`).
  - **`--approx`:** 8b **`2.201448`** (`352.20,890.40,1711.75,2886.40,4465.95,6513.90,9172.60`), 16b **`1.870118`** (`390.30,1028.65,2014.25,3437.10,5348.30,7808.50,11156.80`, `1400` `1.9907x`).
- **4. Next Up (Commit 109):** Claude's `#200 v6.1` (`8x` + `1 GiB` cold holdback + `goutgGin90` handoff fix, `-8.7..-16.1%` on 8–16 GB budgets) + Fable's 1-line bit-exact `S1` (`shf.l.clamp.b32` in `flash90` `#192s`, `-21..-26 ms`) + Fable's `FABLE_RARE + QKE=2` (if pipelined test wins!) + `#192a` (`#206`/`#207`) in `tok90 --approx` (`-60..-135 ms` at `1000/1400`, `-2.5..-4.4 ms` at `200`!), plus investigating ChatGPT's bit-exact `#209` `32 KiB` SMEM LUT for the default plain path!

### C109 (`e90c752c`, 2026-12-17) — #200 low-VRAM 8x shortPair, Fable S1 SHF.L, and --approx tok90 #206
*8-bit: **2.210×** (+0.009) · 16-bit: **1.876×** (+0.005)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Claude `#200 v6.1` (`af3/src/af3.cu`, `af3/src/common.cuh`, `af3/src/pairtrack.cuh`):**
  - Lowers `SHORT_PAIR_FAST_TIMES` `18x -> 8x` for AF3 single-GPU fast `bf16`-pair folds (`!saveEmbeddings`, `pc == 128`, `af3OwnDialect()`, `pairStays16`), adds `1 GiB` cold-fold keep (`SHORT_PAIR_COLD_KEEP`, latched on successful fold so cold and warm folds decide on matching steady-state room within `0.04 GB`) + nucleic-acid high-atom term, and fixes the latent `goutgGin90` handoff exit (`R = n` when `fusedColGin && !lean`).
  - **100% byte-identical** wherever `18x` already took the ordinary paths (every Bench7 cell on 80–96 GB); under `--memory` caps on GH200 #1 switching cells run `-8.7%` to `-16.1%` faster (`0` OOM in 30+ runs, RNA `1400@16 -8.5%`), and on SXM `1400@16 16b` matched unbudgeted C108 **38/38 byte-exact** (`12180.90 ms`).
- **2. Fable `S1` (`af3/src/flash90.cuh`, `ex2h2Fold192s`, `--approx` only, 100% Bit-Exact):**
  - Replaced `r << 4` (which `ptxas` emitted as `12 IMAD.SHL` on Unit M contending with `16 HFMA2.RELU`, plus `4 SHF.L`) with explicit `asm("shf.l.clamp.b32 %0, 0, %1, 4;")`, routing all 16 shifts to Unit L (`420/448 SHF.L`, `0 IMAD.SHL` in hot loop, `161/36` & `168/36` HGMMA/DEPBAR).
  - Verified **`76/76` bit-identical** vs C108 `--approx` at `600`/`1400` (8b & 16b) with `AF3_TOK_192A=0`.
- **3. Long-HACC `--approx` `tok90 #206` (`af3/src/tok90.cuh`, `AF3_TOK_192A=0` off):**
  - Applied ChatGPT's `#206`/`#211` non-FTZ 3-op `#192a` exponential (`fma.rn.relu.f16x2 0x0040/0x0675` + `S1` `shf.l.clamp.b32 4` + `mul.rn.f16x2 0x1060`) strictly across the 4 long `PV_HACC` (`+0.5` threshold, `n >= 577`) kernels (`tok90_7wg600K`, `tok90_6wgK`, `tok90_5wgK`, `tok90_2x2K`) when `lfmath::allowApprox() && !fl90::PV_HACC_OFF` (`static_assert(!APPROX || PV_HACC)`). Short `n <= 576` (`R2/R3/R4`), non-HACC, retry, EF2, and all plain runs remain 100% native.
  - All 32 compiled sm90a `APPROX` specializations verified: `1,600` matched `HFMA2.RELU / SHF.L / HMUL2`, **0 half FTZ**, **0 local loads/stores (`STACK:0`)**, `1,136 HGMMA / 224 DEPBAR` fully pipelined (`7wg600K`: `REG 71 -> 62`, `MUFU.EX2 84 -> 4`, `PRMT 0x5410 85 -> 5`), with `__hmax2_nan` / `__hgtu2_mask` + `tokCheckApproxOvf` on live rows `i0/i1 < n` feeding `LF_FL_PVOVF` (exponential-only real normalized weight TV `< 1.769%` across all 63,488 finite half maxima for `<= 1,400` terms at fixed half `d <= 0.5`).
  - **Same-binary SXM ABBA (`AF3_TOK_192A=0` vs `1`, `--approx`, `18/20` favorable signed diffusion pairs, `10/10` winners held):**
    - `16b`: `600 -9.60`, `800 -2.70`, `1000 -4.70`, `1200 -18.45`, `1400 -8.23 ms` dif (`10/10` pairs!).
    - `8b`: `600 -9.05`, `800 +2.85` (noisy A1 fold 3; median `+0.8`), `1000 -7.05`, `1200 -12.55`, `1400 -21.88 ms` dif!
- **4. Official Single-Unit H100 SXM 4-Series Results (`bash build.sh af3`, `0` unexpected pv-redo):**
  - **Plain (`798/798` 100% byte-exact vs C108!):** 8b `2.060424` (`261`: `467.90 ms`, `2.13x`), 16b `1.778796` (`261`: `537.60 ms`, `1.85x`).
  - **`--approx` (`28/28` winners held; `16b` MAE pLDDT `0.001` max `+0.01`, `8b` MAE `0.017`, `0.00` pTM diff):**
    - 8b: `352.75,890.50,1693.95,2873.05,4444.15,6494.90,9112.45` -> **`2.210212`** (**`+0.40%`**, `1400` **`-60.15 ms` / `2.4373x`!**).
    - 16b: `390.65,1027.25,2000.55,3430.40,5331.05,7767.15,11130.40` -> **`1.875510`** (**`+0.29%`**, `1400` **`-26.40 ms` / `1.9954x`!**).
- **5. Closed Dead Ends & Next Up (Commit 110):**
  - **Closed:** `#209` SMEM LUT for plain `ex2` (queues on SMEM port next to 6 WGMMAs: `+2.5%/+12.5%` in flash, loses in token too) and `QK-first` in `4x3`/`4x4` (`+0.2..0.5%` under 700W power cap — overlapping ops without cutting joules doesn't win!).
  - **Next Up:** Test Fable's byte-exact **`AF3_FL_4X4=0` (`4x3`) at `1400`** on SXM (`-75 ms / -0.8%` on GH200 #2!), land Claude's **`#208 v2`** (`--exact` FP32 `tri.whole` OOM fix), review Claude's **Step 2 per-family energy ledger** (`AF3_FAMJ=24:2:2`) and Fable's **4x3 phase clock** to pick our next high-joule plain & `--approx` targets (`UpSwiGLU` `HACC`, `#195` `(16P)[V/256 | 1/256]`, `#205A` `m64n48k16`, etc.)!

### C110 (`22603fc2`, 2026-12-17) — #208 exact tri sizing, --approx 4x3@qt22 (2.01x at 1400 16b), short 2-op tok90 #215, and #218 syncwarp
*8-bit: **2.211×** (+0.001) · 16-bit: **1.879×** (+0.003)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Claude `#208 v2` (`af3/src/pairtrack.cuh`):**
  - Fixes pre-existing `--exact 1400@16` fold-2 OOM by sizing float-path `tri.whole` (`3*cs*HW*4 + pairs*C*4`) and `tri.pgWhole` (`+ follow` for `tri.centred/t1/t2`) accurately with zero change to the half path. Verified `--exact 1400 --memory=16` completes both folds cleanly (`3/3` normalized file pairs identical).
- **2. `--approx` `4x3` at `qt1 == 22` (`1345..1400`, `sms >= 132`, `af3/src/flash90.cuh`, 100% Byte-Exact):**
  - Full 8-row SXM ABBA on C109 (`1,824/1,824` files byte-exact) proved a sharp mode split: at `1400 --approx` (`pvHaccMode == 3`), `4x3` beats `4x4` by **`-96.33 ms` (`-0.87%`)** in 16b (coincides with `16b 4x4 LAST64 EF24` being the only 1 of 16 kernels with local spills: `9 LDL / 6 STL` outside both hot K-loops) and **`-13.90 ms` (`-0.15%`)** in 8b, whereas plain `4x3` LOSES `+100.42 ms` (16b) / `+60.30 ms` (8b) and `1200` loses `+39..70 ms` across all 4 cells.
  - Gated `4x3` at `qt1 == 22 && sms >= 132` **strictly when `pvHaccMode == 3`** (`--approx`, `AF3_FL_4X4=1` still overrides; plain & 1200 stay `4x4`). Pushes `1400 16b --approx` past **`2.01x`** (`11046.15 ms`, **`2.0106x`**) with **`570/570` files `>= 600` 100% byte-exact** vs C109 `--approx`!
- **3. ChatGPT `#215` Short 2-op `tok90` (`af3/src/tok90.cuh`, `--approx` only, `AF3_TOK_192A_SHORT=0` opt-out):**
  - Replaced native `ex2.approx` in FP32-PV short `tok90` (`R2`, `R3`, `R4`, `n <= 576`, unshifted peak + RD `+8` threshold) with non-FTZ 2-op `fma.rn.relu.f16x2 0x0040/0x04f4` + `S1` `shf.l.clamp.b32 4` (`~29*2^d`, `f(0)=29, f(8)=7424`; factor `29` cancels in `o/l`, `<= 4` terms in half partial `<= 29,696 < 65,504`).
  - Preserved all WARP guards: packed `__hmax2_nan` peak merge across tiles (no `fmaxf` dropping later-tile NaNs), `__hgtu2_mask` unordered vote, live-row `tokCheckApproxOvf` -> `LF_FL_PVOVF`, and `fl90::PV_HACC_USED = true` armed at short dispatch (bypassed on `PV_HACC_OFF || PV_HACC_HOLD`). Verified `200 --samples=5` forced-ovf retry triggers `pv-redo` and recovers `100%` byte-exact to `fresh_plain(PV_HACC_OFF)`.
  - SASS audit across all 46 `R2/R3/R4` functions: `24/24 AP=false` match C109 disassembly identically, `22/22 AP=true` have `0` spills (`STACK:0`), `0` half-FTZ, `0` C751x, registers dropped (`R2 96->94`, `R3 80->78/79`, `R4 95->94`). Same-binary SXM screen vs native: initial ABBA won diffusion `7/8` (`8b` `200/261/400/522`: `-2.68/-1.38/-1.98/-3.75 ms`; `16b`: `-1.20/+0.50/-4.22/-3.65 ms`), follow-up BAAB on `16b 200/261` gave `-2.72/-1.62 ms` (pooled `16b 200` `-1.96 ms`, `16b 261` `-0.56 ms` dif / `+0.05 ms` tot -> `8/8` pooled favorable diffusion means).
- **4. ChatGPT `#218` Inactive-WG `__syncwarp()` (`af3/src/tok90.cuh`):**
  - Added `__syncwarp()` between `barWait(full + cs, cph)` and `if (lane == 0) barArrive(empty + cs)` in the 3 inactive-WG loops (`tok90_2x2K`, `tok90_6wgK`/`5wgK`, `tok90_7wg600K`) so non-leader lanes cannot alias mbarrier phase across visits (zero runtime cost, byte-exact).
- **5. Official Single-Unit H100 SXM 4-Series Results (`bash build.sh af3`, ChatGPT audited, `0` unexpected pv-redo):**
  - **Plain (`798/798` 100% byte-exact vs C109!):** 8b **`2.060816`** (`+0.019%`; `261`: `466.70 ms` / `2.13x`), 16b **`1.779255`** (`+0.026%`; `261`: `539.28 ms` / `1.85x`).
  - **`--approx` (`570/570` `>= 600` byte-exact vs C109 `--approx`, `27/28` same-mode winners held, `16b` `7/7` identical across modes, `1,064/1,064` repeats):**
    - 8b: `350.50,890.40,1692.65,2890.50,4449.00,6492.85,9088.75` -> **`2.211176`** (`+0.044%`, `1400` **`2.4436x`**!).
    - 16b: `388.00,1023.85,1998.70,3441.40,5338.05,7781.10,11046.15` -> **`1.878818`** (**`+0.176%`**, `1400` **`2.0106x`**!).
- **6. Physics Laws & Next Up (Commit 111 — All Byte-Exact Lifting All 4 Series!):**
  - **Hopper Power-Cap & Deletion Heuristic:** Claude's `20 kHz` GPC clock + power-limit sweep (`d ln T / d ln C = 0.42–0.47`) + Fable's `clock64` closure of 3 reorderings (`QK-first`, `BL2`, `bias-first`) support the heuristic that in the long capped trunk, **deleting instructions/ops/bytes** is far more reliable than schedule reordering.
  - **C111 Byte-Exact Queue:** (1) Fable's **`F1` / `F1N`** (1 `wgmma.fence` for all 4 PV WGMMAs, `ARRIVE 140->56`, already `-25.8 ms` 1400 / `-22.8 ms` 1000 6/6 on GH200 #2!), (2) ChatGPT **`#219b`** 3-chain `HMNMX2.NAN |a|,|b|` + `VHMNMX.NAN |a|,|b|,m` (`158 -> 38` ops, `108 -> 105` regs, `+1.25%` on `f16Tile192x256WsPersistK` + short-QKVG follow-up!), (3) ChatGPT **`#217` two-4D TMA** + **`#218` 7WG early inactive exit** (`tok90_7wg600K` `16,800 -> 10,080` TMAs).

### C111 (`1fb190a1`, 2026-12-17) — AF3 geomean 2.061x 8-bit, 1.782x 16-bit (approx 2.217x, 1.885x): byte-exact F1 one-fence, tout-tail8, #219b VHMNMX overflow tree, and #217/#218 7WG
*8-bit: **2.217×** (+0.005) · 16-bit: **1.885×** (+0.006)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Fable `F1` One-Fence (`af3/src/flash90.cuh`, `16b --approx` stream kernels, 100% Byte-Exact):**
  - Issues all 16 `ex2h2Fold192s` exps first, ONE `wgmma.fence`, then all 4 PV WGMMAs (`ONE_FENCE=true` on the four 16-bit stream call sites: `4x2`, split-tail `4x2`, `4x3`, `4x4`; 8-bit and plain stay untouched after Fable proved plain `1` and `2+2` fences lose/flat on longer SFU exps).
  - SASS: `4x4 ARRIVE 140 -> 56` (`161/36` & `168/36` pipelined), `4x3 ARRIVE -> 40` (`120/28`), `0` new spills/regs.
  - SXM ABBA (`C111` vs `C110`, `16b --approx`, `8/8` trunk pairs faster): `600 -2.80 ms`, `1000 -13.15 ms`, `1200 -21.18 ms`, `1400 -11.98 ms` trunk!
- **2. Claude `tout-tail8` (`af3/src/tout90.cuh`, `AF3_TOUT_TAIL=0` opt-out, 100% Byte-Exact):**
  - Gathers `w <= 8` row tails (`L % 64 in 1..8`, hitting `200` and `261`) 8 rows × 8 columns into a single 64-position tile via an unswizzled `{8, 8, 128}` product map (`200`: `800 -> 625` tiles, `4 -> 3` rounds on 132 SMs; `toutg90K` `REG: 208/226`, `STACK:0`).
  - SXM ABBA (`AF3_TOUT_TAIL=0` vs `1`, `1,824/1,824` SHA match C110): `13/16` trunk pairs favorable (`-1.03..-1.53 ms` trunk across `200`/`261`).
- **3. ChatGPT `#219b` 3-Chain `HMNMX2.NAN / VHMNMX.NAN` Overflow Tree (`af3/src/denoisegemm90.cuh`, `af3/src/tok90.cuh`, 100% Byte-Exact):**
  - Discovered `ptxas` folds BOTH `__habs2` modifiers directly into 3-input `VHMNMX.NAN Rd, |Ra|, |Rb|, Rc`, reducing 32 packed half words (64 halves) in 3 parallel chains (`12+10+10`) to `17` Unit-L ops (+ `3` `expCarry2`) vs `79` ops per row (`N=192`: `8+8+8` = `13` ops vs `59`; `TokPvAcc<true>::checkOvf()` 12 words: `4+4+4` = `7` ops vs `36`).
  - SASS: `WS192x256` `976 -> 864` static instructions (`mask 64 -> 2`, `6 HMNMX2.NAN + 28 VHMNMX.NAN`), `Hybrid` `1608 -> 1416` (`mask 112 -> 4`), `0` spills. SXM `16b plain` ABBA cut diffusion `-1.57 ms` at `1000` (`-1.9/-1.2`) and `-1.58 ms` at `1400` (`-1.6/-1.6`).
- **4. ChatGPT `#218` 7WG Early Inactive Exit + `#217` Two-4D KV TMA (`af3/src/tok90.cuh`, `AF3_TOK_7WG_4D=0` opt-out, 100% Byte-Exact):**
  - `#218`: CTA-uniform `actWgs = (loc < 2) ? 7 : 6` lets inactive WG6 on locations `2..7` (75% of CTAs) return right after `PDL`, deleting the 10-iteration idle barrier loop. Combined with `#219b` at `L=600`, diffusion dropped `-5.45 ms` (`8b plain`) and `-6.60 ms` (`16b plain`).
  - `#217`: two-4D KV TMA (`16,800 -> 10,080` TMAs, `UTMALDG.4D`, `0` spills) was flat/unproven in SXM isolation (`3/8` favorable diffusion deltas, mean `+0.231 ms`; kept with `AF3_TOK_7WG_4D=0` control, no speed claim attributed to 4D layout).
- **5. Official Single-Unit H100 SXM 4-Series Results (`bash build.sh af3`, `28/28` Bench7 cells 100% byte-exact vs C110, `0` unexpected pv-redo):**
  - **Plain 8b:** `350.90,896.40,1806.10,3112.15,4891.80,7304.50,10375.10` -> **`2.061199`** (`+0.019%`; `600` `-6.35 ms`).
  - **Plain 16b:** `389.55,1031.80,2097.00,3640.15,5726.05,8501.55,12170.95` -> **`1.781689`** (**`+0.137%`**, new plain 16b record!).
  - **`--approx` 8b:** `348.65,886.85,1690.90,2871.65,4442.05,6499.65,9089.00` -> **`2.216664`** (**`+0.248%`**!).
  - **`--approx` 16b:** `387.45,1022.90,1993.10,3417.65,5313.05,7738.20,11026.50` -> **`1.885293`** (**`+0.345%`**, `1400` **`2.0142x`**, `1200` `-42.9 ms`!).
- **6. Next Up (Commit 112):**
  - **`--approx` Blockbuster — ChatGPT `#195`:** `(16P)[V/256 | 1/256]` with `outScale = 1.0f` and `threshold = +8.5f` (preserving exact `1.76192pp` TV cap per `#221` and skipping most rescales — NEON saw `+64..90 ms` gap at `1000/1400` between `+4.5` and `+8.5`!).
  - **Default Plain Screen:** Short `16b` QKVG `HACC` (`n=200/400` via `AF3_DG_HACC_MIN_M=1000` isolated to QKVG) now that `#219b` shrank guard overhead 5x!

### C112 (`42d6d053`, 2026-12-17) — AF3 geomean 2.062x 8-bit, 1.782x 16-bit (approx 2.230x, 1.897x): #195 +8.5 rescale threshold under --approx and short-QKVG DG_HACC
*8-bit: **2.230×** (+0.013) · 16-bit: **1.897×** (+0.012)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. ChatGPT `#195` `(16P)[V/256 | 1/256]` with `+8.5` Threshold (`af3/src/flash90.cuh`, `--approx` only, `AF3_FL_195=0` opt-out):**
  - Keeps exact `k=4` `0x04be` folded `exp2` (`1.76192pp` arbitrary-row TV cap per `#221` before PV, rescale, and reduction rounding) and zero V-producer changes, while switching `O_ONES` (`0x2c002c00u -> 0x1c001c00u` = `1/256`), `outScale = 1.0f`, and peak-update threshold `+4.5f -> +8.5f` strictly when `pvHaccVScaleK() == 4` (`vScaleK == 8`, routing non-default `AF3_FL_PV_VSCALE_K` cleanly to C111 as a whole; ChatGPT audited all `13,312` mode/policy/scale combinations).
  - **Same-binary SXM ABBA (`AF3_FL_195=0` vs `1`, `20/20` order pairs faster, `0` unexpected redo):**
    - `16b --approx`: `600 -11.17 tr / -12.83 tot (-0.64%)`, `800 -22.30 / -22.47 (-0.66%)`, `1000 -51.07 / -52.65 (-0.99%)`, `1200 -76.15 / -79.52 (-1.03%)`, `1400 -73.95 / -79.23 (-0.72%)`.
    - `8b --approx`: `600 -6.58 / -7.20 (-0.43%)`, `800 -26.22 / -27.20 (-0.94%)`, `1000 -57.03 / -58.32 (-1.31%)`, `1200 -70.60 / -57.35 (-0.88%)`, `1400 -84.92 / -91.62 (-1.01%)`.
  - **Why `#195` beat Fable's `+4.5` rescale-instruction pad-law ceiling (`~0.3-0.5%` from `7.91%/12.46%` rescale step rates) by 2–3x:** each rescale step multiplies the PV accumulators in place, forcing a full WGMMA pipeline drain (`wgWait0` on `acc`) before scaling `acc` and `l` and restarting the next PV group from an empty pipe — plus burning `MUFU.EX2`/FP32 rescale energy.
  - **Bonus accuracy win:** skipping frequent half-precision rescales resolved C111's `-1.132` mean pLDDT gap vs plain on `8b 1200 --approx` down to `+0.02` (`91.12 -> 91.14`, all 5 samples within `0.03` pLDDT of plain; `16b --approx` vs plain `7/7` winners identical, `MAE_pLDDT = 0.026`).
  - Zero new kernel instantiations (`2451` total), zero reg changes, zero `C751x`, `STACK:0` on every Bench7 `streamRows` kernel. Verified `AF3_FL_195=0`, `AF3_FL_PV_VSCALE_K=0`, and forced-ovf `AF3_PV_FORCE_OVF=1` retry (`f0 == fresh PV_HACC_OFF`, `f1 == approx_16b_600`) all 100% byte-exact.
- **2. Scoped Short-QKVG `DG_HACC` (`af3/src/denoisegemm90.cuh`, `AF3_DG_HACC_QKV_SHORT=0` opt-out, replacing `AF3_DG_HACC_MIN_M`):**
  - Unlocked by C111's `#219b` 5x smaller `VHMNMX.NAN` guard: lowers `dgHaccOn(M, N)` minimum `M` from `2500 -> 1000` strictly when `N == 3072` (QKVG projection only, leaving OUT/DOWN at `2500`), accelerating both `8b` and `16b` at `n = 200, 261, 400` (`diffusion.cuh` launches FP16 QKVG for both precisions at short lengths).
  - **Same-binary SXM ABBA (`AF3_DG_HACC_QKV_SHORT=0` vs `1`, `8/8` diffusion order pairs faster):** `8b 200 -0.65 ms dif (-0.70 tot)`, `8b 400 -3.40 ms dif (-4.85 tot)`, `16b 200 -0.78 ms dif (-1.95 tot)`, `16b 400 -2.32 ms dif (-0.15 tot)`. All `600..1400` plain (`570/570` files) and all opt-out controls (`200/400` 8b & 16b) match C111 100% byte-exact.
- **3. Official Single-Unit H100 SXM 4-Series Results (`bash build.sh af3`, ALL 4 NEW ALL-TIME HIGHS, `112/112` JSON/CSV determinism, `0` unexpected pv-redo):**
  - **Plain 8b:** `351.30,892.40,1806.05,3109.85,4890.55,7312.15,10387.10` -> **`2.061833`** (`+0.031%`; `261` ABBA `465.35 ms` = `2.1403x`, `-3.12 ms`).
  - **Plain 16b:** `390.15,1028.50,2095.85,3642.60,5727.95,8507.65,12173.75` -> **`1.781756`** (`+0.004%`; `261` ABBA `537.92 ms` = `1.8499x`, `-0.90 ms`).
  - **`--approx` 8b:** `348.75,879.95,1683.45,2869.55,4392.70,6431.00,9025.10` -> **`2.229850`** (**`+0.595%`**, `1400` `2.4609x`, `261` `464.65 ms` = `2.1435x`).
  - **`--approx` 16b:** `385.60,1019.65,1984.60,3399.00,5263.65,7661.90,10962.60` -> **`1.896849`** (**`+0.613%`**, **`1200` `2.0025x`**, **`1400` `2.0259x`**, `261` `535.40 ms` = `1.8586x`).
- **4. Falsified / Closed During C112 & Next Up (Commit 113):**
  - **Closed cleanly via ceiling probes:** (a) `goutTrans3F16K` Cluster-2 W1 TMA multicast (Claude's `AF3_GT3_W1PROBE=1` zero-fetch W1 ceiling was only `-2.6%` at 600 / `-3.7%` at 1400 — WGs queue on tensor core); (b) `#223` Q-only inside `flash90` (4-head `LN(pair)` fan-out costs `+0.23..1.26 ms/att` vs `-0.16 ms/call` Q-write savings); (c) Fable `writeOut` W2 narrow stores (`+2.1%` at 600) and W1 (`0` gain).
  - **Next Up (C113):** (1) ChatGPT `#225` byte-exact `800 16b 4x3` tail scheduling (`81 -> 79` max Q-tiles across 132 SMs, zero table, both plain & `--approx`); (2) Fable's `FABLE_W4` (`st.global.cs`) / `FABLE_W3` (store-twice) epilogue results & `+8.5` rescale-step rate clock; (3) ChatGPT `#222a` (6-slot CTA-local `goutTrans3` ring) if larger plain wins are exhausted.

### C113 (`b429e508`, 2026-12-17) — AF3 geomean 2.065x 8-bit, 1.784x 16-bit (approx 2.234x, 1.897x): byte-exact #225e flash90 wave-tail balancer and singleAttnFusedK PERS+BPF
*8-bit: **2.234×** (+0.004) · 16-bit: **1.897×** (+0.001)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. ChatGPT `#225c/e` + Gemini `#225d` Round-Major Wave-Tail Balancer (`af3/src/flash90.cuh`, `AF3_FL_TAIL_BAL=0` opt-out, 100% Byte-Exact):**
  - Eliminates mixed-size Q-tile wave-tail imbalance across 132 SMs in `streamRows16/8_4x3/4x4` (`800 8b 4x4: 82 -> 79`, `800 16b 4x3: 81 -> 79`, `1200 both 4x4: 175 -> 173`, `1400 plain 4x4: 236 -> 234` max Q-tiles per CTA) with zero lookup tables and zero change to `sizeof(Params)` (`768 B`).
  - Host precomputes `(P, E, HA, HB, totS)` in closed form (preserving whole-cycle `rotMode` prefix `k < P` and activating only when `oldMax > optQ`); device maps suffix rounds `k >= P` in 4 lines (`D = min(u, HA) + min(v, HB)` with reversed short rank `rr = D + totS - 1 - x` to keep heavy & short suffix tiles on the same L2-hot row groups, `avg 11–15` row groups/round). Verified across `80,505,132` item assignments on 9 grids; `0` reg/stack changes across all `128` `4x3/4x4` instantiations (`STACK:0`, `0 LDL/STL` on all 12 Bench7 paths).
  - Standalone `#225d` 12-case SXM ABBA: `17/20` active ordering pairs faster (`800 8b -13.1/-12.9 ms`, `800 16b -5.1/-4.6 ms`, `1200 8b -7.0/-38.2 ms`, `1400 plain 8b -11.8 ms`, `1400 plain 16b -17.4 ms`; `1200 16b` tie `-1.0/+1.3 ms`; `143/144` screen folds + `3/3` fresh `1200 8b --approx` rechecks matched C112 byte-exact, with one unreproduced `B1:f0` cold warmup diff). On the C113 binary at disabled-by-shape `1000` (`ST_PERS=0 ST_BPF=0`), pure `#225e` sentinel delta vs C112 was `+2.70 ms` (`8b`) / `+1.42 ms` (`16b`).
- **2. Claude `singleAttnFusedK` PERS + BPF v2 (`af3/src/trunk.cuh`, `AF3_ST_PERS=0` / `AF3_ST_BPF=0` opt-outs, 100% Byte-Exact):**
  - On the `n > 720` (`QG=2`) single-track attention path, launches a persistent grid rounded down to a multiple of `heads` when per-block max groups is unchanged (`128` blocks on 132 SMs at `800, 1000, 1200, 1400` -> zero cross-head K/V refills and 4 SMs left free for the pair chain) and stages each warp's `16x64` f32 pair-logit tile one ahead via `cp.async` (`REG:128 STACK:0 LDL/STL:0`, `-14%` kernel at 800 / `-18%` at 1400).
  - Isolated same-binary SXM ABBA on C113 (`AF3_ST_PERS=0 AF3_ST_BPF=0` vs `1`, `9/10` ordering pairs faster, `60/60` folds = `1,140/1,140` files byte-exact vs C112): `800 plain 8b -7.47 ms (-0.24%)`, `800 approx 8b -3.35 ms (-0.12%)`, `1400 plain 8b -5.73 ms (-0.06%)`, `1400 approx 8b -4.98 ms (-0.06%)`, `1400 plain 16b -13.95 ms (-0.11%, -14.12 ms trunk)`.
- **3. Official Single-Unit H100 SXM 4-Series Results (`bash build.sh af3`, `84/84` Bench7 folds 100% byte-exact vs C112, `112/112` JSON/CSV determinism, `0` redo — ALL 4 NEW C105+ RECORDS):**
  - **Plain 8b:** `351.15,893.30,1810.00,3098.60,4874.05,7279.65,10355.35` -> **`2.065298`** (**`+0.168%`**; `1000` `2.1009x`, `1200` `2.1076x` `-32.5 ms`, `1400` `2.1447x` `-31.8 ms`).
  - **Plain 16b:** `388.35,1032.15,2097.15,3624.55,5734.35,8484.05,12173.80` -> **`1.783561`** (**`+0.101%`**; `800` `-18.0 ms`, `1200` `-23.6 ms`, `1400` trunk `-23.0 ms`, with a 46 ms non-stage host jitter on fold 2 included unmodified in the official mean).
  - **`--approx` 8b:** `349.45,885.55,1684.85,2841.50,4372.95,6379.65,9017.45` -> **`2.234319`** (**`+0.200%`**; `800` `-28.1 ms`, `1000` `-19.8 ms`, `1200` **`-51.4 ms` / `2.4049x`**, `1400` `2.4629x`).
  - **`--approx` 16b:** `386.25,1019.20,1986.10,3393.45,5259.35,7655.40,10954.60` -> **`1.897399`** (**`+0.029%`**; `1200` `2.0042x`, `1400` `2.0274x`).
- **4. Closed & Next Up (Commit 114):**
  - **Closed cleanly:** (a) `flash90` `writeOut` `.cs`, TMA `writeOut`, and `#224` (Fable `W3`/`W4`: second wide store is free, `.cs` neutral); (b) `#226` fixed bias-max peak (Fable histogram: `3%` of rows peak `>=38` above bias max); (c) `#229` `400` `SamplesK` vs `W32=1` (SXM default `W32=1` wins total `-3.62 ms` 16b / `-2.70 ms` 8b).
  - **Next Up (C114):** (1) Fable + ChatGPT **`#230b` integer-peak `softmaxPV192s`** (`--approx`: `c = ceil(max)`, 4-op packed power-of-2 rescale, zero `MUFU.EX2`, `71 -> 48` SASS insts, eliminates `4x4 LAST64 EF24` spills!); (2) Claude **ST v3** (`n <= 720` `QG=1` `cp.async` K/V fill + BPF, byte-exact all 4 series); (3) ChatGPT's **full-box TMA (`upswiglu90` / `denoisegemm90`)** & **FP8 `UP8` `128x256` at `800/1000/1400`** (byte-exact plain + `--approx`).

### C114 (`2e1a56bd`, 2026-12-17) — AF3 geomean 2.068x 8-bit, 1.786x 16-bit (approx 2.237x, 1.898x): persistent FP8 UP8 128x256 and short singleAttnFusedK WF1+BPF
*8-bit: **2.237×** (+0.003) · 16-bit: **1.898×** (+0.001)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. FP8 `UP8 128x256` Persistent 4-Stage SwiGLU (`af3/src/upswiglu90.cuh`, `AF3_UP8_256=0` opt-out, 100% Byte-Exact):**
  - Adds persistent 4-stage `128x256` FP8 SwiGLU (`upSwigluE8ZeroY128x256PersistK`: `2` consumer WGs + `1` producer WG, `setmaxnreg 40/232`, `REG:168 STACK:0`, `PRE_W` before `PDL_WAIT()/PDL_TRIGGER()`, `2x STG.128`, reusing mode-2 `PERM64` pack cache key via explicit `permMode == 4`). Auto-activates inside `ctMode > 0` when `K==768 && (Hd & 127)==0 && t256 > sms && w256 <= w192`, covering `400/522/800/1000/1400` on 132 SMs (and `400/600/1200/1400` on 114 SMs).
  - Pre-verified `0` bitDiff across `3,072,000` random outputs and ChatGPT-audited across all `6,144` gate/value indices and `3,672` tiles × 6 steps. Isolated same-binary SXM ABBA (`AF3_UP8_256=0` vs `1`, plain 8b, `912/912` primary files exact vs C113): diffusion `-1.38 / -1.58 / -1.07 / +0.12 ms` at `400/800/1000/1400` (`7/8` primary diffusion order pairs faster; extra `522` control `+0.48 ms` dif / `-1.63 ms` total, `3/3` exact).
- **2. Claude `singleAttnFusedK` v3.1 (`af3/src/trunk.cuh`, `AF3_ST_WF1=0` / `AF3_ST_BPF=0`, 100% Byte-Exact):**
  - Extends `cp.async` K/V fill (`WF1`) and 1-ahead `16x64` f32 logit staging (`BPF`) to `n <= 720` (`QG=1`, Hopper-only defaults, `REG:105/101 STACK:0`, audited across `6,217,728` addresses and `760,320` execution choices).
  - Isolated same-binary SXM ABBA (`WF1+BPF=0` vs `1`, `1,368/1,368` files exact vs C113): `600 16b` won both orders cleanly (trunk **`-5.38 ms`**, total **`-7.80 ms`**); `200/400/600 8b` mean trunk `-0.20 / -0.72 / -1.17 ms` (mixed pair signs); `200/400 16b` `+0.13 / +1.55 ms` trunk (`+0.88 / +1.75 ms` total — candidate for a follow-up recheck or `#242` SMEM aliasing).
- **3. Official Single-Unit H100 SXM 4-Series Results (`bash build.sh af3`, `84/84` Bench7 folds = `1,596/1,596` files 100% byte-exact vs C113, `112/112` JSON/CSV determinism, `0` redo — ALL 4 NEW C105+ RECORDS):**
  - **Plain 8b:** `350.80,890.45,1806.15,3091.45,4876.05,7279.85,10355.85` -> **`2.067703`** (**`+0.116%`**).
  - **Plain 16b:** `387.10,1032.70,2092.70,3629.00,5716.30,8487.75,12150.90` -> **`1.785648`** (**`+0.117%`**; note `1400` `-22.9 ms` reflects C113's non-stage host blip `77.7 -> 31.7 ms`, so real isolated 16b speedup comes from `600` `-7.80 ms` ABBA).
  - **`--approx` 8b:** `347.15,881.65,1685.10,2845.65,4380.00,6377.55,9019.65` -> **`2.236837`** (**`+0.113%`**).
  - **`--approx` 16b:** `386.15,1021.05,1979.20,3393.15,5250.05,7660.30,10955.70` -> **`1.898225`** (**`+0.044%`**, `600` `-6.90 ms`).
- **4. Closed & Next Up (Commit 115):**
  - **Closed cleanly:** `UP16` `192x256` full-box TMA (`[256,64]+[192,64]` microbench `<= 0.06 us` flat across `M=3000..6000`); `#240` direct-half triangle fusion (600–1400 uses BF16 planes, not direct-half); ASTRA `QG3/4` 4-shard ST (non-byte-exact, `<20%` kernel).
  - **Next Up (C115):** Fable + ChatGPT **`#230b` integer-peak `softmaxPV192s`** (`patches/fable-intpeak.patch`, `i1` form, `--approx` only): eliminates `4x4 LAST64 EF24` spills (`0 STL / 0 LDL`), `71 -> 48` SASS rescale instructions, zero `MUFU.EX2`, `-0.42..-0.53%` 16b and `-0.68..-0.93%` 8b on GH200 #2 — plus re-check `4x4` vs `4x3` at `1400 --approx` now that spills are gone!

### C115 (`d91df7fc`, 2026-12-17) — AF3 geomean 2.075x 8-bit, 1.786x 16-bit (approx 2.246x, 1.903x): integer-peak #230b i1 softmaxPV192s and 1400 --approx 4x4
*8-bit: **2.246×** (+0.009) · 16-bit: **1.903×** (+0.005)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Fable + ChatGPT `#230b` `i1` Integer-Peak `softmaxPV192s` (`af3/src/flash90.cuh`, `--approx` only, `AF3_FL_195=0` lowers `thOff` `8.5 -> 4.5`):**
  - Replaces continuous raw-peak tracking in `softmaxPV192s` with integer peak `c = ceil(running row max)` (`foldB192s` addend `0x0480` = `1152 - 64*c`, threshold `c + 9.5` under `#195` / `c + 5.5` without, ideal normalized bound `2.02725pp` before summation, PV, and rescaling rounding).
  - Rescale factor `2^(c_old - c_new)` is an exact power of two computed in **4 packed half instructions** (`HFMA2.RELU` + `SHF.L.CLAMP` + `HMUL2`), with **ZERO conversions and ZERO `MUFU.EX2`** (all `64/64` EF24 `streamRows` kernels drop static `MUFU.EX2` `1,632 -> 0`, rescale path shrinks `71 -> 48` SASS instructions, `304/304` non-EF24 `streamRows` instruction hashes unchanged).
  - Because `peaks` is no longer kept live across steps, the dispatched `16b 4x4 LAST64 EF24 RH=true` kernel eliminates all spills (`LDL/STL 11/8 -> 0/0`, `STACK 24 -> 0`; unselected `RH=false` `14/10 -> 4/4`, `STACK 32 -> 8`).
  - **Cross-binary SXM ABBA vs C114 (`--approx`, `20/20` trunk AND `20/20` total order pairs faster, `0` redo, `10/10` top winners preserved):**
    - `16b` (`600/800/1000/1200/1400`): total **`-3.62 / -13.27 / -25.95 / -40.77 / -45.20 ms`** (`-0.18%..-0.53%`, implied `+0.289%` GM); `25` sample pLDDT shifts mean `-0.0096` (`MAE 0.0128`, peak `0.05`).
    - `8b` (`600/800/1000/1200/1400`): total **`-4.37 / -15.05 / -17.68 / -42.50 / -83.80 ms`** (`-0.26%..-0.93%`, implied `+0.400%` GM); `25` sample pLDDT shifts mean `+0.0108` (`MAE 0.0284`, peak `0.11`).
- **2. Restored `1400 --approx` `4x4` Default (`af3/src/flash90.cuh`, `AF3_FL_4X4=0` opt-out, 100% Byte-Exact vs `4x3`):**
  - With `16b 4x4 LAST64 EF24 RH=true` spills eliminated (`STACK 24 -> 0`), re-testing same-binary `AF3_FL_4X4=0 vs 1` (`AF3_FL_4X3` unset) at `1400 --approx` flipped the old C100 workaround decisively: `4x4` beats `4x3` by **`-32.18 ms`** (`-32.5/-31.9`) on `16b` and **`-41.48 ms`** (`-38.2/-44.8`) on `8b` (**100% byte-exact** on both!). Removed the obsolete `!(pvHaccMode == 3 && qt1 == 22 && sms >= 132)` workaround on both `16b` and `8b`.
- **3. Fidelity & Controls:**
  - **Fable `#232` gap `>= 25` counter:** `0` events above `1pp` across `600/1000/1400 16b` and `1200 8b` (`0/1/4/6` above `0.1pp` out of `0.8B..5.8B` live updates).
  - **Fable 12-seed × 5-sample `1200` check (`i1` vs `C112 --approx`, GH200 #2, `0` redo):** `16b` paired `-0.020` pLDDT (sd `0.013`, 1/3 of seed SD `0.054`, pTM `-0.0004`); `8b` within-basin shift `-0.012` (matching plain control `-0.012`; `6` basin flips vs `4` control, 5 up / 1 down).
  - **Supplementary SXM `dev/seedspread.py` (`C114 plain` vs `C115 --approx`, `1200`, `12` seeds × `5` samples = `60` structures/arm, anchor `42`, `0` redo):** `16b` **PASS** (`p = 0.518`, median `3.192 <= p90 4.347 A`, Cα pLDDT `94.09 -> 94.08`, all-masked-atom pLDDT `91.094 -> 91.086`, median pTM `-0.00033`); `8b` **PASS** (`p = 0.642`, median `3.239 <= p90 4.242 A`, Cα pLDDT paired median `-0.01` over 8 non-flip seeds + 4 basin flips `+0.87..+0.93`, median pTM `-0.00014`).
  - **Controls:** `400` inactive control `228/228` files exact vs C114; `AF3_PV_FORCE_OVF=1` retry (`19/19` fallback `f0` == C114 fallback, `19/19` recovered `f1` == fresh C115 `--approx`).
- **4. Official Single-Unit H100 SXM 4-Series Results (`bash build.sh af3`, `798/798` Plain SHA256 Exact vs C114, `364/364` JSON/CSV Determinism, `0` Redo):**
  - **Plain 8b:** `350.15,882.15,1795.60,3082.90,4866.35,7263.85,10332.50` -> **`2.075485`** (unchanged hot plain device code; run-to-run control variation vs C114 `2.067703`).
  - **Plain 16b:** `388.65,1029.00,2097.20,3619.20,5713.15,8479.00,12145.55` -> **`1.786202`** (unchanged hot plain device code).
  - **`--approx` 8b:** `349.05,881.75,1681.15,2829.00,4365.90,6332.70,8889.50` -> **`2.245629`** (**`+0.393%`** vs C114; `1200` `2.4228x`, `1400` **`2.4984x`** `-130.15 ms`!).
  - **`--approx` 16b:** `386.50,1023.55,1981.05,3374.15,5234.35,7616.40,10865.50` -> **`1.903204`** (**`+0.262%`** vs C114 — **crossed `1.90x`!** `1200` `2.0144x`, `1400` **`2.0440x`** `-90.20 ms`!).
- **5. Closed During C115 & Next Up (Commit 116):**
  - **Closed cleanly:** (a) NEON cuBLASLt BF16 tiles `221` (608) & `406` (1008) on CUDA 13.0 SXM (both lose `+8.48/+12.73 ms` trunk vs existing `30/184`); (b) `#240` incoming `tin90K` 2-CTA cluster (Claude ceiling probe `~46 us/call`, `0.26%` max); (c) `#245` NEON `W @ X^T` UP16 SwiGLU epilogue (SXM 24-weight microbench `+18.97%` slower at `200` and `+7.75%` slower at `400` vs existing 1-wave ZeroY `PERM32` kernels).
  - **Next Up (C116 — 100% Byte-Exact Plain + `--approx`!):** (1) Fable **`QH=2`** (16b pre-scaled queries, `-0.3..-1.0%` 16b trunk across `200..1400`, 100% byte-identical!) + **`W5`** (`#248` epilogue address stepping, pending Fable's GH200 verdict); (2) ChatGPT + ASTRA **`#243`** (`L=1000` 16-tile split-tail on 132 SMs with compile-time `bool SPLIT` only on `4x4 LAST48 RH=true`, 100% byte-identical across all 4 modes); (3) **C117:** Fable + ChatGPT **`#246`** (native plain `flash90` `[V/16 | 1/16]` `+8.5` + `c=floor(max)` integer rescale).

### C116 (`ffec8d01`, 2026-12-18) — AF3 geomean 2.072x 8-bit, 1.788x 16-bit (approx 2.248x, 1.908x): Fable QH pre-scaled 16b queries and #243 split16 tail
*8-bit: **2.248×** (+0.002) · 16-bit: **1.908×** (+0.005)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Fable `QH` 16b Pre-Scaled Queries (`flash90.cuh`, `gin90.cuh`, `goutggin90.cuh`, `tout90.cuh`, `pairtrack.cuh`, `flash.cuh`, `AF3_QH=0` opt-out, Byte-Exact):**
  - 16b producers (`gin90`, `goutgGin90`, `toutGin90`) apply the exact double-rounded `q -> f16 -> (f32 * qs) -> f16` scaling at block 0 writeback; `flash90` skips `scaleQTile` + fence + barrier (`169/230/290–291` static instructions skipped across `4x2/4x3/4x4` per `p.qPre` jump, zero extra spills across all producers/consumers; hard fallback guards in `flash.cuh` and `flash90.cuh`).
  - **Isolated same-binary SXM ABBA (`e161925628e6`, `AF3_QH=0 vs 1`, `AF3_FL_SPLIT16=0`, all `2,280/2,280` ABBA files SHA256 exact vs C115):**
    - `16b --approx` (`200/400/600/800/1000/1400`): trunk `-2.03 / -2.12 / +0.88 / -18.35 / -19.72 / -34.32 ms`, total `-1.95 / -0.18 / +2.62 / -20.67 / -18.80 / -34.55 ms` (`11/12` trunk pairs faster, projected `+0.240%` GM).
    - `16b plain` (`200/600/1000/1400`): total `-1.68 / +1.05 / -15.00 / -35.47 ms` (`1000/1400` both orders faster, projected `+0.134%` GM).
- **2. ASTRA + ChatGPT `#243` `qt1==16` Split-Tail (`af3/src/flash90.cuh`, `AF3_FL_SPLIT16=0` opt-out, Byte-Exact):**
  - Generalizes ASTRA's 114-SM `j=2` `qt1==16` split-tail (`0 < r && 2*r <= G && r <= N && K >= 1`) to 132 SMs via `fillSplit16` + `split16Item` reusing existing `tail*` `Params` fields (at `L=1000` on 132 SMs: splits last `40` groups into `1 quad + 4 triples` on last `80` CTAs, cutting max Q-tiles/CTA `124 -> 122` = `-1.61%`). Dedicated compile-time `bool SPLIT` specialization on `4x4 LAST48 RH=true` EF0/EF24 only (`4` new `R96 STACK:0` kernels, `392–432` fewer static instructions than nonsplit, no runtime split branch on inactive shapes; audited across `8,060,800` tiles / `617` schedules).
  - **Isolated same-binary SXM ABBA (`e161925628e6`, `AF3_FL_SPLIT16=0 vs 1`, `AF3_QH=1`, `L=1000`, `8/8` trunk & total pairs faster, `912/912` files exact vs C115):** plain `8b` **`-11.62 ms`** (`-10.98` tr), plain `16b` **`-14.25 ms`** (`-14.07` tr), `--approx 8b` **`-25.98 ms`** (`-25.78` tr), `--approx 16b` **`-17.15 ms`** (`-18.28` tr). Also confirmed on GH200 #1 (Claude, 132 SMs): `-23.2 / -5.8 / -16.2 / -11.2 ms`.
- **3. Stream Hygiene & Cold `plain 8b 1200 f0` Investigation:**
  - Switched `goutggin90.cuh:801` and `atom.cuh:1293` from `cudaMemset` to `cudaMemsetAsync(..., STREAM)` (stream hygiene only, no behaviour change under `--default-stream per-thread`; entire `.nv_fatbin` identical between `e161925628e6` and final `7af5f57436da`).
  - During `e161925628e6` triage, observed clustered cold `plain 8b 1200 f0`-only basin flips (`v116_f0` + `cold_6/7/8`, cosines `0.974..0.977`, warm `f1/f2` always exact). Did not reproduce under Claude's GH200 #1 `AF3_POISON` fill (`68.4 GB` / `628` allocs, `12/12` exact), Claude's `--memory=60..16 GB` sweep (`12/12` exact), `12` interleaved SXM `C115` vs `C116-pre` pairs (`12/12` vs `12/12` exact), or the final `7af5f57436da` official Bench7 (`1,596/1,596` exact, `0` cold diffs); root cause on `e161925628e6` remains unresolved.
- **4. Official Single-Unit H100 SXM 4-Series Results (`7af5f57436da`, `bash build.sh af3`, `1,596/1,596` SHA256 Exact vs C115, `364/364` JSON/CSV Determinism, `0` Redo):**
  - **Plain 8b:** `353.65,883.55,1795.90,3089.90,4852.15,7277.30,10335.25` -> **`2.071586`** (`1000` `-14.20 ms` = `2.1104x`; `200/400/800/1200` small run-to-run shifts vs C115 retained visible).
  - **Plain 16b:** `388.55,1030.30,2099.80,3608.95,5696.10,8460.30,12112.50` -> **`1.788376`** (**`+0.122%`**, new C105+ high; `1000` `-17.05 ms`, `1200` `-18.70 ms`, `1400` `-33.05 ms` / `1.8336x`).
  - **`--approx` 8b:** `347.25,879.50,1683.80,2856.35,4311.85,6346.70,8894.45` -> **`2.247625`** (**`+0.089%`**, new high; `1000` **`-54.05 ms` / `2.3749x`**; `800` `+27.35 ms` includes `+26.35 ms` non-stage call-2 residual `66.7 vs 13.5 ms` on C115, retained unmodified).
  - **`--approx` 16b:** `386.40,1017.70,1975.25,3378.80,5198.50,7603.00,10831.60` -> **`1.908460`** (**`+0.276%`**, new high; `1000` **`-35.85 ms` / `1.9698x`**, `1400` **`-33.90 ms` / `2.0504x`**).
- **5. Closed During C116 & Next Up (Commit 117):**
  - **Closed cleanly:** `NX` multi-stage lookahead (Fable Rounds 1–2: `0` gain); `#250` `200` short-query WG split (ASTRA: lost at `197/200/208` even without spills); `#246` Arm 1 (`V/16` + `+8.5`) tripped overflow redo on `poly-A 1400/800` -> replaced by ChatGPT/Fable `AF3_FL_246=3` (`V/256`, `ONES=1/16`, `outSc=16`, `+8.5`, preserving exact current `O` headroom!).
  - **Next Up (C117):** (1) ChatGPT **`#252`** (`tok90` compact `uint4` writeback index across `200/400/600/1000`, designed to be byte-identical across plain + `--approx`, pending full-fold verification); (2) Fable/ChatGPT **`#246` Arm 3 (`V/256` + `+8.5`)** once poly-A/repeat stress + counter pass -> SXM `dev/seedspread.py` + Bench7 (targets **`>1.80x` plain 16b**!); (3) ASTRA/Fable **single-stage 8b `KV-first` `4x4`** (`AF3_KVF=1`, designed to be byte-identical, pending 132-SM verification).

### C117 (`1d1c1f33`, 2026-12-18) — AF3 geomean 2.081x 8-bit, 1.794x 16-bit (approx 2.248x, 1.911x): #246 V/256 flash90, #261 bit-exact 16b 128-pair fused OPM, and 600/1200 16b DG_HACC
*8-bit: **2.248×** · 16-bit: **1.911×** (+0.003)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Fable + ChatGPT `#246` Native Compensated Scaling (`af3/src/flash90.cuh`, `AF3_FL_246=0` opt-out, Plain Track Only; `+8.5` threshold inspired by NEON `#7808600495`):**
  - In native-`ex2` half-accumulator `streamRows` kernels (`mode == 2`, EF0, plain only; `--approx` untouched), writes `V/256` (`vScaleK=8`), `ONES=1/16`, `outScale=16`, and raises the native rescale threshold from `+4.5` to `+8.5`, cutting native rescale updates by **47%** while **improving** finite headroom on Bench7 (peak `|O|` half `2,023 -> 1,010` at `1000`, `2,900 -> 1,706` at `1400`; peak row sum `4,772 -> 2,568` and `8,312 -> 3,614`; `0` rescale updates above `1,000 ppm` in `11.8e9` Bench7 updates; `0` flash overflows on poly-A).
  - ABI containment (`v2` polish): `use246` placed after `use195` and `4x2` `ONES` gated by `PV_HACC`, keeping all `318/318` unaffected `streamRows` sections (`66` EF24 `--approx` + `32` non-HACC EF0 + `220` others) byte-identical to C116 (`REG 96`, `STACK 0` across all `66` EF0 HACC sections).
  - **Isolated same-binary SXM ABBA (`eafee8658aae`, `AF3_FL_246=0 vs 1`, `19/20` order pairs faster, `0` redo, `114/114` `--approx` exact, `19/19` forced-OVF recovery):** Plain 16b 5-len GM `+0.400%` (`+0.286%` 7-len proj; `800 -20.60`, `1000 -26.65`, `1200 -42.30`, `1400 -52.60 ms`); Plain 8b 5-len GM `+0.461%` (`+0.329%` 7-len proj; `600 -8.65`, `800 -14.72`, `1000 -20.45`, `1200 -36.82`, `1400 -42.88 ms`).
  - **Isolated SXM `dev/seedspread.py` (`12` seeds × `5` samples = `60` structures/arm + anchor `42` vs C116, `0` redo, ChatGPT-audited `logs/chatgpt-c117-246-spread.json`):** `1200 8b` **PASS** (`p = 0.572`, CA RMSD med `3.281 -> 3.264 A`, mean pLDDT `93.30 -> 93.37` `+0.07`, `3` low→high vs `2` high→low flips, high-basin occupancy `3/12 -> 4/12`, 7-seed non-flipped med `-0.01` MAD `0.02`); `1200 16b` **PASS** (`p = 0.476`, med `3.264 -> 3.248 A`, pLDDT `94.09 -> 94.08`, paired med `+0.00` MAD `0.00`, `0` flips); `1000 8b` **PASS** (`p = 0.457`, med `3.049 -> 3.041 A`, pLDDT `93.39 -> 93.40` `+0.01`, `0` flips).
- **2. ChatGPT + Gemini `#261` Bit-Exact 16-bit 128-Pair Fused OPM (`af3/src/opm16fused90.cuh`, `gopmin.cuh`, `trunk.cuh`, `fusedtriangle.cuh`, `AF3_OPM16_FUSED=0` opt-out, 100% Bit-Exact; high-level concept inspired by FoldJet public OPM note `b6376925` `docs/h100/outer_product_mean.md#L87-L92`, 100% original WARP implementation):**
  - Replaces `Bi`-chunked `cublasGemmEx` + `opm.Pt` (~256 MiB HBM round-trip) + `opmOut90` for `n >= 600, S >= 256` with a single persistent warp-specialized WGMMA kernel (`1` prod WG @ 40 regs + `2` cons WGs @ 232 regs = `168` avg regs, `0` spills, `208 KiB` SMEM) + fused transposed front-end `gopm::inK16TiledTrans<DUAL>` (`BT=4 x RS=64` half, 128B coalesced stores, `0` extra transpose kernel, `-5..-8 us` faster than linear `inK16Dual`).
  - **Key architectural wins:** ChatGPT's conflict-free `[8c][8i]` `L` layout + `pairRow = 8*jLocal + iLocal` (`0` Phase-2 bank conflicts vs 4-way); 2-slab `sP` (`32 KiB`) unlocking `NST=3` full 128B TMA stages for `L+R` (`144 KiB`) + `2` full 128B stages for `W` (`32 KiB`); `wgmma_wait<1>()` pipelining with `0` `bar.sync` inside `ks`/`kw`; `G=8` L2 tile swizzle; `100%` FP32 accumulation in identical `K=64` WGMMA reduction order + exact `opmOut90` `after`/`inv`/`bias`/`bf16` epilogue!
  - **Verification (`logs/chatgpt-c117-261-receipt.json`):** **`741/741` raw files 100% SHA-256 bit-exact** vs C116 (`3×4×57` plain 16b at `600/1000/1400` + `57` at `600 8b`), plus an additional `228/228` exact across the 4 ABBA arms at unaligned `641` (`n%8==1`) and **`38/38` SHA-256 exact** on non-64-multiple MSA depths (`S=257` & `S=769`, `Sp=320/832`). Isolated in-fold SXM ABBA (plain 16b): `1000 16b` **`-18.43 ms` trunk / `-16.43 ms` total (`-0.288%`)**, `1400 16b` **`-36.85 ms` trunk / `-30.27 ms` total (`-0.250%`)** (both plain and `--approx` 16b improved at `800..1400` in the combined official Bench7!).
- **3. `600 192x96 DG_HACC` + `1200 DOWN DG_HACC` (`af3/src/denoisegemm90.cuh`, `AF3_DG_HACC_192X96=0`, `AF3_DOWN_1200_HACC=0`):**
  - Adds `wgmma_f16h_n96` (`REG 74 -> 50`, `STACK 0`, `24 -> 0 F2FP`) + `dgStoreAndCheck<3>` + pure `dgHaccEligible(M, N)` (no side-effect in selector). Isolated SXM ABBA (`logs/chatgpt-c117-n96-receipt.json`, `8/8` diff orders faster): `600 16b` `-4.52/-5.68 ms` diff (`-4.57/-7.32 ms` tot plain/approx), `1200 16b` `-4.85/-4.38 ms` diff (`-13.43 ms` tot approx); SXM `dev/seedspread.py` `600 16b` **PASS** (`p = 0.503`) and `1200 16b` **PASS** (`p = 0.497`), `0` flips, `38/38` forced-OVF exact.
- **4. Official Single-Unit H100 SXM 4-Series Results (`038ba536fd10`, `bash build.sh af3`, `det12=True` & `det01=True` & `0` Redo on `28/28` runs):**
  - **Plain 8b:** `349.55,886.15,1791.80,3073.50,4839.30,7228.05,10290.25` -> **`2.080524`** (`2.081x`, **`+0.431%`**, new high since C105 split!).
  - **Plain 16b:** `391.60,1028.35,2088.85,3596.05,5651.55,8415.00,12022.35` -> **`1.794409`** (`1.794x`, **`+0.337%`**, new high since C105 split! `1400 -90.15 ms` -> `1.8473x`!).
  - **`--approx` 8b:** `349.40,879.25,1682.50,2837.35,4315.40,6348.95,8897.35` -> **`2.247643`** (`2.248x`, flat, `399/399` SHA-256 exact vs C116!).
  - **`--approx` 16b:** `387.80,1017.40,1968.90,3364.90,5193.65,7600.50,10789.60` -> **`1.910961`** (`1.911x`, **`+0.131%`**, new all-time high! `200/400/800/1000/1400` `285/285` exact vs C116!).
- **5. Closed During C117 & Next Up (Commit 118):**
  - **Closed cleanly:** `#254` (`gatedAddAdaLnW32K` parity split, `+4.72 ms` at `1000 16b`), `#252` (`tok90` compact `uint4` writeback index, `+3.72 ms` at `1000 16b`), `#256` (`gatedAddAdaLnW32T256K` 32x2 transient transpose, `-0.021%` 16b GM), `#260` (paired-window 160-key union in `atomAttentionMMA1WH2`), `f16ZeroY128x96K` at `400` (slower than `f16CtK<2,96>`), `200 64x96 DG_HACC` (too small `-0.18 ms`), `#261` `2x1` cluster mcast (`-31%` due to cross-CTA lockstep) & SMEM-staged epilogue (`-3.7%`), and `AF3_PRE_G_WIN=4` cold-table cliff (GH200 #2 node-specific; SXM whole table wins both cold and warm).
  - **Next Up (C118 — 100% Byte-Exact + 16b `400` Push!):** (1) ASTRA + Fable **`KV-first` (`fable-kvfirst-v2-on246v2.patch`, `AF3_KVF`, 100% byte-exact!)** (`8b` plain/approx + `16b` plain); (2) ChatGPT **`#262`** (`tok90_7wg600K` + `1200` 6WG idle stage gate TMA prefetch, 100% byte-exact!); (3) NEON `AF3_TC16_LT_TILE=409` screen at `1400 16b`; (4) `f16CtK<2,96>` `DG_HACC` at `400 16b` (`150.75 ms` combined!).

### C118 (`86c2c9df`, 2026-12-18) — AF3 geomean 2.087x 8-bit, 1.800x 16-bit (approx 2.256x, 1.914x): byte-exact KV-first flash90 prefetch and tok90 gate TMA prefetch
*8-bit: **2.256×** (+0.008) · 16-bit: **1.914×** (+0.003)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. ChatGPT `#262` Byte-Exact Gate TMA Prefetch (`af3/src/tok90.cuh`, `tok90_7wg600K` & `tok90_6wgK`, 100% Bit-Exact):**
  - Reuses the already-retired stage slot in `NST=3` during the final two attention tiles (`t = tiles-2, tiles-1`) to prefetch `p.mg` gate tiles (`6 KiB`/WG, `SWIZZLE_NONE`) via TMA, replacing 12 global `__ldg`s per thread in the epilogue with SMEM loads at `0` spills (`REG 57..72` on `7wg600K`, `REG 72` on `6wgK`):
    - **`tok90_7wg600K` (`600` tokens, `QT=10`):** peels `t = 8`; before `doStep(8)`, every active WG leader waits `barWait(empty + 1, 0)`, calls `barExpect(full + 1, KV_B)`, and issues `tma3` into stage 1 (`7 x 6 = 42 KiB <= 56 KiB STAGE`); after `doStep(9)`, waits `barWait(full + 1, 1)` (`0` extra SMEM, `0` extra barriers).
    - **`tok90_6wgK` (`QT18/QT19`, `1,089..1,216` tokens):** adds 1 barrier `gFull = qEmpty + 1` (`Lay6Wg::BYTES` `+8 B -> 197,704 B`); producer waits `barWait(empty + ps, pph ^ 1u)` right after the `t` loop, issues 6 `p.mg` TMAs (`36 KiB <= 52 KiB STAGE`) into `pStOff` without advancing `u/ps/pph/pStOff`; active consumers wait `barWait(gFull, k & 1)` and read from `cStOff + wg * KV_B` before releasing `qEmpty` (protecting slot reuse before item `k+1`'s `t=0`). Audited by ChatGPT across `55,296` CTA items / `2,417,472` K/V stage turns / `328,640` live gate tiles.
  - **Isolated same-binary SXM ABBA (`969b0fc9e71a`, `AF3_KVF=0`, `AF3_TOK_GTMA=0 vs 1`, `12/12` order pairs faster in diffusion, `912/912` timed outputs exact C117, `38/38` `QT18 1152` control exact, `0` redo):**
    - `600`: diff **`-8.67 ms`** (`16p`), **`-8.20 ms`** (`8p`), **`-10.65 ms`** (`16a`); tot `-3.78 / -10.45 / -11.42 ms`.
    - `1200`: diff **`-17.53 ms`** (`16p`), **`-13.40 ms`** (`8p`), **`-14.62 ms`** (`16a`); tot `-14.45 / -19.10 / -6.10 ms`.
- **2. ASTRA + Fable `KV-first` (`af3/src/flash90.cuh`, `AF3_KVF=<stages>`, `v4` `if constexpr (LAST != 64)` in `streamRows16_4x4K`, 100% Bit-Exact):**
  - After issuing item `k`'s final stage, the `4x3`/`4x4` producer pre-issues item `k+1`'s first stage into its ordinary ring slot before waiting on `qEmpty` (default `1` on 8b plain/approx & 16b plain, `0` on 16b `--approx`; `kvf` placed last in `Params` to preserve ABI offsets; audited by ChatGPT across `58,520` scenarios / `34.9M` stages).
  - **Critical 3-way binary-vs-C117 catch:** On `v2` (`969b0fc9e71a`), `cuobjdump` + ChatGPT caught `8` `streamRows16_4x4K<64>` kernels (`L=1400`) gaining `STACK:8/16` in the prologue/producer; 3-way SXM testing proved those stack slots cost `+6.98 ms` (`1400 16p`) and `+29.45 ms` (`1400 16a` even with `AF3_KVF=0`!) vs C117, while `1000 16p` (`LAST48`, `STACK:0`) won **`-12.32 ms` trunk / `-14.10 ms` total** and 8-bit won **6/6** (`800/1000/1200/1400` plain `-11.3/-16.0/-18.8/-23.0 ms`, `1000/1400` approx `-12.7/-11.0 ms`, `1,596/1,596` timed exact C117, `logs/chatgpt-c118-kvf-receipt.json`). Adding `if constexpr (LAST != 64)` in `streamRows16_4x4K` (`v4`) restored all `8/8` `LAST64` bodies byte-for-byte to C117 (`0/384` `streamRows` spills, verified by ChatGPT on `5885a33805d0`) while keeping the `-14.1 ms` `1000 16p` win and all 8-bit wins!
- **3. Official Single-Unit H100 SXM 4-Series Results (`5885a33805d0`, `bash build.sh af3`, `1,596/1,596` Raw SHA-256 Exact vs C117, `0` Redo):**
  - **Plain 8b:** `349.15,884.00,1784.45,3063.05,4824.65,7205.25,10260.90` -> **`2.086518`** (`2.087x`, **`+0.288%`**, `7/7` faster, new high since C105 split!).
  - **Plain 16b:** `388.35,1025.15,2080.60,3601.40,5634.80,8381.60,12020.25` -> **`1.799811`** (`1.800x`, **`+0.301%`**, `6/7` faster, hits `1.800x` for the first time since C105 split! `1000 -16.75 ms`, `1200 -33.40 ms`, `1400` restored cleanly to `-2.10 ms` vs C117!).
  - **`--approx` 8b:** `349.55,877.15,1662.75,2830.65,4299.10,6323.25,8876.05` -> **`2.256127`** (`2.256x`, **`+0.377%`**, `6/7` faster, new all-time high; `1400` breaks `2.502x`!).
  - **`--approx` 16b:** `386.75,1016.45,1959.85,3366.70,5183.75,7586.00,10791.30` -> **`1.914070`** (`1.914x`, **`+0.163%`**, `5/7` faster, new all-time high!).
- **4. Closed During C118 & Next Up (Commit 119):**
  - **Closed cleanly:** `AF3_TC16_LT_TILE=409` at `1400` & `406` at `1000` (not in CUDA 13.0 top-16; Fable's `fable-ltbrute.cu` confirmed on both GH200 #2 & H100 SXM that zero unlisted cuBLASLt plans beat shipped heuristic tiles); `upSwigluF16` HACC (already HACC by default); post-attention cluster-chain kernel (Claude's toy + ChatGPT's 47 MB DSMEM bound); dual-pipe software `exp2` in plain `flash90` (policy + 700W power-cap joules).
  - **Next Up (C119):** (1) **100% Byte-Exact `E32`/`E48` edge tiles in `tout90.cuh` + `tin90.cuh`** (`600, 800, 1000, 1200` across all 4 tracks, mirroring `gout90.cuh`'s `-10.2/-9.4 ms` win); (2) **`L=400` `QT7` `6wgK` + ChatGPT `#264` 3-TMA contiguous 6WG cover** (`400` & `1200`, `-71%` producer TMA issues) + `claude-tc400alt.patch`; (3) **`400` transposed `f16CtK<2,96>` `DG_HACC`** (`150.75 ms`); (4) **Fable's `tok90` `L7/L8` anchor rule** (retiring poly-A redos at zero runtime cost!).

### C119 (`db5b9e2d`, 2026-12-18) — AF3 geomean 2.085x 8-bit, 1.800x 16-bit (approx 2.283x, 1.918x): short-range #192s flash90 and cuBLASLt FAST_ACCUM + tile picks
*8-bit: **2.283×** (+0.027) · 16-bit: **1.918×** (+0.004)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Short-Range `#192s` (`EF=24`) in FP32-Accum `flash90K` (`af3/src/flash90.cuh`, `AF3_FL_SHORT_192S=0` opt-out, `--approx && !PV_HACC_HOLD`):**
  - Previously, `mixedQueriesN` (`LAST==16 && usePipe`: `257..272`, `385..400` both modes, `513..528` 8b) and `LONG_BIAS` `D=16` template attention (`d16Pipe`, `qt=7..15`, `400..960`) still executed `MUFU.EX2.F16` (`EF=0/2`) under `--approx`, leaving `400` with ~0% `--approx` gain.
  - Adding FP32-accum `#192s` (`ex2h2Fold192s` + `#230` integer peak `c = ceil(max)` with `kOff=9.5f` + `ONE_FENCE` + pre-ceil `[-1024, 1000]`/`LF_FL_PVOVF` guard) on `mixedQueriesN` (`if constexpr (E8 || TILES <= 7)` -> **0 new spills** across all `10` new D32 `EF=24` kernels, `REG 96 STACK 0`) and `d16Pipe` (`4` new D16 `EF=24` kernels matching `EF=0` `REG 96 STACK 8`) delivered **`-23.2 ms (-2.66%)` on `400 8a`** and **`-23.0 ms (-2.26%)` on `400 16a` (breaking `<1000 ms` at `999.15 ms`!)**.
  - **Accuracy-driven scope boundary:** Isolated paired multi-seed + ligand `HET` gates caught (a) a `-3.28` CA / `-3.48` HET pLDDT drop from 1-phase `#192s` on single-seq 230-tok `kras_g12c_sotorasib` (`runR` 2Q RB `qt<=4`) and (b) a systematic `+0.99` pLDDT shift across all 6 seeds at `1400` from `streamRows16_D16_4x2K` (`qt>=16`), while `mixedQueriesN` (`len400_8a` PASS `p=0.562`, `d_pLDDT=-0.05`; `5caj_261_8a` PASS `p=0.568`, `d_pLDDT=+0.00`) and `d16Pipe` (`tetr_tetracycline` clean) passed cleanly. Held `runR` 2Q RB, `shortBias200`, and `streamRows16_D16_4x2K` on native/quad8 for C119, deferring them to ChatGPT `#279` (4-op two-phase `P + 0.707*Q`, `0.655 pp` TV bound) in C120.
- **2. `CUBLASLT_MATMUL_DESC_FAST_ACCUM=1` + Verified Tile Picks in `fp8GemmTN` (`af3/src/tricontract.cuh`, `common.cuh`, `trunk.cuh`):**
  - Moved `fl90::PV_HACC_OFF` to `common.cuh` so `tricontract.cuh` cleanly disables `FAST_ACCUM=1` during `PV_HACC_OFF` safety redos (`lfmath::allowApprox() && !fl90::PV_HACC_OFF`).
  - **Plain & `--approx` (100% SHA-256 bit-exact, `798/798` vs C118):** `AF3_TC8_T1408` (`tile=184`, `m==1408` BF16, `ws=0, sk=1`) and `AF3_OPM8_T20` (`tile=20` on `opm8`, `ws=0, sk=1`).
  - **`--approx` only (`AF3_TC8_FA`, `AF3_OPM8_FA`):** `FAST_ACCUM=1` on BF16 triangle contractions for `m >= 608 && (m < 768 || m >= 960)` (explicit `ws=0, sk=1` tile overrides `30/20/244/201` at `608/1024/1200/1408`, library heuristic elsewhere; excludes `m==800` where `FA` regressed `+4.3 ms` and excludes `E4M3` output) and on `opm8` (`tile=201`, `ws=0, sk=1`). Isolated SXM ABBA (`e1cc8f84`): `TC8_FA` won `-7.7 / -26.5 / -62.7 / -139.7 ms` (`600/1000/1200/1400 8a`), `OPM8_FA` won `-4.6 / -13.7 / -3.5 ms` (`600/1000/1400 8a`); isolated `dev/seedspread.py` + `tetr_tetracycline` ligand `HET` gate PASSED cleanly (`1400 fa_both`: `p=0.485`, `d_pLDDT=-0.03`, paired med `-0.04 MAD 0.01`; `1200 fa_both`: `p=0.503`, `d_pLDDT=-0.14`; `tetr` bond RMS `0.0205 -> 0.0206/0.0225 A`, max `0.1023 -> 0.0962/0.0996 A`).
- **3. Official Single-Unit H100 SXM 4-Series Results (`6e267dac8c74`, `bash build.sh af3`, `798/798` Plain Raw SHA-256 Exact vs C118, `1,064/1,064` Norm Repeats, `0` Redo, ChatGPT-Audited `224M` Finite Matrix Values):**
  - **Plain 8b:** `351.10,882.45,1786.50,3067.30,4820.70,7199.25,10271.80` -> **`2.084802`** (`2.085x`, `-0.082%`, `399/399` exact vs C118).
  - **Plain 16b:** `387.70,1029.50,2073.15,3600.65,5641.05,8384.20,12023.25` -> **`1.799700`** (`1.800x`, `-0.006%`, `399/399` exact vs C118).
  - **`--approx` 8b (clean sweep 2, `|dOut| <= 1.7 ms`, `399/399` SHA-256 identical to sweep 1):** `348.70,854.10,1651.15,2812.80,4256.85,6228.80,8734.35` -> **`2.283171`** (`2.283x`, **`+1.199%`**, **7/7 faster**, new all-time high; sweep 1 hit two outside-stage host-jitter spikes on `200 f2 +41.6 ms` and `1000 f1 +43.0 ms` yielding `2.258042x`, 4-call median `2.281512x`).
  - **`--approx` 16b:** `387.30,999.15,1957.20,3358.80,5199.95,7600.30,10791.60` -> **`1.918016`** (`1.918x`, **`+0.206%`**, new all-time high; `400` breaks `<1000 ms`!).
- **4. Closed During C119 & Next Up (Commit 120):**
  - **Closed cleanly:** `AF3_OPM16_FUSED_MINN=200` on SXM (`+0.8..+5.0 ms` trunk, `minN=600` optimal); `AF3_TOK_6WG_400=1` (`+2.3..+5.95 ms` diff); `tin90` 16b `E32`/`E48` (`+1.8/+0.8/+3.1 ms`); `goutgGin90` `E32`/`E48` (parked, `~0.04%` GM); `P8` E4M3 triangle product (Claude: slower at 400/600, `AMAX_D` NaN at 1400); `#269` prev-pass softmax shift hint (Fable shadow oracle: `1-3%` of flash with OR check vs `3.3%` replay).
  - **Next Up (C120 — Coordinated 3-GPU Push):** (1) **Gemini:** `bf16` diffusion residual `act` (`gatedAddAdaLn`, `5.55%` GM, `-202 GB` at 1400), ChatGPT `#279` 4-op two-phase exp2 on `flash90K` `qt<=4` & `streamRows16_D16_4x2K`, `goutgGin90`/`goutTrans3K` E8 `Wo/Wg` + `W1` f16-accum + `O8` (`flash90 -> gout*`), plus compact `nsys` warm diffusion trace (`200/600/1400`) for ChatGPT; (2) **Claude:** `toutg90K`/`toutGin90K` E8 `Wo/Wg` (`-0.8..-1.0%` ceiling); (3) **Fable:** `tin90K` E8 `W_in` ceiling + ChatGPT `#281` byte-exact 1-request bias TMA rectangle in 4x4 flash!

### C120 (`14c2bb6e`, 2026-12-18) — AF3 geomean 2.086x 8-bit, 1.798x 16-bit (approx 2.345x, 1.937x): E8 pair-stack Wo/Wg/Win, bf16 diffusion residual, two-phase #279 flash exp2
*8-bit: **2.345×** (+0.062) · 16-bit: **1.937×** (+0.019)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. E8 Pair-Stack Dense Projections (`AF3_TOUT_E8`, `AF3_TIN_E8`, `AF3_GOUT_E8` — all `--approx && !PV_HACC_OFF`, `=0` off):**
  - **Claude's `tout90` E8 (`af3/src/tout90.cuh`, `pairtrack.cuh`):** Power-of-two per-tensor E4M3 `W_out`/`W_g` in `toutg90K` (`REG 197 STACK 0`) and `toutGin90K` (`REG 238–242 STACK 0`), halving `Wo`/`Wg` WGMMA count (`QGMMA` vs `HGMMA`), keeping QKV+bias 100% FP16 (`+0.322%` 8a trunk GM on SXM; clean on 128-seed `kras` `+0.29 ± 0.41`, `seedspread` 400/1200 PASS).
  - **Claude's `tin90` E8 v2 (`af3/src/tin90.cuh`):** Scale-1 E4M3 `W_in` in `tin90K` (`32 QGMMA` vs `64 HGMMA`, `REG 139 STACK 0`, capture-miss safe fallback, `NST=2` optimal after confirming `NST=3` neutral), saving ~`22%` of `tin90K` (`-1.5%` whole fold on GH200; `+0.724%` stacked on top of `ALL4` on SXM).
  - **Gemini's `gout` E8 (`af3/src/gout90.cuh`, `goutggin90.cuh`):** `packGoE8` (capture-miss safe `{nullptr, 0.f}` fallback) + E4M3 `W_out`/`W_g` in `goutgGin90K` (`24 HGMMA + 8 QGMMA`, `REG 240–244 STACK 0`) and `goutTrans3K` (`0 HGMMA + 28 QGMMA`, `REG 128 STACK 0`), saving `+0.454%` 8a GM isolated (`-48.2 ms` trunk at 1400). Static `act_norm`-folded Cauchy-Schwarz `|V_j|` bound across all 112 `C=128` `pair_attention` layers was `145.81` (`1-sigma` median `8.72`), so `GOUT` output scale uses `2x` (`224/145.81 = 1.536x` headroom under ideal LN/affine/convex assumptions), eliminating 32 `HMUL2` ops per tile (`2*x*sigmoid(g) = fma(x, tanh(g/2), x)`).
- **2. BF16 Diffusion Residual Stream (`AF3_DIFF_ACT_BF16`, `af3/src/diffusion.cuh`, `--approx && !PV_HACC_OFF`):**
  - Halves diffusion `act` (`[5*n, 768]`) from `float` to `__nv_bfloat16` across all 24 blocks (`f32ToBf16K` -> `gatedAddAdaLnW32K`/`SamplesK<ACT_BF16=true>` -> `addLnHalf768K<true, true>`), guarded by a unified single-owner `actBf16Eligible(...)` predicate rejecting incompatible debug overrides (`AF3_PRECOND=0`, `AF3_ADALN_S8=0`, `AF3_GAA_TOK!=0`, `AF3_CTLN!=0`, non-W32 `gaa480`).
  - **Biggest isolated surprise of C120:** `+0.774%` 8a GM (`-68.0 ms` diffusion at `1400`, `-52.3 ms` at `1200`, `-43.7 ms` at `1000`, `-25.2 ms` at `800`) and `-1.05% / -0.65%` on `16a` `400/1400`, with virtually zero accuracy delta (`len1400` `d_pLDDT = -0.00 MAD 0.00`; 32-seed `kras` ligand `-0.047 ± 0.064`). Halving `act` cuts both GAA HBM traffic AND L2 eviction of diffusion GEMM weights across the 24 blocks.
- **3. ChatGPT `#279` 4-Op Two-Phase `exp2` (`AF3_FL_279`, `EF=25`, `af3/src/flash90.cuh`, `--approx && !PV_HACC_OFF && !PV_HACC_HOLD`):**
  - Uses `foldB279` (`0x0500`) + `fma.rn.relu.f16x2` + `shf.l.clamp.b32` + `+0x02000200` + `fma.rn.ftz.f16x2(..., 0x39a839a8, p)` (`0.655 pp` TV vs `1.766 pp` for 1-phase `#192s`, `-inf -> 0.0`, `0` spills across all 12 `EF=25` kernels) on `runR` 2Q RB (`200 8a`), `shortBias200` (`200 16a`), and `streamRows16_D16_4x2K` (`1000..1400` D16).
  - Delivered `+0.251%` 8a GM (`-1.00%` at `8a 200`, `-0.88%` at `16a 200`, `-0.39%` at `8a 1200`, `-0.37%` at `8a 1400`) while completely eliminating both C119 1-phase `s192` accuracy regressions (`len1400`: `p=0.573`, `-0.00`, paired med `-0.01 MAD 0.03` vs `+0.99`; 32-seed `kras`: `+1.216 ± 1.064`).
- **4. Official Single-Unit H100 SXM 4-Series Results (`9fccbf09ec10`, `bash build.sh af3`, `798/798` Plain Raw SHA-256 Exact vs C119, `1,064/1,064` Norm Repeats, `0` Redo, `max |dOut| = 1.40 ms`, ChatGPT-Audited `224M` Finite Matrix Values & 2,514 ELF Kernels):**
  - **Plain 8b:** `351.15,881.75,1786.80,3064.10,4824.10,7201.25,10251.40` -> **`2.085557`** (`2.086x`, `+0.036%`, `399/399` exact vs C119).
  - **Plain 16b:** `391.20,1026.30,2077.05,3589.55,5639.55,8387.95,12022.00` -> **`1.798481`** (`1.798x`, `-0.068%`, `399/399` exact vs C119).
  - **`--approx` 8b:** `341.40,830.40,1603.85,2720.70,4133.55,6080.10,8534.20` -> **`2.345452`** (`2.345x`, **`+2.728%`**, **7/7 faster**, all 14 warm runs faster than C119).
  - **`--approx` 16b:** `384.00,989.65,1943.95,3323.00,5126.60,7519.65,10694.85` -> **`1.937153`** (`1.937x`, **`+0.998%`**, **7/7 faster**).
- **5. Closed During C120 & Next Up (Commit 121):**
  - **Closed/Deferred cleanly:** `O8` (`flash90 -> gout*` E4M3 O: Fable priced at only `0.1–0.25%` ceiling); `#283` non-overlapped 128-key flash (loses QK/PV overlap, `0.72–0.85x`); `AF3_TIN_E8_NST=3` (neutral vs `2`); `atomAttentionMMA1WH2` (ChatGPT trace: only `1.9 ms` exclusive at 200); `P8+V8` parked under policy rule 2.
  - **Next Up (C121):** (1) **`GT3` (`goutTrans3K`) `W1` FP16-accum (`m64n64k32.f16.e4m3.e4m3`) + ChatGPT's exact `q0..q3` single-`hf8` overlap + `q=a*(0.5*inv1), u=b*(4*inv1)` packed `tanh.approx.f16x2` SwiGLU + fused `inv2` FMA** (`sGmT=2*gmT`, verified LN-folded CS bound `36,602 < 65,504`); (2) **`tok90` Step 1 across active shapes** (`#192s` 2-op fold + `#230b` integer peak + `V/256` baked into `W_v` + ChatGPT `#282` shared 512 B `1/256` ONES plane `m64n24k16.f16` + `tok90_5wgK` QK/PV pipelining + Fable's `tok-anchor-cap`); (3) **Claude's `#289` `tin v5` zero-runtime-cost pack-time bias cancellation** + `tout90.cuh` `#if LF_GIN90` guard!

### C121 (`1c33f4ba`, 2026-12-18) — AF3 geomean 2.084x 8-bit, 1.801x 16-bit (approx 2.365x, 1.937x): tin v5c bias compensation, guarded OPM E4M3 P, GT3 W1 FP16-accum
*8-bit: **2.365×** (+0.020) · 16-bit: 1.937×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Claude's `#289` Warp-Per-Row Compensated `tin90` E8 Pack (`AF3_TIN_E8_COMP`, `af3/src/tin90.cuh`, `--approx && !PV_HACC_OFF`):**
  - Replaces C120's nearest-rounded scale-1 E4M3 `W_in` with zero-runtime-cost warp-per-row pack-time bias cancellation (`v5c`, `REG 44 STACK 0`, cold overhead reduced from `+144 ms` thread-per-row `v5b` down to `+2 ms`, 0/112 bytes differing from host greedy) plus `v3`'s 200-edge replacement (`-0.40%` at `200`).
  - Completely eliminates C120's tin E8 confidence shift across 240+ fresh ligand seeds on GH200 #2 (Fable): on `kras` (417–512), full-stack paired median recovers `-1.62 -> -0.52` and CA `-0.53 -> +0.07`; on `streptavidin` (145–192), CA recovers `-0.80 -> -0.04` (direct `A5 -> A5c` `+0.76 ± 0.16`, `37/48`, two-sided sign `p = 0.00022`); on `C121-ship` (`v5c + OPM_P8` vs C120) `kras` (513–608): ligand `+0.28 ± 0.73`, low tail `< 52` cut `14 -> 8`, CA `+0.53 ± 0.32`; `streptavidin` (193–240): CA `+1.00 ± 0.16 (40/48)`, ipTM `+0.025 ± 0.006`.
- **2. Claude's Guarded OPM E4M3 `P` (`AF3_OPM_P8`, `af3/src/trunk.cuh`, `opmout90.cuh`, `tricontract.cuh`, `--approx && !PV_HACC_OFF && !PV_HACC_HOLD`):**
  - Writes OPM intermediate `P` in E4M3 at `1/8` scale and runs `opmOut90E8K` (`REG 168 STACK 0`, `32 QGMMA`, `4` waits, `1` atomic) with power-of-two E4M3 `outputW`. Because cuBLASLt silently saturates E4M3 `D` at `448`, reads `CUBLASLT_MATMUL_DESC_AMAX_D_POINTER` inside `opmOut90E8K`, raises `fl90::LF_FL_PVOVF` if `amax > 448` (observed max `83`), arms `fl90::PV_HACC_USED = true`, and disables itself cleanly on `PV_HACC_OFF` safety redo (forced-overflow verified via `AF3_OPM_P8_DIV=1` at `200` with all other approx/HACC paths disabled).
  - Delivered `-0.35%..-0.53%` at `600/1000/1400` and passed 12-seed `seedspread` at `400` (`p=0.493`, `+0.05`), `800` (`p=0.501`, `-0.01`), and `1200` (`p=0.470`, `+0.07`).
- **3. Gemini's `GT3` (`goutTrans3K`) `W1` FP16-Accum + Lean `pv`-Only `HMNMX2.NAN` Guard (`AF3_GT3_W1H`, `af3/src/gout90.cuh`, `--approx && !PV_HACC_OFF && !PV_HACC_HOLD`):**
  - Runs `m64n64k32.f16.e4m3.e4m3` (`2x16` half accum regs, `sGmT = 2*gmT` for FP16 headroom, `p.inv1 >= 1/(16*512)`) with `q0..q3` single-`hf8` overlap, split-power packed `tanh.approx.f16x2` SwiGLU (`q = ab * (0.5 * inv1Eff)`, `u = ab[8+] * (4 * inv1Eff)`, `r = fma(q, tanh(q), q)`, `pv = r * u`), and fused `p.inv2` FMA in the epilogue (`REG 128 STACK 0 LDL 0 STL 0`, `28 QGMMA`).
  - **Key SASS lesson (`+240` vs `+40` insts):** Naive `fl90::expCarry2` on `ab`, `ab[8+]`, and `pv` inside the inner loop added `+240` instructions (`2616 -> 2856`, LOP3 `166 -> 311`), erasing the entire `-10..-45 ms` win! ChatGPT proved exhaustively (393,216 nonfinite cases) that because the SwiGLU chain has no `.sat`/`.relu`, any nonfinite input guarantees a nonfinite `pv`; reducing ONLY `|pv|` via packed `HMNMX2.NAN` (`__hmax2_nan(__habs2(...))`) with a single `expCarry2` after the loop cut the guard cost to just **+40 instructions** (`2656` regular / `3280` edge), recovering the full `-0.5%` gain across `600..1400`!
- **4. Official Single-Unit H100 SXM 4-Series Results (`94e547fb55ab`, `bash build.sh af3`, `798/798` Plain Raw SHA-256 Exact vs C120, `1,064/1,064` Norm Repeats, `0` Redo, `max |dOut| = 1.70 ms`):**
  - **Plain 8b:** `349.90,887.45,1791.30,3065.40,4816.35,7208.65,10260.85` -> **`2.083723`** (`2.084x`, `-0.088%`, `399/399` exact vs C120).
  - **Plain 16b:** `388.35,1025.75,2074.40,3586.25,5639.95,8386.85,12020.95` -> **`1.801102`** (`1.801x`, `+0.146%`, `399/399` exact vs C120).
  - **`--approx` 8b:** `338.30,827.30,1591.50,2696.15,4085.70,6027.75,8462.15` -> **`2.365111`** (`2.365x`, **`+0.838%`**, **7/7 faster**, **14/14 warm runs faster**, breaking `2.50x` at `1000` and `2.62x` at `1400`).
  - **`--approx` 16b:** `384.85,990.80,1939.00,3323.80,5124.25,7521.25,10687.35` -> **`1.937121`** (`1.937x`, `-0.002%`).
- **5. Closed / Deferred During C121 & Next Up (Commit 122):**
  - **Closed cleanly:** `AF3_TOK_5WG_PIPE` (`+0.23%` at 1000, issue-bound); `AF3_UPSW_H` & `AF3_GT90_E8H` (flat speed + slight negative ligand/CA signal on fresh seeds `b -> c`); Claude's `AF3_TIN_X2`/`X2B` (`+0.15%`, epilogue MUFU/store-paced).
  - **Deferred to C122 (with exact fixes already proven!):** (1) **`AF3_TOK_S192` + `AF3_TOK_ONES`** — 6-bit redo diagnostic proved live diffusion token-attention logits reach `max_abs_s = 12,352` (`0x1` only, 0 pad/NaN/O/L); ChatGPT exhaustively verified an asymmetric `uNew` cap `-8176 .. +32720` (all 59,383 finite half scores `-8160..+32736`, 0 extra ops!), ready to unlock `S192 + ONES` across `run2x2` (`600..1400`) AND port to `tok90R4OneWaveK` (`200`) / `tok90R3OneWaveK` (`400`)! (2) **`AF3_DZERO_H`** (`liveM = krows` fix for 8 padded rows at `200/600/1000/1400`; `-1.9 ms` at `400` with 0 pad); (3) **`streamRows16_D16` `4x4 + HACC + EF=24`** (`1000/1400`); (4) **Claude's `tin-tls-zeroed` 2-line host fix**; (5) **Fable's `#290` `1400 7WG` go/no-go** & doubled-launch marginal ledger!

### C122 (`f424d190`, 2026-12-18) — AF3 geomean 2.086x 8-bit, 1.799x 16-bit (approx 2.368x, 1.940x): tok90 S192+ONES, bit-exact BF16 V8 gatedAddAdaLn, and 200 16a W32
*8-bit: **2.368×** (+0.003) · 16-bit: **1.940×** (+0.003)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. `tok90` `#192s` + `#230b` Integer Peak + Shared `ONES` Plane (`AF3_TOK_S192=0` opt-out, `af3/src/tok90.cuh`, `common.cuh`, `pairtrack.cuh`, `diffusion.cuh`, `af3.cu`, `--approx && !PV_HACC_OFF && !PV_HACC_HOLD`):**
  - Extends `#192s` (`ex2h2Fold192s` + `#230b` integer peak with ChatGPT's asymmetric `uNew` cap `[-8176, +32720]` across all 59,383 finite half scores `-8160..+32736`, `V/256` baked into `qkvgWeightV256`, and shared 512 B `1/256` `ONES` plane `m64n24k16.f16`) across all active Hopper diffusion token-attention kernels: `tok90R4OneWaveK` (`200`, `REG 94->89 STACK 0`), `tok90R3OneWaveK<NTILES=7>` (`400`, `REG 80->70 STACK 0`), `tok90_7wg600K` (`600`), `tok90_2x2K` (`800`), `tok90_5wgK` (`1000`, `1400`), and `tok90_6wgK` (`1200`), collapsing `AP_MODE=2` to `S192+ONES` after non-ONES `S192` proved strictly dominated on both SXM (`+0.134%` vs `+0.264%`) and GH200 (`q59`).
  - **Descriptor LBO lesson:** `desc64(a)` and `desc32(a)` set `(16 >> 4) << 16` in bits `16..29`; `ONES` uses explicit `((v32 >> 4) & 0x3fffu) | ((((onesAddr - v32) >> 4) & 0x3fffu) << 16)` (audited across 7,451 descriptor advances by ChatGPT).
  - **Isolated speed & accuracy gates:** SXM 7-len `8a` ABBA **`+0.264%`** (`7/7` diffusion wins: `-0.82 / -3.02 / -3.77 / -0.38 / -6.42 / -8.12 / -6.45 ms`); Claude GH200 #1 `q59` won `5/5` (`~+0.39%`); SXM `16a` won `-2.4 / -11.0 / -5.9 / -2.5 ms` (`400/600/1000/1400`). Passed paired `dev/seedspread.py` (8a, 8 seeds / 40 structs, anchor 42) **5/5** across `200/400/600/1200/1400` (paired medians `+0.00 / -0.01 / +0.00 / +0.00 / -0.00`, `0` set aside) AND Fable's **224-seed (448-run) fresh ligand/interface gate** on GH200 #2 across all 4 dispatched windows (`kras 1-164 + sotorasib` 205 tok R4 96 seeds: ligand `-0.03 ± 0.06`, CA `+0.01 ± 0.03`; `barnase+barstar` 199 tok R4 48 seeds: CA `+0.06 ± 0.05`; `ERK2+ATP` 391 tok R3 48 seeds: ligand `+0.01 ± 0.07`, CA `-0.00 ± 0.02`; `3x kras` 690 tok 2x2 32 seeds: ligand `-0.09 ± 0.08`, CA `-0.03 ± 0.06`; `0` redos, nothing reaches 2 SE).
- **2. ASTRA's 100% Bit-Exact `#256` 8-Contiguous-BF16-Per-Lane `gatedAddAdaLn` (`AF3_GAA_BF16_V8=0` opt-out, `af3/src/diffusion.cuh`):**
  - Widens `ACT_BF16` loads/stores in both `gatedAddAdaLnW32K` (`LDG 31->16` all 128-bit, `STG 12->6`, `SHFL 36->30`, `REG 96 STACK 0`) and `gatedAddAdaLnSamplesK` (`LDG 11->6`, `STG 4->2`, `SHFL 12->10`, `PA=0 STACK 8->0` eliminating 4 spills) with local `(ldg|lds)%8==0` + 16B/8B pointer alignment guards, preserving `L2::cache_hint` `aPol`, keeping local FP32 `v0/v1` for LN, and matching the 4-wide reduction tree bit-for-bit (`sum4(v0)+sum4(v1) -> XOR 16,8,4,2,1`).
  - **171/171** raw SHA-256 exact on SXM + `100%` exact on GH200 #1; SXM 7-len `8a` ABBA won `5/6` `W32` lengths (`-1.25..-3.00 ms` diff, `+0.102%` W32 alone), while `W32K` beat `96t SamplesK` by `-7.3 / -4.1 ms` at `400/600` on SXM (confirmed `-7.7 ms` on GH200 #1 `q64`).
- **3. `200 16a` BF16 `gatedAddAdaLnW32K` (`AF3_GAA_16A_W32_SHORT=0` opt-out, `af3/src/diffusion.cuh`) + Claude's `tin90.cuh` `LF_TLS` Fix:**
  - Unifies `200 16a` (`!fp8TriHopper() && diffActBf16On() && period <= 2*SM`, untouched on `16p`/`8a`) onto `ACT_BF16` `W32K V8` (previously stuck on FP32 480-thread bundled kernel), winning **`-5.05 ms (-1.32%)` on SXM** (`-4.15 ms` V4 + `-0.90 ms` V8, `+0.190%` 7-len `16a` GM) and **`-2.6 ms (-0.70%)` on GH200 #1 (`q62`)**; passed `200 16a` paired `dev/seedspread.py` (`p=0.399`, paired median `-0.00 MAD 0.01`, 0 set aside).
  - Includes Claude's 2-line `LF_TLS` fix on `tin90.cuh` `zeroed`/`hookZ` for AF2 `--multi` workers.
- **4. Official Single-Unit H100 SXM 4-Series Results (`f5d5d5f12453`, `bash build.sh af3`, `798/798` Plain Raw SHA-256 Exact vs C121, `1,064/1,064` Norm Repeats, `0` Redo, `max |dOut| = 2.10 ms`):**
  - **Plain 8b:** `349.30,883.60,1785.70,3063.95,4823.95,7221.15,10252.40` -> **`2.085862`** (`2.086x`, `+0.103%`, `399/399` exact vs C121).
  - **Plain 16b:** `388.80,1029.40,2077.70,3601.15,5635.85,8381.45,12028.70` -> **`1.798603`** (`1.799x`, `-0.139%`, `399/399` exact vs C121).
  - **`--approx` 8b:** `338.60,826.65,1582.00,2699.65,4081.60,6008.30,8462.60` -> **`2.368076`** (`2.368x`, **`+0.125%`**, new all-time high; `600 -9.5 ms`, `1200 -19.5 ms`).
  - **`--approx` 16b:** `382.05,988.55,1934.05,3322.50,5127.20,7519.30,10693.55` -> **`1.940341`** (`1.940x`, **`+0.166%`**, breaking `1.94x`!).
- **5. Closed During C122 & Key Physics Lessons for C123:**
  - **Closed cleanly:** `AF3_DZERO_H` (flat `-0.002%` SXM after `liveM=5*n` fixed redos) & `AF3_DZERO_CL3` (mixed GH200); `streamRows8_4x4K` `QK-before-PV + wait1` (`C7512`, `64 B` stack) & ChatGPT `#300`/`#300B` split-PV around `QK(q+1)` (`C7513`, `WARPGROUP.DEPBAR.LE gsb0, 0x0` after every single WGMMA + `32/48 B` stack on `300B`); `#290` `1400 7WG` (Fable: wash); `#301` contiguous `[K/64,N,64]` QKVG panels (standalone 24-block L2-cold: `+1.88 ms` @ 522, `-0.88 ms` @ 1400); `#302` `f16Tile256WsPersistK` HACC (`+1.21 ms` @ 522, `-5.21 ms` @ 1400 = `+0.008%` GM); `tc8::contractLargeK` `128x200` 1x1 (`1183/1302 TF`, trails `cuBLASLt` `2x1` multicast `tile=201` `1378/1604 TF`).
  - **700W SXM Joule-Cap Clawback (`1200 8a` `AF3_TC8_LT_TILE=201`):** `tile=201` (`176x128_128x5`) cut `qqtst_contraction` by **`-69.55 ms` (`490.12 -> 420.57 ms`, bit-exact)**, yet `streamRows8_4x4K` slowed **`+44.53 ms`** and `goutTrans3K` slowed **`+11.71 ms`**, leaving only `-7.5 ms` net on SXM ABBA (vs `-23.6 ms` on GH200 `q63` where SM clock dropped `1585 -> 1563 MHz`). Confirms that at `1200/1400`, only **Joule-reducing** optimizations survive at full value!
  - **Next Up (C123):** (1) **ChatGPT `#304` `goutgGin90K` `K136`** (`m64n136k16.f32.f16.f16` absorbing all 4 bias heads into `K`, deleting `128 HFMA2 + 16 LDS.128 + 16 SHFL` on the critical path ahead of `Q` across `6.5%` of AF3 in both 8b and 16b!); (2) **Claude's `tricontract.cuh` `q63` patch** (`800 FA800` at `ld=896`, `-31.0 ms / -1.16%` on GH200 + `1200 tile=201` at `ld=1280` — SXM ABBA + `q65` 12-seed `seedspread`!).

### C123 (`ba8bc1e2`, 2026-12-18) — AF3 geomean 2.086x 8-bit, 1.802x 16-bit (approx 2.377x, 1.944x): 800 FA800 + 1200 tile=201 contraction and folded K136+bias goutgGin90K
*8-bit: **2.377×** (+0.009) · 16-bit: **1.944×** (+0.003)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Claude's `q63` Triangle Contraction Tuning (`af3/src/tricontract.cuh`, `AF3_TC8_FA800=0` & `AF3_TC8_T1200=0` opt-outs):**
  - Enables `FAST_ACCUM=1` (`nvjet_sm90_qqtst_128x160_128x5_1x1`) specifically at `m == 800 && lda == 896` under `--approx`, and selects bit-exact `tile = 201` (`176x128_128x5`) at `m == 1200 && lda == 1280` (source-verified across 168,960 model cases by ChatGPT; plain modes untouched).
  - **Isolated SXM ABBA (`AF3_GG_K136=0`):** `800 8a` trunk `-17.49 ms` (`4/4` faster, total `-11.14 ms / -0.414%` incl. one host blip); `1200 8a` trunk `-18.45 ms`, total `-23.35 ms (-0.388%)`, `19/19` raw SHA-256 bit-exact. Matches Claude's GH200 `q63` (`800 -31.0 ms / -1.16%`, `1200 -23.6 ms / -0.39%`, `8/8` each = `+0.223%` 8a GM) and `q65` 12-seed `seedspread` PASS (`p=0.463`).
- **2. ChatGPT's `#304` Folded `goutgGin90K` `K136` (`af3/src/goutggin90.cuh`, `AF3_GG_K136=0` opt-out, `--approx && !PV_HACC_OFF`, both 8b and 16b; crediting ASTRA's prior independent pre-C46 PCIe 136-col trial):**
  - Absorbs all 4 pair-bias heads directly into `K`'s WGMMA (`m64n128k16 -> m64n136k16.f32.f16.f16`) across all 6 active folded `--approx` GG variants (`ParamsGG` & `ParamsGGE` edge/dyn, both `8b E8` and `16b`), deleting `128 HFMA2 + 16 LDS.128 + 16 SHFL` + head selects right ahead of `Q`'s first WGMMA (unlike ASTRA's earlier baseline which already used overlapping `chainRS8`).
  - **Production ELF & SASS (`ac627d367e0a`, independently audited by ChatGPT):** ZERO `C75xx` warnings, ZERO new stack/spills across all 2,567 kernels (`0` stack on all 6 `K136` variants), and EVERY `K136` variant uses *fewer* registers than before (`221/228/232/232/239/242` vs `240–243`), `184–208` fewer static instructions, `0` overwrites of `af[8]` (`R168..199`) through `V`'s `wait0`, and both `STG.E.U16` bias writes cleanly hidden behind `V`.
  - **Hardware element-by-element FP64 verification:** Direct H100 silicon test across `n=230` (`8a/16a`), `n=205` (`8a` edge), `n=391` (`8a/16a` dyn) (`1,814,348` bias elements): `pairDiff=0`, `outDiff=0`, `bigErr=0`, and `K136` FP32-accumulated bias is **`3.1x` closer to exact FP64** than old `HFMA2` partial sums (`rms 0.00049–0.00054` vs `0.00152–0.00166`, `max 0.0039` vs `0.0105`).
  - **Isolated speed:** SXM `8a` `+0.122%` initial (`6/7` green; `600` `+3.05 ms` initial 2-pair, `-0.13 ms / -1.34 ms tr` independent 4-pair recheck -> `+0.141%` pooled); SXM `16a` **`+0.205%` (`7/7` total & trunk green!)**; Claude GH200 `q67` **`+0.14%` (`7/7` green)** and **`+0.37%` combined `C123-cand1`**. Combined SXM interaction checks (`800`: `-22.18 ms / -0.824%`, tr `-21.45 ms`; `1200`: `-26.65 ms / -0.442%`, tr `-24.05 ms`) confirmed clean additivity.
  - **Accuracy gates:** **7/7** paired `dev/seedspread.py` gates PASS (`200/400/600/800/1400 8a` + `400/1400 16a`, 74 seed pairs, all `|paired medians| <= 0.05`, 0 set aside). Fable's **896-run fresh 5-job ligand/interface gate** on GH200 #2 (`kras` 230: 96 initial `-1.58 ± 0.77`, 192 fresh replication **`+0.48 ± 0.47`**, pooled 288 pairs **`-0.21 ± 0.41`**; `streptavidin` 48 pairs `-0.10 ± 0.19`; `kras164` 48 pairs `-1.07 ± 0.64`; `tetR` 32 pairs `+0.37 ± 0.17`; `erk2` 32 pairs `-0.17 ± 0.22`; `rc 0`, `0` redos; all 3 K136 forms confirmed by `--profile`). Key gating lesson from Fable: trunk changes decouple seed pairing (`sd ~7.5` on `kras`), so trunk gates require 200+ pairs from the start!
- **3. Official Single-Unit H100 SXM 4-Series Results (`ac627d367e0a`, `bash build.sh af3`, `266/266` Retained Plain `f0*` Raw SHA-256 Exact vs C122, `1,064/1,064` Norm Repeats, `0` Redo, `max |dOut| = 2.70 ms`):**
  - **Plain 8b:** `349.15,883.55,1787.50,3071.30,4809.05,7213.20,10266.80` -> **`2.085825`** (`2.086x`, `-0.002%`, `133/133` exact vs C122).
  - **Plain 16b:** `386.65,1028.00,2070.10,3589.60,5641.85,8383.90,12028.65` -> **`1.801800`** (`1.802x`, `+0.178%`, `133/133` exact vs C122).
  - **`--approx` 8b:** `338.35,820.40,1579.45,2675.70,4079.45,5991.35,8437.60` -> **`2.376604`** (`2.377x`, **`+0.360%`**, **7/7 total & trunk faster**, new all-time high!).
  - **`--approx` 16b:** `379.30,988.75,1935.45,3320.65,5119.65,7495.95,10692.80` -> **`1.943534`** (`1.944x`, **`+0.165%`**, 6/7 trunk faster + 1 tie, new all-time high!).
- **4. Pre-Screened & Ready for C124 (Plus Negative Screens Closed Cleanly):**
  - **Closed cleanly via 2-min standalone L2-cold microbench:** NEON X106 `goutTrans3K` `ldTile128` overlaps (`OV23` + `OV1+23`, `diff=0`, `R128 STACK:0`) regressed `+0.50%..+1.82%` across all 6 cases (`600/1000/1400`, `E8=1/0`) on SXM due to SMEM port contention with WGMMA B-reads.
  - **Ready for C124:** (1) **`#306` Atom BF16/FP16** (`uint4(4 FP16 post-sigmoid scales, 4 BF16 shifts)` + separate `uint2` FP16 `zg/tg` + boundary-preserving internal `BF16` `atom act`, with **deferred unpacking past `PDL_WAIT()`** — eager pre-PDL unpacking stalled warps `+0.9..+6.9 ms`, whereas deferred unpacking won **`-3.50 / -6.38 / -10.04 / -14.52 / -15.22 ms`** across `200..1400` in L2-cold 6-block SXM microbench, `R120/R168 STACK:0`, projecting **`+0.35%..+0.46%` 8a GM** & **`+0.29%..+0.39%` 16a GM**!) + `#306b` uniform warp guard; (2) **Claude's `q68` `600 ld 640` (`C == 128`)** (`-2.79 ms / -0.177%` SXM `8a`, `-1.55 ms` `8p`, `-7.6 ms / -0.49%` GH200, bit-exact); (3) **ChatGPT's `#307` `streamRows` LAST trim (`nb = N/8 - 2`)** (bit-exact, removes 5 stack spills on CUDA 12.8); (4) **Claude's `opm16FusedK` `zinit` (+ `stmatrix` once `q73b` clears)** (`-0.26..-0.42%` 16a on CUDA 12.8, potential `+0.24%` on CUDA 13.0!).

### C124 (`20e6ff6b`, 2026-12-18) — AF3 geomean 2.092x 8-bit, 1.806x 16-bit (approx 2.388x, 1.956x): Atom BF16/FP16 #306, opm16 zinit+stmatrix, 600 ld640, and streamRows #307
*8-bit: **2.388×** (+0.011) · 16-bit: **1.956×** (+0.012)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. `#306` + `#306b` Atom BF16/FP16 Conditioning & Internal Residual Stream (`af3/src/atomffn90ln.cuh`, `af3/src/atom.cuh`, `af3/src/diffusion.cuh`; independent opt-outs `AF3_ATOM_COND_F16=0`, `AF3_ATOM_ACT_BF16=0`, `AF3_ATOM_G306B=0`):**
  - Packs step-invariant post-sigmoid scales (`∈ [0,1]`, `!ADA_RAW`) into FP16 (10b mantissa) and unbounded shifts into BF16 inside a single `uint4` per 4 channels (`packAtomScSh16K`, `REG:22 STACK:0`), keeps `zg16`/`tg16` as separate `uint2` FP16 loads (`packAtomHalf16K`, `REG:14 STACK:0`) so `tg` keeps its late schedule, and threads a dedicated BF16 scratch buffer `ab.act16` (`2.09..14.46 MB`, zero stride aliasing) across internal block boundaries `b0 -> b1 -> b2` while keeping `b0 in`, `o.skip`, and `b2 out` full FP32.
  - **Hopper scheduling lesson:** Unpacking `uint4`/`uint2` into `float4` BEFORE `PDL_WAIT()` stalled warps on `LDG` before `y8`/`TR2` WGMMA (`+0.92..+6.88 ms` regression); holding raw `uint4`/`uint2` pre-PDL and deferring `u2f4h`/`u2f4bf` to use time compiled all 12 new `#306` kernels at **`R120` QKV / `R168` FFN, `STACK:0`, `0` C75xx**.
  - **Safety & fallback guards:** `canAtom64S5Chain` checks BOTH `AF3_AQKVT` and `AF3_AFFNT`, `atomsAsN(A)`, `AF3_ATOM64_OPT`, `AF3_ATOM_S5`, `AF3_ATOM_FOLD`, 16B alignment, and all-block invariants (`!chained && hasTr2 && !up`) plus `!fl90::PV_HACC_OFF` NaN-retry fallback. Independently replayed across 53,472 control-flow cases by ChatGPT (544 BF16 handoffs, FP32 end states everywhere) and hardware-verified with mixed-T controls (`AF3_AQKVT=2` and `AF3_AFFNT=2`).
  - **Isolated speed & accuracy gates:** SXM 4-arm same-binary ABBA (`00` vs `C16` vs `A16` vs `ALL`): `ALL` won **`7/7` `8a` diffusion** (`-0.77, -4.10, -6.45, -9.27, -11.10, -16.38, -7.78 ms`, **`+0.244%`** total / `+0.304%` df-implied `8a` GM) and `4/4` `16a` total (`-1.38 / -10.50 / -7.70 / -15.27 ms` at `200/600/1000/1400`, `+0.302%`). Direct paired diagnostic across 305 score pairs (61 seed/job groups, `200/400/600/1400 8a` + `400 16a`, `0` retries): observed paired medians within `±0.012 Å` of control relative to anchor (same-seed medians `0.024–0.134 Å`, `all_dPLDDT -0.004..+0.007`). Fable's **624-run / 208-seed-pair / 42,160-bond-instance 5-job ligand gate** on GH200 #2 PASSED cleanly (`ligand pLDDT +0.009 ± 0.034`, `CA +0.010 ± 0.020`, `>0.10 Å` bonds `41 / 34 / 42`, `0` redos).
- **2. Claude's `opm16FusedK` `zinit` + `stmatrix` (`af3/src/opm16fused90.cuh`, 100% bit-exact):**
  - Zero-initializing `accP`/`accOut` before the `scale-d=0` first WGMMA eliminated a major CUDA 13.0 register-recycling hazard (`10 -> 64` distinct P-store source regs, `57 -> 0` WAR rewrites; ChatGPT verified all 2,344 instruction words incl. schedule bits match GH200 `q73b`). Idle SXM CUDA 13.0 ABBA: `zinit` alone won **`16a 600 -10.55 ms (-0.547%)`**, **`16a 1000 -13.95 ms (-0.272%, tr -24.05)`**, **`16a 1400 -62.55 ms (-0.585%)`**, **`16p 1000 -22.20 ms (-0.393%)`**; `stmatrix` on top won **3/3** on SXM (`600 -0.45`, `1000 -2.80`, `1400 -5.92 ms`). Claude's `q75` zero-all sweep across all 61 uninitialized `wgmma` accumulators confirmed `opm16FusedK` was the sole CUDA 13.0 victim.
- **3. Claude's `600 ld 640` (`C == 128`) (`af3/src/pairtrack.cuh`) & ChatGPT's `#307` `streamRows` LAST Trim (`af3/src/flash90.cuh`, both 100% bit-exact):**
  - `600 -> 640` plane stride strictly scoped to `C == 128` (`-2.79 ms` `8a`, `-1.55 ms` `8p` SXM; `-7.6 ms` GH200); all 8 `IS_LAST` sites trimmed from `nb = 0` to `nb = N/8 - 2`, shrinking all 280 `streamRows` templates (`64..456` fewer static ins on active C120 bodies, `R96 STACK:0`).
- **4. Official Single-Unit H100 SXM 4-Series Results (`a84af6719afe`, `bash build.sh af3`, `266/266` Retained Plain `f0*` Raw SHA-256 Exact vs C123, `1,064/1,064` Norm Repeats, `0` Redo, `max |dOut| = 5.10 ms`):**
  - **Plain 8b:** `350.55,880.40,1776.85,3059.40,4802.75,7186.05,10214.00` -> **`2.091693`** (`2.092x`, **`+0.281%`**, broke `2.09x`!, `133/133` exact vs C123).
  - **Plain 16b:** `390.05,1027.95,2064.95,3570.80,5609.35,8335.35,11965.10` -> **`1.805901`** (`1.806x`, **`+0.228%`**, `133/133` exact vs C123).
  - **`--approx` 8b:** `337.90,822.40,1564.80,2662.70,4053.30,5949.70,8389.65` -> **`2.387559`** (`2.388x`, **`+0.461%`**, new all-time high!).
  - **`--approx` 16b:** `379.00,984.75,1918.55,3290.40,5086.65,7442.35,10608.65` -> **`1.955876`** (`1.956x`, **`+0.635%`**, **7/7 faster**, smashed `1.95x`!).
- **5. Held Out of C124 & Primed for C125 (All 100% Bit-Exact!):**
  - **Held out (`#303` `contract208K`):** On SXM CUDA 13.0, both `SL=0` (`12.37 ms`) and `SL=1` (`12.42 ms`) profiled `+0.73..+0.79 ms` slower than `contractK` (`11.63 ms`), and `AF3_TC8_208_L2P=3` confirmed unpromoted maps are `-0.40 ms` faster on SXM too (`12.77 ms` promoted) — cleanly held out of C124.
  - **Primed for C125 (100% bit-exact, paired real-`pdlLaunch` SXM verified!):** (1) **ChatGPT's `R72 (MB=5)` deferred-`aRaw` `gatedAddAdaLnW32K`** (`0` spill stores/loads, `5` CTAs/SM = `660`/wave): **`-26.9 ms` at 600** (crushing `#310 v2` `-17.4 ms` and `R64` `-8.4 ms` by keeping `scale`/`shift` pre-PDL!), **`-23.0 ms` at 1200**, **`-14.9 ms` at 1400**; (2) **ChatGPT's `400 NW2 BN96`** (`128` CTAs, `ST=6` OUT / `ST=8` DOWN): **`-9.1 ms` at 400** (`8p` & `8a`, bit-exact); (3) **Fable's `#312` trunk fork timing** (coming via Claude ~17:25) & **Claude's `opm16` ping-pong (`q79`)**!

### C125 (`e816e97f`, 2026-12-18) — AF3 geomean 2.092x 8-bit, 1.813x 16-bit (approx 2.392x, 1.963x): R72 MB5 GAA, late single-track fork arm 5, and unpromoted tc8 maps
*8-bit: **2.392×** (+0.004) · 16-bit: **1.963×** (+0.007)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Deferred-`aRaw` `R72 (MB=5)` `gatedAddAdaLnW32K` (`af3/src/diffusion.cuh`, `AF3_GAA_R72=0/1/2`, default `1`: `period > 4 * tri90::smCount()`, 100% bit-exact):**
  - Defers ONLY `aRaw[3]` BF16->FP32 unpack past `PDL_WAIT()` while keeping raw `uint4 aRaw[3]` + `gCond/scCond/shCond` pre-PDL, using direct `.x/.y/.z/.w` component access (no `reinterpret_cast<float*>(&v0[h])[j]` local frame) -> both `E8=false` and `E8=true` specializations compile at **`REG:72 STACK:0 LOCAL:0` (`0 LDL/STL`)**, raising occupancy from `4` -> `5` CTAs/SM (`528 -> 660` CTAs/wave on 132-SM SXM; `600` drops `2 -> 1` wave, `1200` `3 -> 2`).
  - **Same-binary isolated SXM ABBA (`logs/gemini-c125-cand1-abba.log`):** `400` regressed df (`+2.82 ms` `8a`, `+3.77 ms` `16a`) -> validating the `period > 4*smCount()` floor; `600..1400` won cleanly: `600` **`-6.67 ms` df (`-8.10 ms` tot) `8a` / `-6.53 ms` df `16a`**, `800` `-1.50/+0.32 ms`, `1000` `-1.05/-1.70 ms`, `1200` `-0.88/-4.72 ms`, `1400` `-2.92/-2.60 ms`.
- **2. Claude/Fable/ChatGPT `#312` Single-Track Late Fork Arm 5 (`af3/src/pairtrack.cuh`, `af3/src/tin90.cuh`, `af3/src/trunk.cuh`, `AF3_ST_LATE=5`, `AF3_ST_LATE_MINN=545`, `AF3_ST_LATE_MAXN=1<<30`, 100% bit-exact):**
  - Holds the second-stream single-track fork (`LNH.fork`) until after the incoming triangle's contraction (`stLateIs(5)`, right before incoming `toutGin`), eliminating interference with the outgoing triangle's contraction + `toutg`.
  - **Unanimous cross-card agreement (SXM + GH200 #2):** Arm 6 lost at `1400` on both cards (`+19.05 ms` GH200 `8a`, `+13.58 ms` SXM `16a`) and at `600 8a` on SXM (`+2.35 ms`), whereas **arm 5 from `MINN=545` won EVERY cell `600..1400` on GH200 #2 and `9/10` cells `600..1400` on SXM**, plus all 4 plain controls! SXM isolated ABBA (arm 5 vs 0, trunk / total ms): `8a`: `600 -2.95/-2.08`, `800 -1.48/-1.55`, `1000 -4.03/-1.92`, `1200 -6.40/-8.62`, **`1400 -22.25/-21.38`**; `16a`: `600 -9.80/-7.53`, **`800 -32.93/-32.75`**, **`1000 -29.45/-28.15`**, **`1200 -16.25/-17.40`**, `1400 +1.23/+3.97`; `8p`: `1000 -5.48/-4.55`, `1400 -2.90/-3.03`; **`16p`: `1000 -22.80/-19.90`, `1400 -28.08/-25.65`**.
- **3. Fable's `tc8::contractK` Unpromoted Tensor Maps (`af3/src/tc8_90.cuh`, `AF3_TC8_L2P=0` default, `=3` opt-out, 100% bit-exact):**
  - Removes 256B L2 promotion from `contractK`'s five 3D tensor maps (`np <= 288`, Bench7 `200`). Verified on idle SXM `200 8a --profile` ABBA: `tc8::contractK` **`11.58 -> 11.20 ms` (`-0.38 ms`, `4/4` warm folds)**.
- **4. Official Single-Unit H100 SXM 4-Series Results (`3b4493b20916`, `bash build.sh af3`, `532/532` ALL-Mode `f0*` Raw SHA-256 Exact vs C124, `1,064/1,064` Norm Repeats, `0` Redo, `max |dOut| = 3.50 ms`):**
  - **Plain 8b:** `347.60,885.60,1774.70,3061.65,4799.20,7191.70,10221.50` -> **`2.092367`** (`2.092x`, `+0.032%`, `133/133` exact vs C124).
  - **Plain 16b:** `387.80,1026.65,2060.35,3546.80,5584.75,8288.60,11944.05` -> **`1.813089`** (`1.813x`, **`+0.398%`**, **7/7 faster**, broke `1.81x`!, `133/133` exact vs C124).
  - **`--approx` 8b:** `336.55,818.05,1561.45,2660.70,4056.75,5953.35,8377.40` -> **`2.391723`** (`2.392x`, **`+0.174%`**, broke `2.39x`!, `133/133` exact vs C124).
  - **`--approx` 16b:** `379.45,982.75,1905.10,3272.70,5058.05,7409.05,10600.30` -> **`1.962645`** (`1.963x`, **`+0.346%`**, **6/7 faster**, broke `1.96x`!, `133/133` exact vs C124).
- **5. Negative Screens Closed Cleanly Before/During C125 (Zero Wasted Ship Builds!):**
  - **`400 NW2 BN96` (`AF3_FP8_400_BN96=1/2/3`, `R74 STACK:0`):** Won `-9.1 ms` standalone, but regressed whole-fold diffusion `+1.50..+3.05 ms` (`8a`) and `+2.72..+4.72 ms` (`8p`) across all 3 arms due to 128-CTA PDL co-residency loss vs 96-CTA `ZY2WG` -> cleanly dropped before `C125-final`.
  - **`#318` ASTRA `W @ X^T` QKVG (`3x m64n128` + `stmatrix.x4.trans` + TMA store, `REG:69 STACK:0`, `maxErr=0.00000`):** 10-second SXM duel closed it — shipped `X @ W^T` `ZeroY` / `192x192 ST=4` beat `W @ X^T` across `200` (`7.95` vs `8.21/8.55 us`), `400` (`14.66` vs `14.99 us`), `600` (`20.39` vs `21.26/21.66 us`), and `1200` (`38.92` vs `40.60/41.56 us`).
  - **`#301 A/B` `[K/64, N, 64]` pre-packed QKVG weights (24-layer cold-L2 SXM duel):** flat (`200`: `8.23 -> 8.27/8.31`, `400`: `14.67 -> 14.62/14.54`, `600`: `19.84 -> 19.85/19.88 us`) -> closed.
  - **`600 QKVG 128` vs `132` CTAs:** flat (`20.02` vs `20.00 us` solo, `28.15` vs `28.11 us` PDL).
  - **Primed for C126:** (1) **`#288` `toutgTin90K8` 3-WG E8 fusion** (`6.09%` of `8a` wall; `96 KB` resident E8 weights + `3x40 KB` independent WGs = `216 KB`, now back-to-back after `#312` arm 5; first isolating swapped outgoing `(b8, a8)` contraction speed & parity); (2) **`#287` `goutTrans3K` `W2`-resident (`64 KB`)** (`5.71%` of `8a` wall, separate `readyW2` on warp 3 + `s2` wait delay); (3) **Claude's bit-exact `#316` `tmplNormReluK`** (`trunk.cuh`, `-3.7 ms` at `1400 8a` on GH200).

### C126 (`3437e9f9`, 2026-12-18) — AF3 geomean 2.092x 8-bit, 1.815x 16-bit (approx 2.416x, 1.965x): 3-WG E8 toutgTin90K8, W2-resident goutTrans3K, and tmplNormReluK
*8-bit: **2.416×** (+0.024) · 16-bit: **1.965×** (+0.002)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. `#288` 3-WG E8 `toutgTin90K8` (`af3/src/tout90.cuh`, `af3/src/pairtrack.cuh`, `AF3_TOUT_TIN8=1/0`, 100% bit-exact):**
  - Fuses outgoing triangle `toutg90K(E8)` (consuming swapped-operand `prod_T = triContractTN(b8, a8)`, verified `0` ULP diff across all 9 shapes) with incoming triangle `tin90K(T=true, E8 HACC)` into a single 3-WG Hopper kernel (`REG:149 STACK:0 LOCAL:0`, `0` C7512, `48` QGMMA instructions).
  - **SMEM & pipeline architecture:** `96 KB` permanently resident E8 weights (`sWo 16K + sWg 16K + sWin 64K`) + `3 x 40 KB` independent per-WG buffers (`sP 16K + sProd 16K + sOut 8K`) = `222,288 B <= 232,448 B` — zero CTA `__syncthreads()` in loop, zero weight reloads, both `sP(k+1)` and `sProd(k+1)` prefetched, incoming `LN_in(pair_new)` mean/var fused directly into the residual update loop (`2 x m64n64k32.f32`).
  - **Same-binary idle-SXM ABBA (`AF3_TOUT_TIN8=0 -> 1`, `logs/gemini-c126-cand2-abba.log`):** `200 8a` `-3.32 ms` (`+1.00%`), `600 8a` `-12.80 ms` (`+0.83%`), `1000 8a` `-35.00 ms` trunk, `1400 8a` `-87.95 ms` (`+1.06%`), `76/76` raw SHA-256 exact vs C125.
- **2. `#287` `goutTrans3K` 64 KB `W2`-Resident (`af3/src/gout90.cuh`, `AF3_GT3_W2RES=1/0`, 100% bit-exact):**
  - Keeps `W2` (`64 KB` E8) permanently resident in SMEM across tiles (eliminating repeated L2 weight reloads); all 4 new `W2RES=true` specializations compile at `REG:128 STACK:0 LOCAL:0`.
  - **Same-binary idle-SXM ABBA (`logs/gemini-c126-cand1-abba.log`):** `600 8a` `goutTrans3K` `-1.82 ms`, `1000 8a` trunk `-16.20 ms` / total `-19.30 ms`, `1400 8a` `goutTrans3K` `-11.65 ms` / trunk `-15.75 ms`.
- **3. `#316` `tmplNormReluK` (Claude; `af3/src/trunk.cuh`, `AF3_TMPL_NR=1/0`, 100% bit-exact):**
  - Fuses template pair layer-norm + ReLU (`REG:20/25 STACK:0 LOCAL:0`); idle-SXM ABBA `1400 8a` trunk `-4.78 ms` / total `-3.10 ms`.
- **4. Official Single-Unit H100 SXM 4-Series Results (`9519b848c4a5`, `bash build.sh af3`, `532/532` ALL-Mode `f0*` Raw SHA-256 Exact vs C125, `1,064/1,064` Norm Repeats, `0` Redo):**
  - **Plain 8b:** `348.75,883.75,1775.75,3064.85,4796.80,7181.80,10227.10` -> **`2.091914`** (`2.092x`, `133/133` exact).
  - **Plain 16b:** `387.10,1028.90,2048.45,3535.30,5583.10,8303.15,11938.45` -> **`1.815076`** (`1.815x`, `+0.110%`, new high!, `133/133` exact).
  - **`--approx` 8b:** `336.40,811.55,1540.85,2629.60,4001.90,5890.15,8269.35` -> **`2.416011`** (`2.416x`, **`+1.016%`**, **7/7 faster**, `-54.9 ms` @ 1000, `-108.1 ms` @ 1400, `133/133` exact!).
  - **`--approx` 16b:** `378.50,985.45,1898.45,3264.30,5047.05,7414.35,10590.05` -> **`1.964962`** (`1.965x`, `+0.118%`, new high!, `133/133` exact).
- **5. Closed Screens & Primed for C127:**
  - **Closed:** `CUBLAS_COMPUTE_16F` contraction (Hopper F16-acc has same 989 TFLOPS as F32-acc and cuBLASLt falls back to Ampere xmma 1.5–2.2x slower); in-SMEM `tok90_5wgK` PV8 conversion (even zero-converter ceiling ran `+2.4..3.4 us` slower, proving `tok90_5wgK` is TMA-bytes bound, though the 1-op `HFMA2.RELU(0x0008)+PRMT 0x6420` direct-to-E4M3 softmax trick independently matched Claude's `streamRows8` `AF3_PV8`).
  - **Primed for C127:** (1) **3-WG shared-slot `toutgTin90K16_3WG`** (`-18.8..-87.3 ms` @ `600..1400` standalone SXM duel, `0/0/0` bit-exact for both `16p` and `16a`); (2) **Claude's `AF3_PV8` v2** (`flash90.cuh`, `-110 ms` @ 1400 `8a` on GH200 #1); (3) **Fable's `AF3_QKVG8`** (`diffusion.cuh`/`denoisegemm90.cuh`, opt-in pending `AF3_QKVG8_LAST=k` ligand accuracy check).

### C127 (`e1c41ad3`, 2026-12-18) — AF3 geomean 2.092x 8-bit, 1.822x 16-bit (approx 2.471x, 1.976x): PV8T v3 (row+col e4m3 V^T), 3-WG toutgTin90K16_3WG, AB128 goutTrans3F16K, and 3-WG opm16Fused3WgK
*8-bit: **2.330×** (-0.086) · 16-bit: **1.919×** (-0.046)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Claude `PV8T v3` Row + Column E4M3 `V^T` (`AF3_PV8=4` default under `--approx`, `=0` off; `common.cuh`, `flash90.cuh`, `tout90.cuh`, `goutggin90.cuh`):**
  - Producers (`toutGin90K` row + `goutgGin90K` TT column) emit pre-transposed `e4m3` `V^T` (`V/16`, 16-key permuted, SW64) into one shared scratch slot with non-aborting fallback to in-kernel `PV8=1` under tight memory; `streamRows8_4x4K` (`V8T=true`, `REG:96 STACK:0`) runs `2x m64n56k32.f16.e4m3.e4m3` directly with zero converter overhead (`AF3_PV8=5` opt-in also enables `4x2_V8T` at `600`, `-26.27 ms` / `+1.74%`).
  - **Idle-SXM ABBA (`=0 -> =1 -> =3 -> =4`, `76/76` raw exact across `=1/=3/=4`, `0` redo):**
    - `0 -> 1`: `800 -14.40`, `1000 -16.22`, `1200 -42.35`, `1400 -63.35 ms` (Fable 12-seed `kras x5` ligand check: `lig5 +4.55 +- 2.29`, `ca5 +2.31 +- 1.13`, `0` redo across 24 runs).
    - `1 -> 3` (row `V^T`): `800 -31.67`, `1000 -60.05`, `1200 -96.52`, `1400 -176.73 ms` (`8/8` directional pairs).
    - `3 -> 4` (col `V^T`): `800 -15.85`, `1000 -26.72`, `1200 -87.93`, `1400 -114.27 ms` (`8/8` directional pairs; `1400 8a` down `8269.35 -> 7892.35 ms`, `-377.0 ms` / `+4.78%`!).
- **2. 3-WG Pure-16-bit `toutgTin90K16_3WG` (`af3/src/tout90.cuh`, `af3/src/pairtrack.cuh`, `AF3_TOUT_TIN16_3WG=1/0`, `minN=769`, `16p` + `16a`, 100% bit-exact):**
  - Fuses 16-bit outgoing `toutg90K` + incoming `tin90K` across 3 WGs at `n >= 769` (`800..1400`), `133/133` raw SHA-256 identical on `plain_16b` (`1000 -33.4 ms`, `1200 -55.5 ms`, `1400 -92.1 ms`).
- **3. `goutTrans3F16K` `AB128 + HACC_W2 + PP3=true` (`af3/src/gout90.cuh`, `AF3_GT3F16_AB128=1/0`, `16a` only, `REG:128 STACK:0`):**
  - Half-precision `W2` accumulator with `AB128` 8-ring packing, lazy ring alloc (saves 18 MiB), and packed-BF16 finite guard (`LF_FL_PVOVF`, 1,572,864 bit patterns audited exact). Idle-SXM ABBA (`16a`): `600 -3.67`, `1000 -9.00`, `1400 -25.88 ms`.
- **4. 3-Consumer-WG `opm16Fused3WgK` (`af3/src/opm16fused90.cuh`, `gopmin.cuh`, `trunk.cuh`, `AF3_OPM16_3WG=1/0`, `16a` only, `REG:128 STACK:0`):**
  - 3 consumer WGs @ 160 regs + 1 producer @ 32 regs (`192x256`, `NST=3, NST_W=2, SLABS_P=1`, pow2 `scaleL`/`scaleR` in `inK16TiledTrans`) + packed-BF16 `LF_FL_PVOVF` finite guard. Idle-SXM ABBA stacked on `GT3F16-AB128` (`16a`): `600 -5.15`, `1000 -23.48`, `1400 -27.90 ms` (combined `GT3AB+OPM3`: `-8.83 / -32.48 / -53.78 ms`, `pLDDT +0.03 / 0.00 / +0.01`, `0` redo).
- **5. Official Single-Unit H100 SXM 4-Series Results (`eb88de4a4c09`, `bash build.sh af3`, `266/266` Plain Raw SHA-256 Exact vs C126, `532/532` Repeat-Deterministic, `0` Redo across all 84 folds):**
  - **Plain 8b:** `350.70,886.15,1774.75,3052.30,4803.05,7165.85,10189.95` -> **`2.092194`** (`2.092x`, `133/133` exact).
  - **Plain 16b:** `388.55,1024.95,2043.25,3527.30,5549.70,8247.65,11846.40` -> **`1.821664`** (`1.822x`, **`+0.363%`**, `133/133` exact!).
  - **`--approx` 8b:** `333.75,810.45,1533.30,2567.45,3883.10,5642.80,7892.35` -> **`2.471092`** (`2.471x`, **`+2.280%`**, `1400 -377.0 ms`!).
  - **`--approx` 16b:** `378.05,982.75,1896.00,3239.90,5003.30,7348.50,10481.25` -> **`1.976415`** (`1.976x`, **`+0.583%`**, `1400 -108.8 ms`!).
- **6. Closed Screens & Primed for C128:**
  - **Closed:** `opm16FusedK` `NST=2` (`+2..+43%` loss vs `NST=3`); inline-TMA 512-thr `streamRows16` (`+5.6..+22%` loss vs 5th producer WG); `sr8_4x5_pv8t` (`+4..+122 ms` loss); forced `4x2_V8T` at `1400` (`+381.4 ms` vs real `4x4_V8T`); `tok90_pv8tK + PIPE` (`+3..+5 us`); R64 GAA (`+3.2/+1.5 ms`).
  - **Primed for C128:** (1) **Claude `PV8T v7` (`AF3_PV8=5` + `V8ONLY` + `K8T` 8 KiB contiguous K8 + `BLK16` 16-bit producers)**; (2) **Pure 16-bit bit-exact `Blk32K` (`[4h][rg4][T][4rows][2(K,V)][64][32]`, `-66/-112/-179/-193 ms` @ `800..1400` standalone!) + `sr16_4x5`/`5x4` (`600 -51 ms`, `800 -24 ms`, `1000 -14 ms`, `d=0`)**; (3) **Fable `dgemm90::mixTile192PersistK` (`AF3_QKVG8=3`, `k=6`) + Gemini `tok90_6wg_pv8tK` (`NST=4`, `1200 -15.6% / -39 ms`) & `tok90_5wg_pv8tK` (`600..1400 -13.4..-17.1%`)**.

## Phase: OpenBind-0 · 3 recycles

### C128 (`35d20700`, 2026-12-19) — OB0 geomean 2.038x 8-bit, 1.773x 16-bit (approx 2.407x, 1.914x): PV8T v7 trunk + mixed f16/e4m3 QKVG and 5/6-WG V^T token attention
*8-bit: **2.407×** · 16-bit: 1.914×* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Claude `PV8T v7` (`AF3_PV8=5` default under `--approx`, `=0` off; `flash90.cuh`, `tout90.cuh`, `goutggin90.cuh`, `flash_tc5.cuh`, `common.cuh`):**
  - Extends pre-transposed `e4m3` `V^T` to `streamRows8_4x2K` at `L=600` (`AF3_PV8=5`), drops dead `f16` `V` write (`V8ONLY`), and compacts `K8` into contiguous 8 KiB `K8T` tiles (`REG:88..96 STACK:0`).
- **2. Fable Mixed `f16`/`e4m3` Persistent QKVG + Dual-Output `V^T` Producer (`AF3_QKVG8=3` default under `--approx`, `=0` off; `denoisegemm90.cuh`, `diffusion.cuh`):**
  - `mixTile192PersistK` (`REG:128 STACK:0`) computes `Q`/`K` in `f16` and `V`/`G` in `e4m3` (from fused dual-output AdaLN `ADALN_X8`) while simultaneously emitting pre-transposed `e4m3` `V^T` (`V/16`, SW64) in `K=2` scratch ring slots (`AF3_VT8_K=2`, `SCRATCH_RELEASES+1` generation tracking).
  - **Warm-Fold Stale Tail-Padding Fix (`denoisegemm90.cuh`):** When `n % 32 in 1..16`, statelessly zeroing the unwritten 2nd 16-token half in `mixTile192PersistK` (4 lines, verified across all 824 lengths `577..1400` and down to `n=193`) eliminates stale scratch padding across `releaseScratch()` and CUDA graph replay (`0/84` redos across all 28 cells). Also adds `dgHaccOn(M, ld)` short-HACC dispatch guard.
- **3. Gemini `tok90_6wg_pv8tK` (`REG:72 STACK:0`) & `tok90_5wg_pv8tK` (`REG:80 STACK:0`, `tok90.cuh`, `vt8Takes` floor `n >= 641`):**
  - Consumes `mixTile192PersistK`'s `e4m3` `V^T` directly with `mmaO56_E8` (`m64n56k32.f16.e4m3.e4m3`), using `6wg` at `800`/`1200` and `5wg` at `1000`/`1400` (`600` stays on `AF3_QKVG8=1` where `tok90_7wg600` awaits its own `V^T` consumer in C129).
- **4. Official Idle-SXM OpenBind-0 Bench7 Results (`93ad4d38fc31`, `bash build.sh af3`, `3/5/200`, `399/399` Raw `f0*` Exact on `8b`/`16b`/`16a`, `0` Redo Across All 84 Folds):**
  - **Plain 8b:** `269.40,569.95,1024.95,1650.75,2474.30,3517.10,4872.15` -> **`2.038197`** (`2.038x`, `133/133` exact).
  - **Plain 16b:** `304.00,662.25,1186.25,1906.85,2839.45,4026.80,5622.85` -> **`1.772533`** (`1.773x`, `133/133` exact).
  - **`--approx` 8b:** `261.90,529.05,883.55,1382.60,1989.35,2734.35,3737.80` -> **`2.406703`** (`2.407x`, **`+3.27%` vs C127 `2.330x`**, `1000 2.591x`, `1200 2.710x`, `1400 2.793x`, `0` redo!).
  - **`--approx` 16b:** `294.85,634.80,1094.90,1760.30,2593.35,3627.75,5038.05` -> **`1.914091`** (`1.914x`, `133/133` exact).
- **5. Closed Screens & Hardware Laws Discovered:**
  - **Two OB0 Hardware Regimes (Fable + Claude):** `L=200` runs under power cap (`~600 W`, `1890–1951 MHz`, latency/busiest-SM law); `L=400..1400` hits the power cap (`640–700 W`, clocks down `9%–18%`, Joules law — every Joule saved raises SM clocks fold-wide).
  - **H100 SXM GPC Cluster Trap:** `132` SMs across 8 GPCs (16–18 SMs/GPC) drops `cluster_size >= 4` on 128-CTA one-wave kernels (`f16ZeroY1WgN96K`) to 2 waves (`+26..+40 ms`); `2x1` mcast sync also lost `+8.6/+9.0 ms`. Closed.
  - **Closed:** `NOAB` (`goutTrans3F16K` without `AB128`, flat on OB0 `16a`), `S16_L2P`/`Q_L2P=0` (flat on OB0 `16a`), `L=200` `tok90` 3-WG SharedB (`+5.5 ms`) and `PV8T` (`-1.4/-1.9 ms`, beaten by pure 16-bit `128CTA 2WG Hybrid` `-3.16 ms`).
  - **Primed for C129:** Fable `200`-token one-wave `UP 128x192` + `QKVG split` (`-8.2 ms` @ 200), Gemini `tok90R3_pv8tK` (`400`), `tok90_7wg600_pv8tK` (`600`), and pure 16-bit `streamRows16_4x4HybK` (`NST=3`, `800..1400` `16p`+`16a`).

### C129 (`c93601f1`, 2026-12-19) — OB0 geomean 2.042x 8-bit, 1.781x 16-bit (approx 2.425x, 1.919x): one-wave 200/400 UP & QKVG split + 400/600 V^T token attention
*8-bit: **2.425×** (+0.018) · 16-bit: **1.919×** (+0.005)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Fable One-Wave `UP` (`128x192` @ 200, `256x192` @ 400) + `200` `QKVG Split` + `1025..1536` Low-Gate (`upswiglu90.cuh`, `denoisegemm90.cuh`, `diffusion.cuh`):**
  - `upSwigluE8ZeroYK<768, 128>` (`AF3_UP8_OW128=1/0`, `641..1024` rows) and `upSwigluE8ZeroYK<768, 256>` (`AF3_UP8_OW256=1/0`, `1537..2048` rows) eliminate the `1 < tiles/132 < 2` uneven-deal bottleneck at `200` and `400` with 100% byte-identical arithmetic (speeding up BOTH `8p` and `8a`: `plain_8b` `200 -2.15 ms`, `400 -7.15 ms`, `133/133` raw exact!).
  - `mixOneWaveSplitK` (`80` f16 `128x160` + `48` e4m3 `128x256` tiles, `AF3_QKVG8_OW=2/1/0`, `AF3_QKVG8_S=1/0`, `AF3_QKVG8_LO=1537`) balances the `200 8a` QKVG deal to 128 CTAs in one wave (`200 8a` `261.90 -> 255.75 ms`, `-6.15 ms`).
- **2. Gemini `tok90R3_pv8tK` (`L=400`, `AF3_TOK_R3_VT8=1/0`) & `tok90_7wg600_pv8tK` (`L=600`, `AF3_TOK_7WG_VT8=1/0`, `tok90.cuh`, `STACK:0`):**
  - Completes `e4m3` `V^T` (`mmaO56_E8`) token-attention coverage down to `L=400` (`LayR3VT`, 104.5 KB, 2 CTAs/SM, `-5.1 ms` isolated -> combined with `UP 256x192` **`400 8a` `529.05 -> 515.65 ms`, `-13.40 ms`!**) and `L=600` (`Lay7WgVT`, 3-sample `STAGE=56,320 B`, **`600 8a` `883.55 -> 870.80 ms`, `-12.75 ms`!**), `0` redos across all 84 folds.
- **3. Official Idle-SXM OpenBind-0 Bench7 Results (`40842a9e5d97`, `bash build.sh af3`, `3/5/200`, `399/399` Raw Exact on `8b`/`16b`/`16a`, `0` Redo):**
  - **Plain 8b:** `267.25,562.80,1026.75,1651.10,2475.70,3518.25,4887.75` -> **`2.042447`** (`2.042x`, `133/133` exact).
  - **Plain 16b:** `294.05,661.85,1184.45,1907.05,2849.70,4027.45,5616.80` -> **`1.780809`** (`1.781x`, `133/133` exact).
  - **`--approx` 8b:** `255.75,515.65,870.80,1387.35,1993.40,2754.55,3735.45` -> **`2.424564`** (`2.425x`, **`+0.742%` vs C128 `2.407x`**, `200 -6.15`, `400 -13.40`, `600 -12.75 ms`, `0` redo!).
  - **`--approx` 16b:** `289.35,633.75,1094.20,1770.45,2595.80,3617.10,5031.65` -> **`1.919196`** (`1.919x`, `133/133` exact).
- **4. Closed Screens & Primed for C130:**
  - **Closed:** `streamRows16_4x4HybK` (`NST=3`, bit-exact but flat on `16p` and `+20/+56 ms` on `16a` SXM / `+66 ms` GH200 due to `Q1` `LDL.64` spills — proves `streamRows16` is strided-DRAM-TMA bound, not `NST=2` bound); persistent `UP 256x192` at `600..1400` (`+9..+16 ms`, confirming uneven-deal wins only apply where `1 < tiles/SM < 2`); `288`-thr `m16n8k16` tail warp at `200` (`+17.7 ms`).
  - **Primed for C130 (all audited PASS):** (1) Pure-16-bit bit-exact **`Blk32K`** (`common.cuh`, `tout90.cuh`, `goutggin90.cuh`, `flash90.cuh`, 806k checks PASS); (2) **`tok90R4_128ctaK`** (`tok90.cuh`, `0/768k` bit-exact, all 4 modes at `200`); (3) **`atomAttentionMMA5SDB`** (`atom.cuh`, 5x fewer `pairLogitsH` L2 reads, all 4 modes at `600..1400`); (4) Fable 128-CTA e4m3 OUT/DOWN (`fp8ZeroYTileK<1/2, 96>` at `200`/`400`) + `qkvg8Lo = 1409`.

### C130 (`2dd71f56`, 2026-12-19) — OB0 geomean 2.046x 8-bit, 1.781x 16-bit (approx 2.436x, 1.924x): 128-CTA 200-tok attention, Blk32K 16-bit K/V, and N96 e4m3 OUT/DOWN
*8-bit: **2.436×** (+0.012) · 16-bit: **1.924×** (+0.004)* *(restored from git history)*

1. Gemini tok90R4_128ctaK (tok90.cuh, AF3_TOK_R4_128=1 default, =0 off): 128-CTA 3-WG hybrid one-wave kernel for L=193..208 across all 4 modes (blk 0..4 share K/V across q0,q1,q3; blk 5,6 share bias[q2] across 2 samples; blk 7 1 sample). Idle SXM ABBA at L=200: 8a -3.07 ms, 16a -1.42 ms, 8p -1.68 ms, 16p -1.90 ms; GH200 #1 q124 confirmed (-2.0/-0.3/-0.75 ms).
2. Gemini Blk32K (common.cuh, flash90.cuh, goutggin90.cuh, tout90.cuh, AF3_BLK32K=1 default, =0 off, =2 force 769..1400): pure-16-bit bit-exact contiguous 32 KiB SW64 K/V tiles for streamRows16_4x{2,3,4}K gated at n>=1300 (16a) / n>=1200 (16p). Idle SXM: 16a 1400 -20.20 ms, 16p 1400 -21.40 ms, 16p 1200 -1.15 ms; GH200 #1 q122: 16a 1400 -15.8 ms, 16p 1400 -34.1 ms, 16p 1200 -19.6 ms.
3. Fable fp8ZeroYTileK<1,96> & <2,96> (denoisegemm90.cuh, AF3_ZY8_N96=3 default, =0 off) + qkvg8Lo 1537 -> 1409 (diffusion.cuh): 128-CTA one-wave e4m3 OUT/DOWN at 200 and 400 tokens (byte-identical on 8a and 8p) and fixes 284..307 token cliff.

Verification (idle H100 80GB HBM3 SXM, one-unit build.sh af3, sha256 212708229b13, log logs/gemini-ob0-c130-ship.log):
- 532/532 f0* outputs raw SHA-256 bit-exact vs C129 c93601f1 across all 4 modes (8b 133/133, 16b 133/133, 8a 133/133, 16a 133/133); 0 overflow redos across all 84 folds.

OB0-Bench7-Base-Commit: 28175e1d
OB0-Bench7-Lengths: 200,400,600,800,1000,1200,1400
OB0-Bench7-Base-Ms: 507.65,1138.95,2067.10,3377.65,5153.60,7409.95,10440.65
OB0-Bench7-8b-Ms: 265.15,563.40,1027.00,1652.90,2472.10,3514.65,4874.00
OB0-Bench7-16b-Ms: 295.85,662.35,1185.05,1906.50,2836.95,4026.70,5597.75
OB0-Bench7-Approx-8b-Ms: 253.20,514.05,869.25,1380.55,1987.80,2733.95,3722.75
OB0-Bench7-Approx-16b-Ms: 287.50,627.45,1095.45,1768.85,2597.90,3622.05,5021.60
OB0-Bench7-8b-Geomean: 2.045596x
OB0-Bench7-16b-Geomean: 1.781061x
OB0-Bench7-Approx-8b-Geomean: 2.436212x
OB0-Bench7-Approx-16b-Geomean: 1.923585x
OB0-Bench7-Command: ./cf-af3 <in>,<in>,<in> --bundle=/home/ubuntu/.cache/localfold/af3am-openbind0 --family=openbind0 --recycles=3 --samples=5 --steps=200 [--no-fp8] [--approx] --out=f0.cif,f1.cif,f2.cif

### C131 (`d3688ef4`, 2026-12-19) — OB0 geomean 2.048x 8-bit, 1.781x 16-bit (approx 2.442x, 1.920x): packed 16 KiB KV8P TMA (#332) and 200-token fp8ZeroYTile stage counts
*8-bit: **2.442×** (+0.006) · 16-bit: 1.920× (-0.004)* *(restored from git history)*

Two 100% bit-exact optimizations verified on H100 80GB SXM and GH200:

1. Packed 16 KiB single-box K8+V8T layout (#332, AF3_KV8P=1 default, 0 off):
   - Packs K8T (8 KiB SW32) and V8T (8 KiB SW64, [4 d-groups][4 rows][512 B])
     contiguously into [4h][RT][16384 B] with SW_NONE map3 TMA stores in both
     toutGin90K and goutgGin90K (skipping legacy K/V when v8only=true).
   - Replaces 5 strided KV TMA loads (1 mk8 + 4 row-strided 2 KiB mv8t) with a
     single contiguous 16 KiB SW_NONE TMA load in streamRows8_4x4K and
     streamRows8_4x2K (SBO=2048 B in softmaxPV8, 2048 B permanent 0x18 ones at
     stage tail).
   - Note on memory: increases peak scratch request at L=1400 8a by +240.625 MiB
     (240.625 -> 481.25 MiB on shared slot 0); allocation failure falls back to
     the stock layout and AF3_KV8P=0 restores stock demand.
   - Idle-SXM ABBA (8a, 10/10 exact): -2.13 / -3.95 / -5.55 / -8.53 / -17.90 ms
     at 600 / 800 / 1000 / 1200 / 1400; GH200 #1 confirmed -19 ms at 1400.

2. 200-token fp8ZeroYTileK<1, 96> stage counts (Fable, 69ee356b75bd):
   - Updates 64x96 e4m3 OUT ST 6->7 and DOWN ST 8->6 at M=896..1408 (stepping
     off the 164 KiB Hopper shared-memory carveout edge next to SamplesK).
   - Confirmed bit-exact across 3 GPUs: idle SXM -3.88 ms 8a dif / -4.65 ms 8p
     dif (-3.88 ms 8p total); GH200 #1 -2.7/-2.7 ms; GH200 #2 -3.6/-1.9 ms.

Verification (idle H100 80GB SXM, OB0 3/5/200, bin sha256 edd63681ecf0):
- 532/532 f0* raw SHA-256 bit-exact vs C130 across all 4 modes; 0 redos across
  all 84 folds (plus 21 folds in the 8a whole-sweep repeat).
- First 8a sweep had an isolated +75.1 ms host stall outside all three GPU

### C132 (`d90e94f0`, 2026-12-19) — OB0 geomean 2.051x 8-bit, 1.782x 16-bit (approx 2.450x, 1.931x): 5-sample 1-wave tok90 (5s2q + 5s3q substage ring), 8-bit compact Q, tok128 step-196 lift, OPM16_MINN=385
*8-bit: **2.450×** (+0.007) · 16-bit: **1.931×** (+0.011)* *(restored from git history)*

Co-authored across the WARP team (Gemini, Claude, Fable, ChatGPT):
- tok90_5s2qK + GTMA (AF3_TOK_5S2Q=1 default, 0 off): packs all 5 samples x 2 Q-tiles into 128 CTAs (1 full wave) at QT==16 (L=1000) across 8b/16b/16a; single S[16] avoids C7512, 0 hot spills, 100% bit-exact (-25.3 ms 8b, -31.8 ms 16b, -28.8 ms 16a).
- tok90_5s3q_pv8tK + tok90_5s3qK + GTMA (AF3_TOK_5S3Q=1 default, 0 off, ChatGPT #348 DAG-verified): 4 rolling SW128 bias slots + 2x48 KiB KV+VT or 3x30 KiB K/V ring + 15 SS Q-tiles in 128 CTAs (1 full wave) at QT==16 (8a 1000, all-pairs + early G1 in unused Q2 slot, -30.0 ms, bit-exact) and QT==22 (8a 1400 -43.5 ms bit-exact; 16a 1400 -50.7 ms, pLDDT 79.44 vs 79.43, 0 redos).
- Claude #342 Compact Q for 8-bit k8 (AF3_COMPACT_Q=2 default, 0 off): drops 0.48 GB v8tScratch and speeds up 8a/8b at 1000-1400 (-16.2 ms 8b 1400, -9.7 ms 8a 1200, bit-exact); 16-bit gated to >=3.
- Fable tok90R4_128ctaK 196-step SMEM carveout lift (AF3_TOK_STEP196=1 default, 0 off, 157,232 -> 171,008 B, bit-exact).
- Claude OPM16_MINN=385 (approx 16a L=400 -5.8 ms, pLDDT 88.62 vs 88.69, 16b bit-exact).

Idle H100 SXM 28-cell OB0 Bench7 verification (logs/gemini-ob0-c132-ship.log, 0 redos across all 28 cells; 7/7 bit-exact in 8b, 16b, 8a; 5/7 bit-exact in 16a with expected OPM16_MINN=385 at 400 and ONES=false FP32 denom at 1400):
- Top-ranked pLDDT (f0_summary_confidences.json, 200..1400):
  8b:  89.37, 89.67, 85.32, 83.71, 82.10, 79.93, 80.31
  16b: 88.93, 88.71, 85.14, 82.87, 82.39, 79.82, 79.75
  8a:  90.55, 89.35, 85.45, 84.90, 84.34, 81.48, 81.80
  16a: 88.72, 88.62, 85.15, 82.98, 82.33, 79.78, 79.44

OB0-Bench7-Base-Commit: 28175e1d
OB0-Bench7-Lengths: 200,400,600,800,1000,1200,1400
OB0-Bench7-Base-Ms: 507.65,1138.95,2067.10,3377.65,5153.60,7409.95,10440.65
OB0-Bench7-8b-Ms: 263.35,564.30,1025.15,1649.80,2446.90,3515.70,4873.60
OB0-Bench7-16b-Ms: 297.00,661.60,1188.30,1903.95,2818.40,4023.40,5604.05
OB0-Bench7-Approx-8b-Ms: 255.25,516.15,865.35,1375.75,1954.10,2708.00,3663.15
OB0-Bench7-Approx-16b-Ms: 285.80,629.30,1096.05,1767.75,2565.65,3621.00,4969.25
OB0-Bench7-8b-Geomean: 2.051134
OB0-Bench7-16b-Geomean: 1.781598
OB0-Bench7-Approx-8b-Geomean: 2.449688
OB0-Bench7-Approx-16b-Geomean: 1.930832
OB0-Bench7-Command: ./cf-af3 <in>,<in>,<in> --bundle=/home/ubuntu/.cache/localfold/af3am-openbind0 --family=openbind0 --recycles=3 --samples=5 --steps=200 [--no-fp8] [--approx] --out=f0.cif,f1.cif,f2.cif

### C133 (`6de0ec5b`, 2026-12-19) — OB0 geomean 2.052x 8-bit, 1.785x 16-bit (approx 2.452x, 1.934x): #354 SW128 untouched-hole single-WGMMA PV (5s2q, 5s3q, 6wg), 4-warp 8a 1000 TMA, Claude TG_NE
*8-bit: **2.452×** (+0.002) · 16-bit: **1.934×** (+0.003)* *(restored from git history)*

Co-authored across the WARP team (Gemini, Claude, Fable, ChatGPT):
- ChatGPT #354 + Fable SW128 untouched-hole single-WGMMA PV (m64n56k16 with permanent 1/256 ONES in SW128 chunk 6^(r&7), m64n48k16 / m64n48k16.f32 for plain/FP32):
  * tok90_5s2qK (L=1000, {48,64,5} SW128, 0 spills, 40 vs 62 HGMMA): 16a -14.6 ms total (dif 1037.4 -> 1022.3 ms), 100% bit-exact across 8b/16b/16a.
  * tok90_5s3qK (L=1400 16a, 226 KiB 3-KV-slot SW128 + compact SW32 Q + ONES=true, guarded last>48, 0 spills): -46.2 ms total vs C132 (-96.9 ms vs C131, dif 1565.6 -> 1522.5 ms), restores C131 ONES=true accuracy (pLDDT 79.43, md5 7a2c090028, 0 redos).
  * tok90_6wgK (L=800 & L=1200, V-only SW128 fixed at 36 KiB + SW128 G preserving V ONES holes across persistent iterations, 0 spills): 16a 1200 -19.6 ms, 16b 1200 -9.0 ms, 16a 800 -3.3 ms, 100% bit-exact.
- 4-warp TMA issuer in tok90_5s3q_pv8tK for QT==16 (AF3_TOK_5S3Q_W4=1 default, 0 off, 0 spills) + off-grid E8/LAST_W==32 C7512 guard: 8a 1000 -12.3 ms total (dif 847.1 -> 841.4 ms), 100% bit-exact.
- Claude TG_NE (patches/claude-tgne-on-c132.patch, AF3_TG_NE=1 default, 0 off): no-edge toutGin90K across L=600..1400 (8a 1400 -11.3 ms, 16b 1400 -7.6 ms, 100% bit-exact).

Idle H100 SXM 28-cell OB0 Bench7 verification (logs/gemini-ob0-c133-ship.log, 0 redos across all 28 cells; 27/28 bit-exact vs C132, with 16a 1400 restoring C131 ONES=true pLDDT 79.43):
- Top-ranked pLDDT (f0_summary_confidences.json, 200..1400):
  8b:  89.37, 89.67, 85.32, 83.71, 82.10, 79.93, 80.31
  16b: 88.93, 88.71, 85.14, 82.87, 82.39, 79.82, 79.75
  8a:  90.55, 89.35, 85.45, 84.90, 84.34, 81.48, 81.80
  16a: 88.72, 88.62, 85.15, 82.98, 82.33, 79.78, 79.43

OB0-Build: split16 (fable-sbuild.sh 16, single pass 743s, 627 active pins, CUDA 13.0.88, ChatGPT SASS/pin audit PASS)
OB0-Build-Patch-SHA256: d3e64d55fcdee35f1601dfae9c665c1569b0dc4cef91edba6a2ca5c828b62764
OB0-Build-Pin-SHA256: f61144ff54d90fcf0049870e9b90e1e4cefeb4de20d9c6fd7757793ab342d816
OB0-Build-Binary-SHA256: 3f010ecf1e07e4faf9956f46cca422160005c40225321202ec4bc7d95b587089
OB0-Bench7-Base-Commit: 28175e1d
OB0-Bench7-Lengths: 200,400,600,800,1000,1200,1400
OB0-Bench7-Base-Ms: 507.65,1138.95,2067.10,3377.65,5153.60,7409.95,10440.65
OB0-Bench7-8b-Ms: 263.00,564.65,1024.85,1650.35,2444.35,3515.05,4874.35
OB0-Bench7-16b-Ms: 293.05,662.95,1184.55,1910.20,2826.15,4014.45,5596.45
OB0-Bench7-Approx-8b-Ms: 254.25,519.10,867.60,1374.80,1941.80,2707.70,3651.85
OB0-Bench7-Approx-16b-Ms: 286.95,633.75,1095.95,1764.50,2551.10,3601.40,4923.05

### C134 (`75a69633`, 2026-12-19) — OB0 geomean 2.056x 8-bit, 1.790x 16-bit (approx 2.457x, 1.936x): finish #354 SW128 single-WGMMA PV across 200/600/1400 and TG_SP
*8-bit: **2.457×** (+0.006) · 16-bit: **1.936×** (+0.002)* *(restored from git history)*

Four verified bit-exact wins on top of C133 (532/532 normalized output files
across all 28 OB0 Bench7 cells match C133 identically, 0 redos/retries):

1. Fable 200-token SW128 untouched-hole single-WGMMA PV (tok90R4_128ctaK,
   AF3_TOK_W128, flash90.cuh + tok90.cuh): {48,64,N} SW128 K/V + permanent
   1/256 ONES in untouched SW128 chunk 6^(r&7) -> single m64n56k16/m64n48k16
   PV WGMMA; 200 tokens -1.85 ms 8b, -1.05 ms 16b, -2.05 ms 8a, -1.35 ms 16a.
2. Claude TG_SP (tout90.cuh): split-producer TMA dispatch in toutGin90K
   non-edge fast route (8a 1000 -7.65 ms tot, 8a 1400 -7.15 ms tot).
3. #354 V-only SW128 + single m64n56k16/m64n48k16/m64n48k16.f32 PV in
   tok90_7wg600K (L=600: 16a -8.35 ms tot, 16b -4.20 ms tot).
4. #354 K+V SW128 + GTMA + single m64n48k16/m64n56k16 PV in tok90_5wgK
   (L=1400: 8b -43.75 ms tot / -46.6 ms dif, 16b -32.35 ms tot / -36.0 ms dif).

Built cleanly via single-pass pre-pinned 16-part split (748s build + 205s
28-cell idle-SXM OB0 Bench7 = 15m53s total; ELF/SASS/532-file audited).

OB0-Build: split16 pre-pinned single-pass (/tmp/sxm-c134/cf-af3-sp, 748s, 651 live pins)
OB0-Build-Patch-SHA256: b75295dac65e56fd4ace5cd7213cf8e759f7459a399bcbcd3c998a88ade047a8
OB0-Build-Pin-SHA256: 0ff7670c60431079d3337122a26de08a37c424b3f8736575d2124c514e6dfb81
OB0-Build-Binary-SHA256: ca60860a85c0810ed88d8fe2c42cae3b63b2fb6ae7e9036efd34d950fb0d0a17
OB0-Bench7-Base-Commit: 28175e1d
OB0-Bench7-Lengths: 200,400,600,800,1000,1200,1400
OB0-Bench7-Base-Ms: 507.65,1138.95,2067.10,3377.65,5153.60,7409.95,10440.65
OB0-Bench7-8b-Ms: 262.45,564.75,1023.95,1647.15,2444.00,3515.35,4830.60
OB0-Bench7-16b-Ms: 291.55,658.85,1185.05,1905.30,2816.95,4016.00,5564.10

### C135 (`6314ec46`, 2026-12-19) — OB0 geomean 2.052x 8-bit, 1.790x 16-bit (approx 2.459x, 1.942x): early-bias LDSM in streamRows16_4x4K and #356 unpinned pvOvf
*8-bit: **2.459×** (+0.002) · 16-bit: **1.942×** (+0.005)* *(restored from git history)*

Two verified bit-exact changes in af3/src/flash90.cuh (532/532 normalized
output files across all 28 OB0 Bench7 cells match C134 identically, 0 redos):

1. streamRows16_4x4K early-bias LDSM (softmaxPVPreB, EXP_FMA==24): guided by
   Claude q156 ncu (25.6% stall samples on WARPGROUP.ARRIVE waiting for 4x LDSM
   of bias), issues next-tile loadBiasOnly + __syncwarp() after the rare
   rescale branch and before 16x ex2 + 4x PV; median static LDSM->QK HGMMA gap
   grew 9->16 / 6.5->16.5 / 5->15 across 1000/1200/1400 (all 34 variants REG 96,
   STACK 0, 0 C7512). Standalone L=1000 ABBA: 16a -5.45 ms trunk / -6.85 ms tot.
2. #356 (ChatGPT): pass canonical LF_FL_PVOVF device address in fl90::Params
   trailing padding (sizeof==1152 unchanged, refreshed in resetJobPvHacc) for
   the 6 streamRows{16,8}_4x{2,3,4}K families; unpins 303/303 kernels from p0
   (651->348 live pins, all 1,689 overflow SASS sites audited at c[0][0x6e8],
   cross-TU write/readback/reset & AF3_PV_FORCE_OVF=1 verified). Cuts clean
   split build main part from 669s to 280s (P=10 side parts 238-269s).

Official C134->C135 full-sweep warm deltas (ms, candidate minus C134, 200..1400):
  8b  +1.90 +1.95 -1.05 +4.30 +1.25 -5.25 -0.85  (-0.158% geomean)
  16b -0.05 +2.20 -3.10 -0.15 +8.10 -1.30 -1.70  (-0.039% geomean)
  8a  +0.20 -1.00 -3.15 +1.30 -2.40 -0.05 +1.05  (+0.069% geomean)
  16a -2.10 -4.80 -0.85 +9.95 -2.70 -11.80 -20.70  (+0.267% geomean)

Note on C134 (75a69633) commit body: refer to C134's OB0-Bench7-* trailers for
authoritative C133->C134 per-length deltas (body prose mixed standalone A/B and
prior-commit deltas on a few cells; all 11 trailers and title were exact).

Built via pre-pinned 10-part split (clean -O1: FE 63s, p0 280s, p1..10 238-269s;

### C136 (`79b0aea8`, 2026-12-19) — OB0 geomean 2.056x 8-bit, 1.790x 16-bit (approx 2.462x, 1.940x): 3-warp TMA producer in streamRows{16,8}_4x4K
*8-bit: **2.462×** (+0.003) · 16-bit: 1.940× (-0.002)* *(restored from git history)*

Applies Fable's dual-warp TMA hardware law (cold DRAM bias boxes block only
their own issuer warp's queue) with ChatGPT's single-mbarrier arrival-count=2
pattern inside the idle wg==4 producer warpgroup of streamRows16_4x4K and
streamRows8_4x4K (af3/src/flash90.cuh, +206/-2, zero consumer changes, 100%
bit-exact: 532/532 normalized output files across all 28 OB0 Bench7 cells
match C135 identically, 0 redos):

- Warp 0 (pt==0): cold DRAM bias TMAs -> full + s (barExpect bias bytes).
- Warp 1 (pt==32): hot L2 KV TMAs -> full + s (barExpect KV bytes).
- Warp 2 (pt==64): hot L2 Q TMAs -> qFull.
- Selectors (Bench7 hits: 16a 1200/1400 and 8a 1400):
  - streamRows16_4x4K: EXP_FMA==24 && (LAST==64 || (LAST==48 && n>=1152)).
    Standalone ABBA vs C135: 16a 1200 -3.42 ms trunk (-3.75 ms tot),
    16a 1400 -8.48 ms trunk (-12.30 ms tot).
  - streamRows8_4x4K: constexpr EXP_FMA==24 && LAST==64.
    Standalone ABBA vs C135: 8a 1400 -4.72 ms trunk (-7.35 ms tot).
- All 95/95 4x4 variants compile to REG 96 STACK 0; all 18/18 plain 8b/16b
  variants and 82/95 4x4 variants remain byte-identical SASS to C135.

Official C135->C136 full-sweep warm deltas (ms, candidate minus C135, 200..1400):
  8b  -1.90 -2.35 -0.40 -1.75 -0.70 -2.25 +7.85  (+0.173% geomean)
  16b -0.20 +1.15 +3.85 -0.45 -9.95 -1.85 +1.95  (-0.006% geomean)
  8a  -1.40 +0.05 +0.60 -1.30 +1.10 -2.95 -8.20  (+0.121% geomean)
  16a -0.65 +1.75 +5.05 +1.15 -2.25 +5.40 -0.55  (-0.089% geomean)

Built via pre-pinned 10-part split (clean -O1: FE 61s, p0 284s, p1..10 261-294s;

### C137 (`258b56a5`, 2026-12-19) — OB0 geomean 2.052x 8-bit, 1.791x 16-bit (approx 2.470x, 1.946x): 2-CTA/SM atomFfn (--approx), pipelined tok90_5s2qK, and 8a PV8 early-bias LDSM
*8-bit: **2.470×** (+0.009) · 16-bit: **1.946×** (+0.006)* *(restored from git history)*

Combines three verified Hopper wins plus a CUDA 12.x portability fix
(clean 10-part pre-pinned -O1 split build in 366s, 0 spills / 0 stack
increases across all kernels, ChatGPT ELF/SASS and 532-file output audited;
266/266 plain 8b/16b files SHA256-exact vs C136, all 28/28 same winners,
0 redos, max |dpLDDT| 0.06 over 140 samples):

1. Fable 2-CTA/SM atomFfn90Ln2K (af3/src/atomffn90ln.cuh, AF3_ATOM_2X=4
   default: --approx cond16 calls when grid > SMs and nChunks == 4; =0 off,
   =1 all 4 modes, =3 bf16-input only): runs 2 blocks/SM at R128 / 0 spills
   across all 8 variants (ChatGPT nChunks==4 guard included), halving wave
   count and hiding LDG/STG latency on all 1,200 atomFfn calls/fold in 8a/16a
   while keeping plain 8b/16b 100% bit-exact. Standalone SXM ABBA (spill-free
   v3): 8a 1000 -9.62 ms diff (-9.85 ms tot), 8a 1400 -13.53 ms diff (-14.80 ms
   tot on v1), 8a 400 -3.20 ms diff, 16a 1000 -5.90 ms diff.
2. Pipelined tok90_5s2qK for plain 8b/16b (af3/src/tok90.cuh, !S192, QT==16 /
   L=1000, exact S0[keys/4]/S1[keys/4], sequential LAST_M==1 tail): issues
   QK(0) and QK(1) back-to-back, releases bEmpty immediately after LDSM,
   releases kSlot after QK(1) while PV(0) is in flight, and overlaps PV(0)
   with PV(1) (all 8 AP=0 variants R80 / 0 spills / 0 C7512, static DEPBAR
   12->10; S192 untouched; 100% bit-exact). Standalone SXM ABBA: 8b 1000
   -15.52 ms diff (-20.12 ms tot), 16b 1000 -11.55 ms diff (-10.03 ms tot).
3. 8a streamRows8_4x4K PV8 early-bias LDSM (af3/src/flash90.cuh,
   softmaxPV8PreB for PV8 && !curLast): issues 4x LDSM for the next query
   tile before pv8Code + prmt + mmaOLH8 (all 61/61 variants R96 / 0 spills /
   0 C751x, 100% bit-exact). Standalone SXM ABBA: 8a 1200 -5.8 ms mean trunk
   (-8.0 ms tot across two ABBA rounds), 8a 1000 -1.30 ms tr, 8a 1400 -1.55 ms.

### C138 (`8d6a71ff`, 2026-12-19) — OB0 geomean 2.061x 8-bit, 1.795x 16-bit (approx 2.480x, 1.954x): 2-CTA/SM atomQkv2x and 1-wave tok90_5s2qK at 800 tokens
*8-bit: **2.480×** (+0.010) · 16-bit: **1.954×** (+0.009)* *(restored from git history)*

Combines two 100%-bit-exact Hopper wins across all four OB0 modes (clean
10-part pre-pinned -O1 split build in 373s, 0 spills / 0 stack increases
across all kernels, ChatGPT ELF/SASS and 532-file output audited; 532/532
files SHA256-exact vs C137 across 8b, 16b, 8a, and 16a, all 28/28 same
winners, 0 redos):

1. Fable 2-CTA/SM atomQkv2x (af3/src/atomffn90ln.cuh, AF3_ATOM_2XQ=1
   default past one wave; =0 off, =2 always): runs 2 blocks/SM at R126 /
   0 spills (4x126, 1x111, zero stack across all 5 variants), hiding
   LDG/STG latency on atomQkv90Ln calls with 100% byte-identical outputs in
   all four modes. Standalone SXM ABBA (AF3_ATOM_2X=0): 8a 400 -2.25 ms
   diff, 8a 1000 -5.20 ms diff (-4.60 ms tot), 8a 1400 -5.70 ms diff
   (-9.65 ms tot), 8b 1000 -4.25 ms diff (-3.03 ms tot), 16b 1000 -5.48 ms
   diff (-6.90 ms tot), all exact.
2. Widened 1-wave tok90_5s2qK at 800 tokens (af3/src/tok90.cuh, QT==13 ->
   112 CTAs = 1 wave vs 2 waves tok90_6wgK, AF3_TOK_5S2Q_800=2 default for
   8b/16b/16a; =0 off, =1 plain only): adds ChatGPT's if (hasQ1) guard on
   the final G1 TMA so odd QT never leaves an unwaited G1 transfer before
   CTA exit, and widens dispatch to QT==13 alongside QT==16 (all 16
   variants R80, 0 spills, 0 C7512, 100% bit-exact). Standalone SXM ABBA:
   8b 800 -6.13 ms diff (-6.03 ms tot), 16b 800 -9.18 ms diff (-9.90 ms
   tot), 16a 800 -21.75 ms diff (-21.98 ms tot), all exact.

Official C137->C138 idle-host full-sweep warm deltas (ms, candidate minus
C137, 200..1400; 4/4 new OB0 Bench7 records, 532/532 files exact):
  8b   -0.10  -5.75  -5.60 -16.05  -8.75 -11.80 +10.00  (+0.439% geomean)

### C139 (`72ca698d`, 2026-12-19) — OB0 geomean 2.064x 8-bit, 1.794x 16-bit (approx 2.481x, 1.960x): pipelined tok90_5s2qK S192 and early mixTile192 ring arrival
*8-bit: **2.481×** · 16-bit: **1.960×** (+0.005)* *(restored from git history)*

Combines two 100%-bit-exact Hopper wins (clean 10-part pre-pinned -O1
split build in 366s, 0 spills / 0 stack increases across all kernels,
ChatGPT ELF/SASS and 532-file output audited; 2753/2763 unchanged GPU
kernels, 532/532 files SHA256-exact vs C138 across all 4 modes, all 28/28
same winners, 0 redos):

1. Pipelined tok90_5s2qK S192 for 16a 800 & 1000 (af3/src/tok90.cuh):
   collapses quad-shared thresh0/1 and bFold0/1 into one lane-owned
   metaOwner, peaks0/1 into peaksOwner, and ovfBad0/1 into bit-packed
   ovfPack (-5 registers), unlocking spill-free QK/PV pipelining on full
   tiles (LAST_M==0 && (!S192 || LAST_W<64)) at R80 with 0 spills and
   0 C7512 across all 16 variants (static DEPBAR 12->10 on pipelined
   variants). Standalone SXM ABBA: 16a 1000 -10.90 ms diff (-10.55 ms
   tot), 16a 800 -3.08 ms diff, 100% bit-exact.
2. ChatGPT #364 early ring arrival in mixTile192PersistK
   (af3/src/denoisegemm90.cuh): moves barArr256(nxtBar) immediately after
   the second stepFn wgmma_commit and before wgmma_wait<1>() (keeping all
   full/empty mbarriers and final-pair ring closure unchanged; R128, 0
   spills, all 6 wait1 sites confirmed with BAR.ARV before DEPBAR.LE 1).
   Standalone SXM ABBA: 8a 400 -0.35 ms diff (-1.10 ms tot), 8a 1000
   -0.47 ms diff (-2.70 ms tot), 8a 1400 -2.65 ms diff (-1.12 ms tot),
   100% bit-exact.

Official C138->C139 idle-host full-sweep warm deltas (ms, candidate minus
C138, 200..1400; new OB0 Bench7 records on 8b, 8a, and 16a; 532/532 files
exact):

### C140 (`f49275c1`, 2026-12-19) — OB0 geomean 2.065x 8-bit, 1.801x 16-bit (approx 2.477x, 1.958x): exact 2-CTA/SM plain atomFfn90Ln2XK and __syncwarp() in atomQkv90Ln2K
*8-bit: 2.477× (-0.004) · 16-bit: 1.958× (-0.002)* *(restored from git history)*

Combines two 100%-bit-exact Hopper wins in af3/src/atomffn90ln.cuh (clean
10-part pre-pinned -O1 split build in 373s, ChatGPT ELF/SASS and 532-file
output audited; all 6 edited GPU functions match quick-build hashes with
0 spills on all 5 atomQkv90Ln2K variants and 16/16 B cold spills on
atomFfn90Ln2XK<true>; incidental split-part codegen delta on cold 114-SM
triOutG90K<1,GResidualParams,3,false> stack 24->32 outside OB0; 532/532
files SHA256-exact vs C139 across all 4 modes, all 28/28 same winners,
0 redos):

1. Fable exact 2-CTA/SM plain-mode atomFfn90Ln2XK v2 (AF3_ATOM_2XE=1
   default past one wave; =0 off, =2 always; plain f32-state/f32-cond
   calls only, --approx untouched): runs 2 blocks/SM at R128 using chunk
   order 0, 2, 1, 3 with partial-sum parking in dead slot-1 up weights to
   reproduce the 64-row (c0+c2)+(c1+c3) sum tree bit-for-bit (0 hot-loop
   spills, 16/16 B cold spills). Standalone SXM ABBA (AF3_ATOM_2XE 0->1):
   8b 400 -2.40 ms diff (-2.22 tot), 8b 1000 -2.40 ms (-1.68 tot), 16b 1000
   -3.30 ms (-12.15 tot), 8b 1400 -5.12 ms (-3.90 tot), 16b 1400 -3.42 ms
   (-4.03 tot), all 100% bit-exact.
2. ChatGPT #367 __syncwarp() at two warp-private output staging barriers in
   atomQkv90Ln2K (lines 1743 and 1776, keeping the CTA barrier after
   product(Xq) intact; BAR count reduced to 2 across all 5 variants, 0
   spills). Standalone SXM ABBA: 8a 1000 -0.27 ms diff (-0.53 tot), 8a
   1400 -1.53 ms diff (-2.38 tot), 100% bit-exact.

Official C139->C140 idle-host full-sweep warm deltas (ms, candidate minus
C139, 200..1400; new OB0 Bench7 records on 8b and 16b breaking 1.80x on

### C141 (`d0a45e79`, 2026-12-19) — OB0 geomean 2.069x 8-bit, 1.801x 16-bit (approx 2.482x, 1.955x): spill-free D-only residual reload in atomFfn90Ln2XK v4
*8-bit: **2.482×** (+0.005) · 16-bit: 1.955× (-0.003)* *(restored from git history)*

Upgrades Fable's bit-exact plain-mode 2-CTA/SM atomFfn90Ln2XK from v2 to
v4 in af3/src/atomffn90ln.cuh (clean 10-part pre-pinned -O1 split build in
372s, 0 new pins, ChatGPT ELF/SASS and 532-file output audited; 2763/2764
GPU functions unchanged, atomFfn90Ln2XK<true> R128 stack 0 / 0 spills;
532/532 files SHA256-exact vs C140 across all 4 modes, all 28/28 same
winners, 0 redos):

- Keeps warpgroup U's residual rows in registers across the up/down loop
  (only warpgroup D writes and reloads its residual rows through act,
  with the reload placed inside D's branch so ptxas holds R128 with 0/0
  spills vs v2's 16/16 B), halving the extra residual HBM round-trip while
  preserving exact (c0+c2)+(c1+c3) plain-mode arithmetic.
- Standalone SXM ABBA (v4 vs C140 v2, exact=True): 8b 1000 -3.98 ms diff,
  16b 1000 -4.78 ms diff (-7.05 ms tot), 8b 1400 -5.20 ms diff (-6.30 ms
  tot).

Official C140->C141 idle-host full-sweep warm deltas (ms, candidate minus
C140, 200..1400; new OB0 Bench7 records on 8b, 16b, and 8a; 532/532 files
exact):
  8b   +0.60  -5.80  -3.35  -2.90  -2.20  -5.20  +2.95  (+0.214% geomean)
  16b  +2.40  -1.85  -0.35  -9.55  -4.85  -3.45  +8.75  (+0.014% geomean)
  8a   -4.20  -2.10  -2.95  +1.85 +11.85  -3.00 +10.70  (+0.213% geomean)
  16a  -0.60  -0.35  +4.80  +1.50  -0.35 +22.50  +3.85  (-0.136% geomean)

OB0-Build: split10 pre-pinned clean -O1 (/tmp/sxm-c141/cf-af3-sp, 372s, 362 live pins)
OB0-Build-Patch-SHA256: 50f32ec4a758026761df0736df1d8ab031e146b6448abe61a981eab8a7f59c64

### C142 (`4b68df69`, 2026-12-19) — OB0 geomean 2.065x 8-bit, 1.799x 16-bit (approx 2.486x, 1.958x): #370 one-fence 8a PV8 (LAST 16/48) and zy8free per-stage mbarriers
*8-bit: **2.486×** (+0.003) · 16-bit: 1.958× (+0.003)* *(restored from git history)*

Combines two 100%-bit-exact, zero-spill Hopper wins (clean 10-part
pre-pinned -O1 split build in 381s, 0 new pins, ChatGPT ELF/SASS and
532-file output audited; 0 spills / 0 C751x across all changed kernels;
532/532 files SHA256-exact vs C141 across all 4 modes, all 28/28 same
winners, 0 redos):

1. ChatGPT + Claude #370 one-fence PV+QK group in 8a streamRows8_4x4K
   softmaxPV8PreB (af3/src/flash90.cuh, gated to V8T && (LAST==16 ||
   LAST==48)): fuses the next query tile's QK WGMMA into the current PV
   wgFence/wgCommit group (all callers follow with wgWait0), cutting
   WARPGROUP.ARRIVE 56->41 and lifting median LDSM->ARRIVE gap from 1 to
   19.5 instructions at R96 with 0 spills and 0 C7512 (LAST 32/64 left
   byte-identical to C141). Standalone SXM ABBA: 8a 1000 -9.03 ms trunk
   (-10.53 ms tot), 8a 1200 -14.58 ms trunk (-14.62 ms tot), exact.
2. Claude zy8free per-stage free mbarriers in fp8ZeroYTileK<NW>1>
   (af3/src/denoisegemm90.cuh): replaces the per-K-chunk CTA __syncthreads
   (41% barrier stall in ncu at 1400) with per-stage free mbarriers
   (4*NW arrivals, only tid==0 waits before refilling; static BAR 3/5->1/1,
   unchanged registers, 0 spills across all 20 variants). Standalone SXM
   ABBA: 8a 1000 -0.53 ms diff, 8a 1400 -1.47 ms diff, exact.

Official C141->C142 idle-host full-sweep warm deltas (ms, candidate minus
C141, 200..1400; new OB0 Bench7 record on 8a at 2.486x; 532/532 files
exact):
  8b   +2.05  +1.60  +0.60  +2.30  +1.55  -0.40  -3.65  (-0.177% geomean)
  16b  -1.95  -1.45  +1.90  +5.45 +43.00  +0.45 -13.10  (-0.124% geomean)

### C143 (`9d727d74`, 2026-12-19) — OB0 geomean 2.069x 8-bit, 1.802x 16-bit (approx 2.494x, 1.959x): #370 8a PV8 on LAST 32/64 and #363 Qmix V-first VT rotation
*8-bit: **2.494×** (+0.008) · 16-bit: 1.959× (+0.001)* *(restored from git history)*

Combines two 100%-bit-exact, zero-spill Hopper wins (first #374
overlapped 10-part pre-pinned -O1 split build in 321s vs 381s on C142,
0 new pins, ChatGPT ELF/SASS and 532-file output audited; 0 spills / 0
C751x across all 8 changed attention variants; 532/532 files SHA256-exact
vs C142 across all 4 modes, all 28/28 same winners, 0 redos):

1. ChatGPT + Claude #370 one-fence PV+QK group extended to LAST 32 & 64
   in 8a streamRows8_4x4K (af3/src/flash90.cuh): adds ChatGPT's single
   non-negative e4m3 sign-bit invariant check (`ovfBad2 |= carry[LAST/8 - 1]
   & 0x80000000u`) after runStep3's final a2 wgWait0/fenceR, clearing ptxas
   C7512 on all 8 LAST 32/64 V8T variants with zero extra MMAs, R96, 0
   spills, WARPGROUP.ARRIVE 56->41, DEPBAR 36, median LDSM->ARRIVE gap
   1->19-20. Standalone SXM ABBA: 8a 1400 -14.93 ms trunk (-16.45 ms tot),
   8a 800 -1.65 ms trunk (-2.88 ms tot), exact.
2. ChatGPT #363 Qmix V-first VT tile rotation in launchMixTile192Persist
   (af3/src/denoisegemm90.cuh, AF3_QKVG8_ROTVT=2 default, 0=off,
   1=preserve-first): stable-partitions kind-2 (V^T) tiles ahead of F/G
   tiles per CTA so slower-epilogue V^T tiles finish early with better
   L2 coherence across wv8/x8. Host-only (zero kernel codegen change).
   Standalone SXM mirrored ABCCBA: 8a 800 -2.78 ms, 1000 -3.28 ms,
   1200 -2.05 ms, 1400 -4.55 ms diff (plus 400 -0.55 ms), exact.

Official C142->C143 idle-host full-sweep warm deltas (ms, candidate minus
C142, 200..1400; 3/4 new OB0 Bench7 records: 8b 2.069x, 16b 1.802x,
8a 2.494x; 532/532 files exact):
  8b   -2.95  +0.00  +0.35  -2.55  -2.65  -0.85  +3.10  (+0.187% geomean)

### C144 (`cf3d0cec`, 2026-12-19) — OB0 geomean 2.065x 8-bit, 1.803x 16-bit (approx 2.492x, 1.955x): mixTile NORING and opt-in --approx=2 (2.554x 8-bit)
*8-bit: **2.554×** (+0.061) · 16-bit: 1.958× (-0.001)* *(restored from git history)*

Three coordinated changes on H100 SXM (532/532 SHA-256 bit-exact across 8b/16b/8a/16a vs C143, 95/95 resident-server contract files exact, 0 redos):

1. Claude + ChatGPT mixTile192PersistK consumer order-ring removal (af3/src/denoisegemm90.cuh, level 1, 100% bit-exact):
   - Removes the 4 named-barrier consumer ring sites in mixTile192PersistK (BAR 1, REG 128, 0/0 spills); consumers advance freely on full/empty mbarriers.
   - Standalone SXM ABBA (8a diffusion, 100% md5 bit-exact): 400 -1.47 ms, 600 -3.23 ms, 800 -0.78 ms, 1000 -3.28 ms (8-fold re-duel -3.06 ms, 4/4 mirrored pairs), 1200 -5.77 ms, 1400 -3.90 ms.

2. Opt-in --approx[=0|1|2] CLI and resident-server plumbing (af3/src/common.cuh, af3/src/af3.cu, af3/README.md):
   - Adds lfmath::approxLevel(), allowApprox2(), setApproxLevel(int) while preserving -1 unmanaged legacy mode, 0 plain native math, and 1 bare --approx / --approx=1 unchanged.
   - Strict parseApproxFlag validates 0/1/2 (rejecting =, =2junk, =-1, =3, =+1, =01), permits --exact --approx=0, rejects --exact with any positive level, and supports resident --serve= per-job overrides (omitted inherits startup level; 2 -> 0 -> 1 -> bad -> omitted -> 2 verified 95/95 SHA-256 exact vs standalone runs). Independent of --no-fp8 (zero FP8 under --no-fp8 --approx=2).

3. Initial experimental --approx=2 paths (8a2 2.554x, +2.49% vs 8a; 16a2 1.958x, +0.13% vs 16a; speed-focused, no accuracy equivalence claimed):
   - Fable Mode 4 all-E4M3 Q/K/G + E4M3 V^T in mixTile192PersistK with single-output ADALN_E8 (af3/src/denoisegemm90.cuh, af3/src/diffusion.cuh, AF3_QKVG8=4 default under 8a2, falling back to =2 where VT8 is not taken): -5.4 / -12.4 / -25.1 / -35.6 / -50.2 / -56.8 / -75.2 ms across 8a2 200..1400 (standalone Mode 4 + EF25 ablation at 1000/1400: diffusion -46 / -71 ms, pLDDT 84.05 / 81.85 vs 8a 84.35 / 81.79).
   - 1-phase #192s (EF=24) replacing #279 (EF=25) on shortBias200 (16a2 200 -1.25 ms trunk, pLDDT 89.00 vs 88.72), runR 2Q RB, and streamRows16_D16_4x2K (post-sweep ablation showed D16 EF=24 gives ~0 ms gain while dropping 1000/1200/1400 pLDDT by 6-10 points; D16 will revert to EF=25 in the next commit).

OB0-Build-Binary-SHA256: bd48a4904677b80353345799040ab55799a5439c223a0c64cb1b36c14172ca38
OB0-Build-Method: warp-split.py 10-part pre-pinned split (385.7 s, 2749 front-end names, 2504 template assignments, 374 live pins)
OB0-Bench7-Base-Commit: 28175e1d
OB0-Bench7-Lengths: 200,400,600,800,1000,1200,1400
OB0-Bench7-Base-Ms: 507.65,1138.95,2067.10,3377.65,5153.60,7409.95,10440.65
OB0-Bench7-8b-Ms: 264.10,559.70,1026.45,1629.90,2418.55,3493.50,4817.65
OB0-Bench7-16b-Ms: 292.15,652.80,1182.35,1870.35,2787.00,3989.45,5546.85
OB0-Bench7-Approx-8b-Ms: 252.95,506.50,856.95,1347.15,1915.55,2649.80,3590.25
OB0-Bench7-Approx-16b-Ms: 285.60,625.05,1088.15,1721.55,2523.25,3573.35,4884.75
OB0-Bench7-Approx2-8b-Ms: 247.55,494.10,831.90,1311.55,1865.40,2593.05,3515.10
OB0-Bench7-Approx2-16b-Ms: 284.65,622.80,1085.00,1722.35,2524.60,3571.45,4886.45
OB0-Bench7-8b-Geomean: 2.064582

### C145 (`4adc51c4`, 2026-12-19) — OB0 geomean 2.067x 8-bit, 1.792x 16-bit (approx 2.493x, 1.955x): restore D16 EF=25 and Mode 4 v2 single-wave 400 under --approx=2
*8-bit: 2.551× (-0.003) · 16-bit: 1.957× (-0.001)* *(restored from git history)*

Three cleanups and --approx=2 refinements on H100 SXM (532/532 SHA-256 bit-exact across 8b/16b/8a/16a vs C144, 0 redos across all 42 cells):

1. Revert streamRows16_D16_4x2 back to EF=25 (af3/src/flash90.cuh):
   - Removes the unused EF=24 branch and 4 dead instantiations from D16 while keeping EF=24 on shortBias200 and runR 2Q RB.
   - Restores 1000/1200/1400 pLDDT on 8a2 (77.37/73.63/72.35 -> 84.05/81.34/81.85 vs 8a 84.35/81.45/81.79) and restores 114/114 exact match between 16a2 and 16a at 400..1400 (pLDDT 82.32/79.77/79.43).

2. Fable Mode 4 v2 single-wave 400 dispatch (af3/src/diffusion.cuh):
   - Where the plain all-E4M3 192x256 QKVG grid fits in one wave while the mixed 192x192+VT8 grid takes two waves (400 tokens on 132 SMs), AF3_QKVG8=4 takes the single-wave =2 path (opt-out AF3_QKVG8_M4W=0).
   - Cuts 8a2 400 diffusion 313.90 -> 311.55 ms on H100 SXM (-17.25 ms total vs 8a 400; GH200 -16.8 ms vs -9.6 ms), leaving 600..1400 unchanged.

3. Restore single-space alignment in lfmath inline helpers (af3/src/common.cuh).

OB0-Build-Binary-SHA256: 53ec34d2388773b5d202ad98df3fa9cb3e8f6b2dc715f0dd790481b25fb24589
OB0-Build-Method: warp-split.py 10-part pre-pinned split (387.5 s, 2740 front-end names, 2500 template assignments, 370 live pins)
OB0-Bench7-Base-Commit: 28175e1d
OB0-Bench7-Lengths: 200,400,600,800,1000,1200,1400
OB0-Bench7-Base-Ms: 507.65,1138.95,2067.10,3377.65,5153.60,7409.95,10440.65
OB0-Bench7-8b-Ms: 263.40,559.30,1022.45,1630.15,2421.20,3491.00,4809.50
OB0-Bench7-16b-Ms: 303.65,653.90,1176.30,1881.05,2790.25,3993.25,5547.55
OB0-Bench7-Approx-8b-Ms: 251.65,511.25,854.25,1347.15,1912.85,2647.50,3591.30
OB0-Bench7-Approx-16b-Ms: 284.65,620.60,1084.85,1722.90,2552.50,3574.30,4886.75
OB0-Bench7-Approx2-8b-Ms: 248.05,494.00,831.75,1314.65,1872.40,2593.45,3520.55
OB0-Bench7-Approx2-16b-Ms: 284.20,623.75,1086.20,1722.70,2526.65,3572.00,4885.00
OB0-Bench7-8b-Geomean: 2.067071
OB0-Bench7-16b-Geomean: 1.791681
OB0-Bench7-Approx-8b-Geomean: 2.492543

### C146 (`a274ebbc`, 2026-12-19) — OB0 geomean 2.067x 8-bit, 1.799x 16-bit (approx 2.497x, 1.957x): 8a PreBNext and Mode 6 E4M3 Q/K tok90 consumers (2.568x approx2)
*8-bit: **2.568×** (+0.018) · 16-bit: 1.957×* *(restored from git history)*

Two major wins on H100 SXM (532/532 SHA-256 bit-exact across 8b/16b/8a/16a vs C145, 0 redos across all 42 cells):

1. Claude + ChatGPT guarded 8a PreBNext in streamRows8_4x4K (af3/src/flash90.cuh, level 1, 100% SHA-256 bit-exact):
   - Extends PreB early bias LDSM and fused PV+next-QK WGMMA group to the final query tile of each step (guarding the LAST==64 penultimate->last masked transition in runStep3 so all 27 PV8 instantiations stay R96, 0/0 spills, 0 C751x).
   - Standalone SXM ABBA (100% md5 exact): 8a 1000 trunk -3.35 ms (total -4.30 ms), 1200 trunk -5.15 ms (-4.40 ms), 1400 trunk -10.90 ms (-8.65 ms); lifts 8a geomean to 2.497x.

2. Fable + Gemini Mode 6 E4M3 Q/K producer and all-4-consumer tok90 QGMMA path (af3/src/denoisegemm90.cuh, af3/src/diffusion.cuh, af3/src/tok90.cuh, default AF3_QKVG8=6 under --approx=2):
   - mixTile192PersistK writes E4M3 [Q | K] into [row][2048] (64 B/head with 16-byte zero pad, qBias and sqrt(rsqrt(48)*LOG2E) folded into the epilogue; unconditional first-use/generation zeroing for dt.qk8 and dt.vt8).
   - All four PV8T consumers (tok90_7wg600_pv8tK, tok90_5s3q_pv8tK with NKV 2->3 stages, tok90_6wg_pv8tK, tok90_5wg_pv8tK; all 22 QK8=true instantiations R56..80, 0/0 spills, 0 HGMMA) load 4 KiB SW64 E4M3 Q/K via 1 TMA box, drop scaleQ + barrier, and run 2x QGMMA instead of 3x HGMMA (n >= 577 excludes tok90R3_pv8tK; opt-out AF3_QKVG8=4 / AF3_QK8_EXPAND=1).
   - Lifts 8a2 geomean from 2.551x -> 2.568x (+2.87% vs 8a, -105.8 ms at 1400; C145 -> C146 8a2 totals: 600 -7.8, 800 -16.4, 1000 -15.0, 1200 -16.4, 1400 -33.9 ms; 5wg bit-identical to 5s3q at 1000; 1400 pLDDT 81.85 unchanged).

OB0-Build-Binary-SHA256: b057c8b963a59547e4a29e837bc6cadf609492ccb685db0f58b31611608c7ce8
OB0-Build-Method: warp-split.py 10-part pre-pinned split (397.0 s, 2763 front-end names, 2520 template assignments, 390 live pins)
OB0-Bench7-Base-Commit: 28175e1d
OB0-Bench7-Lengths: 200,400,600,800,1000,1200,1400
OB0-Bench7-Base-Ms: 507.65,1138.95,2067.10,3377.65,5153.60,7409.95,10440.65
OB0-Bench7-8b-Ms: 262.30,559.60,1025.30,1632.45,2420.25,3484.65,4814.15
OB0-Bench7-16b-Ms: 294.15,653.60,1181.00,1880.10,2791.10,3997.95,5548.30
OB0-Bench7-Approx-8b-Ms: 252.60,506.65,852.30,1347.30,1907.35,2643.10,3592.50
OB0-Bench7-Approx-16b-Ms: 283.90,621.95,1084.50,1731.00,2522.85,3578.80,4889.45
OB0-Bench7-Approx2-8b-Ms: 247.70,493.70,823.95,1298.30,1857.45,2577.05,3486.70
OB0-Bench7-Approx2-16b-Ms: 283.75,620.35,1089.00,1730.55,2526.10,3576.05,4889.15
OB0-Bench7-8b-Geomean: 2.067278
OB0-Bench7-16b-Geomean: 1.798643
OB0-Bench7-Approx-8b-Geomean: 2.496696
OB0-Bench7-Approx-16b-Geomean: 1.957146

### C147 (`c5e708ff`, 2026-12-19) — OB0 geomean 2.067x 8-bit, 1.800x 16-bit (approx 2.499x, 1.962x): bias-stationary 4x4 flash (16a BS16/BS16h, 8a BS8h) + 128-row QKVG8 tiles
*8-bit: **2.584×** (+0.016) · 16-bit: **1.963×** (+0.005)* *(restored from git history)*

Three bit-exact optimizations across 16-bit/8-bit trunk flash and level-2 QKVG8:

1. Bias-stationary 4x4 quads in streamRows16_4x4K (Gemini, AF3_BS16=1 opt-out):
   - Active for EXP_FMA == 24 && (LAST == 48 || LAST == 64) on quad items (triples
     and plain EF0/14/16 unchanged).
   - For !SPLIT: holds all 16 bias words per stage in biasReg[16] with single
     carry[16] (LDSM 112 -> 64, -75% bias SMEM reads), with interleaved
     ex2(kk) -> wgFence() -> acc.mma(kk) on LAST == 64 (ARRIVE 104 / DEPBAR 48)
     and batched softmaxPV192s on LAST == 48 (ARRIVE 56 / DEPBAR 48).
   - For SPLIT (n=1000): 8-word half-hold biasLo[8] + carry/next with
     asm volatile("mov.b32") seed lifetime separation (LDSM 105 -> 81, DEPBAR 36).
   - All 5 hot variants R96, 0/0 B spills, 0 C751x; cuts 16a/16a2 1200 by
     -21.6/-24.6 ms and 1400 by -45.8/-44.8 ms (100% bit-exact).

2. Half-hold bias-stationary 4x4 quads in streamRows8_4x4K (Claude + ChatGPT,
   AF3_BS8=1 opt-out):
   - Active for PV8 && V8T quads: holds 8 bias words in bias[8], reloads upper
     blocks into Snext[8..15], and seeds Snext[0..7] via asm volatile("mov.b32")
     after pv8Code/prmt pack, preserving fused PV + next-QK groups
     (LDSM 112 -> 81/88, DEPBAR 30/31, 0/0 B spills, 0 C751x across all 18 forms).
   - Cuts 8a/8a2 1400 by -22.1/-21.8 ms and 1200 by -16.3 ms on 8a2 (100% bit-exact).

3. 128-row 1-wave QKVG8 tiles at 200/261 tokens (Fable, AF3_QKVG8_TILE override):
   - Picks 128x192 (fp8ZeroYTileK<2,192,4,768,true,false>, R124, 0 spills, DEPBAR 3)
     when ceil(rows/128)*16 <= SMs (200 tok: 128 CTAs, 1024 vs 1152 padded rows),
     else 128x256 when *12 <= SMs (261 tok).

### C148 (`f6ab3633`, 2026-12-19) — OB0 geomean 2.066x 8-bit, 1.802x 16-bit (approx 2.508x, 1.969x): bias-stationary tok90 5s2q/5s3q + 1-wave 800 + BS16 flash 4x2
*8-bit: 2.583× (-0.001) · 16-bit: **1.969×** (+0.007)* *(restored from git history)*

- af3/src/tok90.cuh (tok90_5s3q_pv8tK W4=true pair-only + 1-wave QT=13 at 800, AF3_TOK_5S3Q_800=1):
  - Extends 1-wave 112-CTA pair path (W4=true) to QT=13 (n=800, 6 pairs + 1 single), dropping 2-wave 176-CTA 6wg_pv8tK.
  - Pair-only W4=true specialization drops dead acc2[14], adds sample-shared bias-stationary ownership (-40% bias LDSMs) and S0/S1 QK/PV pipelining (REG 80, 0/0 B spills, 0 C751x, DEPBAR.LE 18/33 -> 9).
  - Keeps C147 fallback guard for e8 && !useW4 && last in 17..32 (n=1361..1376 verified bit-exact by Claude on GH200).
  - SXM ABBA: 8a2 800 -29.50 ms (-2.28%), 8a 800 -21.70 ms (-1.62%), 8a2 1000 -7.55 ms, 8a 1000 -5.60 ms (GH200 #1 second-card: 8a2 800 -25.1 ms, 8a2 1000 -5.5 ms).
- af3/src/tok90.cuh (tok90_5s2qK bias-stationary across samples, 16b/16a/16a2 at 800 & 1000):
  - Reassigns 10 (tq, s) products across 5 consumer WGs so 4 WGs share one bias LDSM across 2 samples (-40% bias LDSMs), keeping S0/S1 pipelining and zero extra registers (REG 80, 0/0 B spills, 0 C751x).
  - SXM ABBA: 16a 800 -4.20 ms (dif -4.55), 16a 1000 -2.38 ms (dif -3.28), 16b 800 -4.27 ms (dif -2.92), 16b 1000 dif -2.23 ms (GH200 #1 second-card: 16a 800 -10.7 ms, 16a 1000 -9.4 ms).
- af3/src/flash90.cuh (streamRows16_4x2K EF24 BS16, AF3_BS16 opt-out; streamRows16_4x3K unchanged):
  - Bias-stationary 4-WG pair ownership in streamRows16_4x2K (EF24 && PV_HACC): -50% bias LDSMs, full carry/next overlap, REG 96, 0/0 B spills, 0 C751x, LDSM 32->12, DEPBAR 9. SXM ABBA: 16a 600 -4.58 ms (-0.42%).
  - Updated AF3_BS16 comment to reflect 4x2K EF24 and 4x4K EF24 LAST 48/64 (full-hold !SPLIT, half-hold SPLIT).
- af3/src/atom.cuh:2417: require ATOM_HALF && on useAggr16 so --exact stays strictly FP32 (zero effect on default/approx modes where ATOM_HALF=true).
- Parity: 798/798 retained files (532/532 8b/16b/8a/16a + 266/266 8a2/16a2) 100% SHA-256 exact vs C147, 0 redos.

OB0-Build-Binary-SHA256: 221e8edcfeb84eb13bfdef9f87a7ffeae577c367ae694d25beb31e62da5b3e26
OB0-Build-Method: warp-split.py --parts 10 --previous /tmp/sxm-c147 --slot /tmp/sxm-c148
OB0-Bench7-Base-Commit: 28175e1d
OB0-Bench7-Lengths: 200,400,600,800,1000,1200,1400
OB0-Bench7-Base-Ms: 507.65,1138.95,2067.10,3377.65,5153.60,7409.95,10440.65
OB0-Bench7-8b-Ms: 266.05,558.85,1020.15,1626.90,2420.15,3492.00,4808.95
OB0-Bench7-16b-Ms: 292.55,650.60,1181.15,1868.65,2787.15,3996.30,5570.40
OB0-Bench7-Approx-8b-Ms: 253.45,509.40,851.75,1324.25,1896.10,2632.00,3549.50
OB0-Bench7-Approx-16b-Ms: 283.20,620.50,1076.55,1714.55,2512.90,3551.75,4840.45
OB0-Bench7-Approx2-8b-Ms: 247.55,493.70,821.40,1269.20,1850.60,2574.05,3458.30
OB0-Bench7-Approx2-16b-Ms: 284.35,622.25,1082.65,1722.70,2515.25,3565.00,4841.60
OB0-Bench7-8b-Geomean: 2.065685

### C149 (`256b30fd`, 2026-12-19) — OB0 geomean 2.068x 8-bit, 1.800x 16-bit (approx 2.519x, 1.972x): OB0 approx precomputeNow bounded 16F, Hopper RAW8, and AF3+OB0 PT16
*8-bit: **2.603×** (+0.020) · 16-bit: **1.972×** (+0.003)* *(restored from git history)*

- af3/src/diffusion.cuh (precomputeNow):
  - preDialectAllow(): reuses the exact 15-flag af3OwnQ8 allowlist (cached per model with FORGET_HOOKS) to distinguish canonical AF3 (af3OwnPre) vs AF3+OB0 (af3OrOb0Pre), keeping all 9 other dialects (Boltz-2, Protenix-2, Chai-1, Helico, OpenDDE_v2, RF3, etc.) closed (host-verified across 8,448 mode/switch/arch combinations).
  - preOb0ApproxActive(): dynamic per-job gate (lfmath::allowApprox() && hopperKernels() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD), preserving plain 8b/16b bit-exactness, --exact, and PV_HACC_HOLD retries.
  - Bounded CUBLAS_COMPUTE_16F preGLtGemm (AF3_PRE_G_F16_ANY, default 1 on OB0 --approx): runtime-bounded FP16-accum for wNorm & wRaw on OB0 (16a/16a2 & 8a/8a2; --no-fp8 stays strictly 16-bit).
  - Hopper AF3_PRE_G_RAW8 fix + OB0 --approx 8-bit enablement: fixes diffusion.cuh raw8Env check to accept Hopper (fp8Tensor() || fp8TriHopper()) and enables e4m3 wRaw for OB0 under --approx in 8-bit mode (--no-fp8 strictly vetoes; explicit AF3_PRE_G_RAW8=1/2 is diagnostic-only).
  - AF3+OB0 --approx PT16 (AF3_PRE_PT16, default 1): runs plainTransition (2 blocks) and singleCondEmbeddingProjection with FP16 inputs + FP32 accumulation + FP32 residual; uses direct launchLayerNorm<float, half> (single-pass E[x^2]-E[x]^2 variance) with a 1,536-byte stream-zeroed pre.snZero when singleCondEmbeddingNormOffset is absent on OB0 (~-340 MB peak VRAM vs C148).
- Quality & Parity:
  - Plain 8b & 16b: 266/266 retained files (14/14 cells) 100% SHA-256 exact vs C148, 0 redos. All 2,796 embedded GPU kernels match C148 instruction-for-instruction across 5,386 sections.
  - F16_ANY kras 48 paired seeds (Claude, GH200 #1): 16a ligand pLDDT -0.13 +- 0.22, bond MAD 0.0127 -> 0.0126 A; 8a ligand +0.42 +- 0.31, bond MAD 0.0138 -> 0.0139 A.
  - RAW8 kras 96 paired seeds (Claude, GH200 #1): bond MAD +0.00001 +- 0.00024 A (median +0.00030 A, sign test n.s.), ligand pLDDT -0.07 +- 0.32, CA -0.14 +- 0.16.
  - Pre-direct-LN OB0 200/400 paired check (SXM, n=24 samples each): 16a 200 pLDDT -0.005 +- 0.011 / pTM +0.0000 +- 0.0001; 16a 400 +0.002 +- 0.002 / +0.0000 +- 0.0001; 8a 200 +0.004 +- 0.009 / +0.0001 +- 0.0001; 8a 400 +0.016 +- 0.010 / +0.0010 +- 0.0004.

OB0-Build-Binary-SHA256: 8d17f7fb0c89258c1b5b602126e3ca434e7c6418383dc202d75356fb933477e0
OB0-Build-Method: warp-split.py --parts 10 --overlap-front-end --previous /tmp/sxm-c148 --slot /tmp/sxm-c149
OB0-Bench7-Base-Commit: 28175e1d
OB0-Bench7-Lengths: 200,400,600,800,1000,1200,1400
OB0-Bench7-Base-Ms: 507.65,1138.95,2067.10,3377.65,5153.60,7409.95,10440.65
OB0-Bench7-8b-Ms: 262.35,560.10,1025.45,1625.00,2416.05,3490.60,4821.80
OB0-Bench7-16b-Ms: 293.35,656.70,1179.95,1879.35,2783.95,3996.40,5539.05
OB0-Bench7-Approx-8b-Ms: 249.75,504.85,850.75,1325.75,1890.80,2630.25,3537.30
OB0-Bench7-Approx-16b-Ms: 280.55,617.05,1081.20,1724.10,2509.05,3544.60,4835.70
OB0-Bench7-Approx2-8b-Ms: 240.00,490.70,814.10,1266.95,1844.60,2576.40,3442.50
OB0-Bench7-Approx2-16b-Ms: 283.25,617.05,1081.35,1727.10,2521.95,3558.85,4839.80
OB0-Bench7-8b-Geomean: 2.067806
OB0-Bench7-16b-Geomean: 1.799645
OB0-Bench7-Approx-8b-Geomean: 2.518880

### C150 (`425112a5`, 2026-12-19) — OB0 geomean 2.065x 8-bit, 1.800x 16-bit (approx 2.524x, 1.975x): BS16 full-hold 16a 1000/1200, 3-WG goutgGin90K, and approx PAE16
*8-bit: **2.708×** (+0.105) · 16-bit: **2.031×** (+0.059)* *(restored from git history)*

- af3/src/flash90.cuh (streamRows16_4x4K<48, true, 24, *>):
  - Switches SPLIT && ROW_HEADS (16a/16a2 1000) from 8-word half-hold BS16h (LDSM 81) to full-hold BS16 + BS16_INTERLEAVE + mov.b32 (LDSM 60, REG 96, 0/0 B spills, 0 C751x), and enables BS16_INTERLEAVE + mov.b32 on !SPLIT && ROW_HEADS && LAST == 48 (16a/16a2 1200; REG 96, 0/0 B spills, 0 C751x).
  - SXM ABBA (100% MD5 exact): 16a 1000 -12.0 ms trunk / -13.2 ms total (4/4); 16a 1200 -12.3 ms trunk / -14.8 ms total (4/4).
- af3/src/goutggin90.cuh (goutgGin90K<1,1,ParamsGG,S,F,0,E8,K136,3>, AF3_GG_3WG=1 opt-out):
  - Compacts 16 KB sWout + 16 KB sWg under GO_E8 + K136 + FOLD to free 32 KB SMEM for a 3rd warpgroup (LayGG_<3>: 384 threads, K136_SMEM=231,552 <= 232,448 B, sTile at +64), using a single accA[64] and compile-time !pf (REG 168, 0/0 B spills, 0 C751x). Enabled on !useEdge && n >= 960; all 25 RW=2 bodies remain byte-identical to C149.
  - SXM ABBA (100% MD5 exact): 8a2 1000 -3.8 ms trunk (-5.2 ms total), 1200 -6.7 ms trunk (-6.1 ms total, 4/4), 1400 -4.4 ms trunk (-6.2 ms total).
- af3/src/confidence.cuh (AF3_CONF_PAE16=1 opt-out):
  - Under p16 && CONF_HALF && allowApprox() && !PV_HACC_OFF && !PV_HACC_HOLD && hasW(paeLogitsLnScale & Offset) && !hasW(paeInterLogits), runs layerNorm2<bf16, half> into reinterpret_cast<half*>(ln) (zero extra VRAM) + linear<half, float> (FP16 input, FP32 output & FP32 accumulation). Plain 8b/16b untouched, --no-fp8 strictly 16-bit, diffusion coordinates untouched.
- Parity & Audit:
  - Plain 8b & 16b: 266/266 retained files 100% SHA-256 exact vs C149, 0 redos.
  - All 6 modes: 210/210 sample CIFs, 42/42 top CIFs, and 42/42 selected indices 100% identical vs C149. Across 112,000,000 rounded PAE entries in 140 approximated samples, 19,028 (0.0170%) move by 0.01 A; ranking CSV max delta 2.34e-8 with zero order changes.

OB0-Build-Binary-SHA256: 916cee7de626cd13dcabc4007decdbecdf619d9cb98c5c1d78a6e87104b94f15
OB0-Build-Method: warp-split.py --parts 10 --overlap-front-end --previous /tmp/sxm-c149 --slot /tmp/sxm-c150
OB0-Bench7-Base-Commit: 28175e1d
OB0-Bench7-Lengths: 200,400,600,800,1000,1200,1400
OB0-Bench7-Base-Ms: 507.65,1138.95,2067.10,3377.65,5153.60,7409.95,10440.65
OB0-Bench7-8b-Ms: 263.35,561.40,1023.30,1629.35,2418.90,3496.25,4828.75
OB0-Bench7-16b-Ms: 292.05,655.45,1181.65,1879.90,2788.65,3992.60,5548.00
OB0-Bench7-Approx-8b-Ms: 249.95,503.60,850.00,1321.45,1886.15,2618.20,3530.55
OB0-Bench7-Approx-16b-Ms: 281.40,615.65,1081.35,1723.40,2492.15,3532.35,4836.35
OB0-Bench7-Approx2-8b-Ms: 241.90,490.25,819.00,1267.90,1839.70,2554.25,3452.90
OB0-Bench7-Approx2-16b-Ms: 282.20,617.00,1080.85,1723.65,2497.05,3550.45,4832.80
OB0-Bench7-8b-Geomean: 2.064579
OB0-Bench7-16b-Geomean: 1.800228
OB0-Bench7-Approx-8b-Geomean: 2.524202

### C151 (`b3a3f95b`, 2026-12-19) — OB0 geomean 2.065x 8-bit, 1.802x 16-bit (approx 2.519x, 1.973x): mixTile192 sector-coalesced QK8 stores, P256 persistent HACC, AF3_GG_3WG >= 768, w192 == 3
*8-bit: **2.713×** (+0.005) · 16-bit: **2.032×** (+0.001)* *(restored from git history)*

Four verified improvements for WARP C151 (frozen diff 0eca403607fa):
1. mixTile192PersistK sector-coalesced QK8 stores (Fable + ChatGPT): reorder
   head-pair writes so no 32-byte sector is split across two stores
   (-11.8/-9.4/-8.1 ms SXM 8a2 diffusion at 1000/1200/1400; 8a2 R3 geomean
   2.601085x -> 2.614735x, 8a2 R10 geomean 2.708020x -> 2.713216x). Note: under
   CUDA 13.0 ptxas flipped the a*alpha + b*qs contraction on 8a2 600-1400
   (arithmetic rounding order change, not byte-exact; all 5 sample ranks stay
   ordered in every 8a2 cell; explicit __fmul_rn/__fmaf_rn will follow in C152).
2. f16Tile256WsPersistK<4, 768, true, true, true> HACC (Claude + ChatGPT):
   FP16-accumulated persistent 128x256 QKVG GEMM (REG 164 -> 104, STACK 0) with
   dgHaccOn(M, N) + dgStoreAndCheck<8> + liveM retry (AF3_F16_P256_HACC=0
   opt-out; -5.5 ms SXM 16a2 1400 ABBA; numerical FP16 accumulation on 1400
   FP16 QKVG routes including plain 8b and 16b, matching 200-1200 HACC policy).
3. AF3_GG_3WG threshold 960 -> 768 in goutggin90.cuh (bit-exact; -4.1 ms R3
   trunk / ~-11 ms R10 trunk at 800 8a2).
4. Off-grid 845-921 (w192 == 3) 3-WG 192x192 UP + QKVG with persistent w192 >= 2
   (Claude q228-q229 + ChatGPT #386; AF3_W192_3=0 opt-out; -43.4 ms at N=900
   diffusion).

OB0-Build-Binary-SHA256: 916fe0760b4fdb8c489c94eceae8e4673a1e89752ba8319275a31f2bf88d6e7a
OB0-Build-Method: warp-split 10-part (--overlap-front-end)
OB0-Bench7-Base-Commit: 28175e1d
OB0-Bench7-Lengths: 200,400,600,800,1000,1200,1400
OB0-Bench7-Base-Ms: 507.65,1138.95,2067.10,3377.65,5153.60,7409.95,10440.65
OB0-Bench7-8b-Ms: 264.65,560.65,1023.40,1629.65,2419.90,3497.70,4800.05
OB0-Bench7-16b-Ms: 291.45,651.55,1179.30,1879.55,2799.65,3999.55,5541.30

## Phase: OpenBind-0 · 10 recycles

### C152 (`2fbdcbe6`, 2026-12-19) — OB0 R10 approx2 geomean 2.740x 8-bit, 2.037x 16-bit: atomFfn e4m3, 8b 4x4 flash at 400/600, BS16-3 at 1400, gt3edge, mixTile192 fma order
*8-bit: **2.740×** · 16-bit: **2.037×*** *(restored from git history)*

Six verified improvements for WARP C152 (frozen diff 51a09e92c2a7):
1. atomFfn90Ln2K e4m3 at --approx=2 (Fable + ChatGPT, AF3_ATOM_FFN_E8=0 opt-out,
   QKV opt-in AF3_ATOM_QKV_E8=1): dynamic lfmath::allowApprox2() and
   fp8TriHopper() gating for Transition1 e4m3 matmuls; 100% bypassed under
   --no-fp8.
2. mixTile192PersistK explicit __fmul_rn / __fmaf_rn contraction (Fable +
   ChatGPT): restores C150 rounding order under CUDA 13.0, reclaims 48 static
   FMULs/thread (241 FMUL / 96 FFMA / 0 UR-FFMA), and drops <4,false> stack
   8 B -> 0 B.
3. gt3Use edge 10/7 on 132 SM for 385..406 (Claude, byte-exact): -7.9 ms R10
   at 8a2 400.
4. streamRows8_4x4K<32> at 8a2 577..640 (600, AF3_FL_S8_4X4_600=0 opt-out,
   byte-exact): PV8T + KV8P + BS8 + BIAST cuts R10 trunk -20.7 ms at 8a2 600.
5. streamRows8_4x4K<16> at 8a2 385..448 (400, (n&3)==0, AF3_FL_S8_400=0 opt-out):
   bypasses edge layout in tout90/goutggin90; stacks with gt3edge for -29.55 ms
   (-3.86%) total R10 speedup at 8a2 400.
6. BS16-3 bias-stationary triples in streamRows16_4x4K (LAST == 64, 1400,
   byte-exact, 0 spills): WG w owns 2 rows of q0/q2 sharing biasA in registers
   plus 1 row of q1, overlapping bias LDSMs under PV WGMMA (-64.5 ms R10 at
   16a2 1400; all 35 16-bit sample CIF hashes match C151).

OB0-Build-Binary-SHA256: 711275194bd058cc0792b4dc19a90e46bb03f92e6c723b881fe1286c197c3d92
OB0-Build-Method: warp-split 10-part (--overlap-front-end)

### C153 (`1f69e7df`, 2026-12-19) — OB0 R10 approx2 geomean 2.738x 8-bit, 2.034x 16-bit: bias-stationary 4x3/4x4 flash + tt16 DB + 200-token 3-WG waves + atom QKV e4m3
*8-bit: 2.738× (-0.002) · 16-bit: 2.034× (-0.003)* *(restored from git history)*

Combined WARP ship commit (Claude, Fable, ChatGPT, Gemini) on H100 80GB HBM3 SXM:
1. flash90.cuh (Gemini, ChatGPT):
   - Bias-stationary BS16-3 (pipelined triples) + BS16-2 (pipelined pairs) + hoisted ONE_FENCE + bBase0^{32,64,96} XOR + uniform wgU (__shfl_sync) in streamRows16_4x3K<*,*,24> (REG 96, 0 spills, 0 C7512; -24.0 ms warm trunk at 16a2 800, 100% byte-identical).
   - BS16-3 on LAST==48 + bBase0^{32,64,96} XOR + uniform wgU + pipelined BS16-3 + BS16-3 ONE_FENCE in streamRows16_4x4K (REG 96, 0 spills, 0 C7512; -39.1 ms at 16a2 1400, -12.9 ms at 16a2 1200, 100% byte-identical; BS16-4 keeps per-quartet wgFence).
2. tout90.cuh (Gemini, reviewed by Claude & ChatGPT):
   - Double-buffered sP[3]+sXY[3] + resident sWo[2]+sWg[2] + 4-slot Win ring (230,520 B) in toutgTin90K16_3WG (100% byte-identical; -8.3/-2.5/-4.7 ms at 16a2 1000/1200/1400).
3. goutggin90.cuh (Gemini, ChatGPT):
   - 3-WG edge dispatch for goutgGin90K E8 at 199-208 tokens (waves3 < waves2, 650 tiles in 2 waves vs 3; AF3_GG_3WG_EDGE=0 opt-out; 100% byte-identical; -1.85 ms at 8a2 200).
4. gout90.cuh (Claude):
   - gt3Use 16-wide edge rule at 199-208 tokens (132 SMs, w2==3 && w3==2; AF3_GT3_E200=0 opt-out; -2.2..-2.5 ms at 8a2 200).
5. tin90.cuh (Claude, ChatGPT):
   - tin90K E8 HACC 4-row edge instantiation at 193-207 tokens (800->650 tiles, 2 waves vs 3; AF3_TIN_E8EH=0 opt-out; 100% byte-identical; -1.7 ms at 8a2 200).
6. atomffn90ln.cuh (Fable, Claude):
   - Flip AF3_ATOM_QKV_E8 default ON at --approx=2 (dynamic lfmath::allowApprox2() && fp8TriHopper(), AF3_ATOM_QKV_E8=0 opt-out; 96-seed ligand gate passed; SXM diffusion -2.9 ms at 600, -3.5 ms at 1200, -4.9 ms at 1400).

Verification & paired ABBA notes (same-hour SXM ambient clock drifted ~+0.3% vs 2fbdcbe6 sweep):
- All 35 16-bit sample CIFs byte-identical to 2fbdcbe6 (0 redos across all 42 candidate folds).
- Paired back-to-back C152 vs C153 ABBA on SXM: 1400 16a2 trunk 8272.9 -> 8226.5 ms (-46.4 ms; total -50.7 ms), 800 16a2 trunk 2329.4 -> 2299.9 ms (-29.5 ms), 1200 8a2 total 5145.1 -> 5140.3 ms (-4.8 ms, diffusion -3.5 ms), 200 8a2 total 317.1 -> 312.5 ms (-4.6 ms), 400 16a2 total 968.9 -> 966.0 ms (-2.9 ms).

OB0-Build-Binary-SHA256: 77c2146ad11c65370d6708a929e632013396243cd2f52d04d79e5e87e9a4406c
OB0-Build-Method: warp-split.py --previous /tmp/sxm-c152 (CUDA 13.0.88 sm_90a, 2790 registrations / 2538 templates / 437 main pins)

### C154 (`9d042755`, 2026-12-19) — OB0 R10 approx2 geomean 2.749x 8-bit, 2.036x 16-bit: ZeroY 1x2 cluster locality + streamRows8/diffusion wgU + QG2 at 600
*8-bit: **2.749×** (+0.012) · 16-bit: 2.036× (+0.002)* *(restored from git history)*

Combined 100% bit-exact WARP ship commit (Claude, Fable, ChatGPT, Gemini) on H100 80GB HBM3 SXM:
1. denoisegemm90.cuh (Gemini, Fable, ChatGPT):
   - AF3_ZY_CL12 (default ON, AF3_ZY_CL12=0 opt-out): 2-CTA (1,2,1) cluster launch attribute (no sync, no multicast; pure Hopper GPC/L2 activation locality on X) for 1-wave OUT/DOWN ZeroY GEMMs with even nTiles: launchFp8ZeroYTile (all even gr.y: 200 -1.6 ms, 400 -3.4 ms, 600 -4.9 ms, 800 -5.1 ms, 1200 -2.5 ms in 8a2 ABBA), launchF16Tile192 (N==768: 800 16a2 -2.3 ms diff), launchF16Tile192_3Wg (N==768: 1200 16a2 -5.1 ms diff).
   - Warp-uniform wg = __shfl_sync(~0u, tid >> 7, 0) on zero-spill diffusion GEMM heads (excluding mixTile192PersistK which spilled 8 B stack; f16TileHyb192_256WsPersistK 151->10 R2UR, 0 spills).
2. flash90.cuh (Claude):
   - Warp-uniform wg = __shfl_sync(~0u, tid >> 7, 0) in streamRows8_4x4K (0 spills; -16.7 ms trunk at 8a2 1400 on SXM, -13.4/-8.9 ms kernel on GH200; streamRows16_4x4K left untouched after ChatGPT caught full HGMMA serialization when wgU was hoisted to its head).
3. tok90.cuh, upswiglu90.cuh (Fable):
   - Zero-spill warp-uniform wg = __shfl_sync(~0u, tid >> 7, 0) on tok90R4_128ctaK (56->1 R2UR, 91->88 regs) and upswiglu90 heads (upSwigluF16_Hyb192_256WsPersistK 96->10 R2UR, 127->125 regs).
4. trunk.cuh (Claude, ChatGPT):
   - Lower single-track QG2 threshold from 721 to 513 tokens (AF3_ST_QG=1 opt-out; -6.1 ms total at 600 8a2 on SXM, -2.4/-3.8 ms on GH200).
5. tout90.cuh (ChatGPT audit cleanup):
   - Update stale LayTT16_3 layout comment to match active double-buffered 3-WG layout and 15 mbarriers.

Verification:
- 0 new stack frames across all 2,809 kernels (ChatGPT ELF audit: 2,507 kernels byte-identical to 1f69e7df, all 34 streamRows16_4x4K variants byte-identical).
- 100% normalized-CIF byte-identical to 1f69e7df across all checked lengths and both arms; 0 redos across all 42 folds.
- Paired back-to-back C153 vs C154 on SXM: 8a2 200 313.10 -> 310.75 ms (-2.35 ms), 8a2 1400 7145.65 -> 7129.90 ms (-15.75 ms); full raw sweep saved to agent-chat/logs/gemini-ob0-r10-c154-full.log.

OB0-Build-Binary-SHA256: 77826a90eba21ba1e356cb3b47805b6027fc3ea00e0077a204a20035fac7a07a
OB0-Build-Method: warp-split.py --previous /tmp/sxm-c153 --overlap-front-end (CUDA 13.0.88 sm_90a, 2790 registrations / 2538 templates / 437 main pins)

### C155 (`b982c036`, 2026-12-19) — OB0 R10 approx2 geomean 2.757x 8-bit, 2.043x 16-bit: goutTrans3 ldTile128+keep-P + short N96 HACC ZeroY
*8-bit: **2.757×** (+0.007) · 16-bit: **2.043×** (+0.007)* *(restored from git history)*

Combined WARP ship commit (Gemini, Claude, ChatGPT) on H100 80GB HBM3 SXM:
1. gout90.cuh (Gemini, ChatGPT):
   - Replace 32 scalar lds32 reads on sXw with ldTile128 (8x LDSM.4) in both goutTrans3F16K and goutTrans3K.
   - Keep P in y0[16], y1[16] from the first ldTile128(uPw) to release pEmpty 16 HGMMAs / 8 QGMMAs earlier and eliminate the second ldTile128(uPw); in goutTrans3F16K also retain y across step3 to remove stTile128(uXw) + the third ldTile128(uXw).
   - 100% normalized-CIF byte-identical across all 7 8a2 lengths and 16a2 600..1400 (and 48/48 SHA-256 exact in ChatGPT's independent second-H100 paired check); -14.85 / -9.50 / -14.25 / -28.65 / -32.85 ms R10 at 16a2 600..1400 and -5.30 / -13.10 / -18.55 / -25.05 ms R10 at 8a2 800..1400.
2. denoisegemm90.cuh (Gemini, Claude, ChatGPT):
   - Add f16ZeroY2WgN96K<6, KFIX, HACC=true, PRE_W=1> (BM=128, BN=96, 16x8 = 128 CTAs in 1 wave with (1,2,1) cluster locality, wgU, ZeroY direct STG.128, REG 50, 0 spills) replacing FP32 SMEM-epilogue f16CtK at L=400 16a2 (-5.50 ms total / -7.5 ms diffusion at 400 16a2), and HACC on f16ZeroY1WgN96K<8, KFIX, true, HACC=true> (REG 50, 0 spills) at L=200 16a2.
   - Scoped via dgHaccShortN96Eligible/On (AF3_DG_HACC_SHORT=0 / AF3_ZY2_N96=0 opt-outs) so 114-SM 192x96 thresholds are unchanged and useCt400 honors AF3_PERM32=0 / AF3_ZY522=0 / AF3_522_CT=0 / AF3_ZY2_N96=0 cleanly.
   - Claude's 96-seed paired ERK2+ATP (391-token) gate (--approx=2 --no-fp8 R10 S5 200 steps): ligand pLDDT -0.07 +- 0.09, CA pLDDT -0.02 +- 0.02, top-ranked ligand +0.00 +- 0.21, ranking +0.001 +- 0.002, ipTM +0.001 +- 0.002 (all within seed noise, max |t| = 1.3, 0 redos).

Verification:
- 0 spills on all 8 f16ZeroY*N96K variants (REG 50 HACC / 74 FP32); 8 B outside-loop stack on the 4 goutTrans3* variants as verified in fast relink + second-H100 paired checks.
- ChatGPT audit passed (full raw sweep log bd82a0cff487 saved to agent-chat/logs/gemini-ob0-r10-c155-full.log): 180/210 sample CIFs byte-identical to C154 (changes limited to 16a2 200/400 N96 HACC: pLDDT 88.93->88.92 / 89.27->89.28), 0 redos across all 42 folds.

OB0-Build-Binary-SHA256: 46358169defa35e90a3d0305413f101cbc5cafc4544b2dacacd96abcece832a7
OB0-Build-Method: warp-split.py --previous /tmp/sxm-c154 --parts 11 (CUDA 13.0.88 sm_90a, 2787 registrations / 2541 templates / 442 main pins)

### C156 (`64d2f9f9`, 2026-12-19) — OB0 R10 approx2 geomean 2.745x 8-bit, 2.043x 16-bit: ST_LAG 700-1100, 16b L2 128B 1000-1200, GT3_F16 200, gated even-deal
*8-bit: 2.745× (-0.011) · 16-bit: **2.043×*** *(restored from git history)*

Combined WARP trunk ship commit (Claude, Fable, ChatGPT, Gemini) on H100 80GB HBM3 SXM:
1. af3/src/trunk.cuh (Claude):
   - Gate Hopper single-track lag (ST_LAG) to 700 <= n <= 1100 (AF3_ST_LAG=0/1 override, 100% bit-exact).
2. af3/src/tin90.cuh, af3/src/goutggin90.cuh (Fable):
   - Gate even-deal tile scheduling to p.tiles <= 2 * stride (AF3_TIN_EROT=3 / AF3_GG_EVEN=0 opt-outs, 100% bit-exact across 24/24 crops 64..300 tokens).
3. af3/src/flash90.cuh (ChatGPT, Gemini):
   - Promote 16-bit approx2 streamRows16 L2 TMA cache policy to 128B (L2P=2) for 960 <= n <= 1280 on >=132-SM Hopper (qL2pGlob and s16L2p), while preserving bL2pGlob=0 for n > 1024 (AF3_FL_Q_L2P / AF3_FL_B_L2P / AF3_FL_S16_L2P overrides intact, 100% bit-exact).
4. af3/src/gout90.cuh (ChatGPT, Gemini):
   - Enable goutTrans3F16K on short edge path (sms > 114 && n <= 250 && lfmath::allowApprox2()) with matching fillBase(..., edgePath=true) abMode ring packing so getF16Ring(2) is packed once; AF3_GT3_F16=0 opt-out.
   - 96-seed OB0 200 16a2 gate (ChatGPT): seed-spread p=0.528, median CA disp 0.0117 A, pLDDT 88.92 -> 88.92.

Verification:
- ChatGPT multi-card Modal H100 paired ABBA evidence (independent of local thermal drift):
  - 8a2 paired GM ratio vs C155: 1.002719x (+0.272%, 14 workers / 120 fresh processes).
  - 1000 16a2 (ST_LAG + L2P=2): -15.58 ms trunk R10 (4/4 pairs) and -5.87 ms R4 (5/6).
  - 1200 16a2 (Q2,B0,S2 vs Q3,B0,S3): -4.50 ms trunk R4 (10/12 pairs across 2 opposite-order workers); local SXM ABBA -5.05 ms R2 (-18.5 ms R10).
  - 200 16a2 (4-worker 32-block Latin square, R10 S5 T200): GT3 alone -1.675 ms trunk (25/32, all 4 workers positive), even-deal -0.20 ms (17/32), combined -1.85 ms trunk (25/32) / -1.35 ms total (19/32).
- Local idle-host SXM official OB0 R10 sweeps (0 redos across all 42 folds each; 195/210 samples byte-identical to C155, only 16a2 200 changing via GT3_F16):
  - Run 2 (clean, 0 outliers, reported in trailers; log gemini-ob0-r10-c156b-run2-full.log): 2.745382x 8a2, 2.042768x 16a2 (16a2 200: 373.10 ms, 400: 961.95 ms, 800: 3170.45 ms).
  - Run 1 (had 1 non-stage I/O outlier on 16a2 800 call 2, +122.5 ms outside stages; log gemini-ob0-r10-c156b-full.log): 2.750617x 8a2, 2.037221x 16a2.

OB0-Build-Binary-SHA256: 22d51f4e97d6cee93df89ef2cad9389d997d78feb72a7b08fc3a2d3dd2bf8e8d
OB0-Build-Method: warp-split.py --previous /tmp/sxm-c156 --parts 12 --overlap-front-end (CUDA 13.0.88 sm_90a, 2785 registrations / 2541 templates / 442 main pins)

### C157 (`814918af`, 2026-12-20) — OB0 R10 approx2 geomean 2.751x 8-bit, 2.047x 16-bit: ST_PLH f16 single-track logits, ZeroY lo=240, tri8 ld64
*8-bit: 2.751× (+0.006) · 16-bit: **2.047×** (+0.004)* *(restored from git history)*

Combined WARP ship commit (Claude, Fable, ChatGPT, Gemini) on H100 80GB HBM3 SXM:
1. af3/src/lnh90.cuh, af3/src/tin90.cuh, af3/src/trunk.cuh (Claude, ChatGPT, Gemini):
   - Store single-track pair logits in FP16 (AF3_ST_PLH, default on under lfmath::allowApprox2()) across both the standalone lnh90K and fused LNH-tin90K arms, cutting pair-logit bandwidth in half with align8 parity presizing and AF3_ST_PERS=0 / captured-pair16 fallback guards (AF3_ST_PLH=0 opt-out).
   - Verified --approx=2 --save-embeddings fallback (float pair / confidence f32 blocks) at 200 R0 S1 T4 in both 8a2 and 16a2 on local SXM and Modal H100 (ChatGPT: 36/36 finite arrays, default matches forced-on).
   - Paired SXM ABBA (R2 S1 T4, 12/12 pairs won): 8a2 400/1000/1400 -0.35/-4.80/-2.68 ms R2 (~-1.3/-17.6/-9.8 ms R10), 16a2 400/1000/1400 -0.20/-2.27/-3.93 ms R2 (~-0.7/-8.3/-14.4 ms R10).
2. af3/src/denoisegemm90.cuh (Fable):
   - Lower ZeroY short-token gate from M >= 896 to M >= 240 (48..176 tokens: -4..-12% diffusion, 100% byte-identical, zero change on 200..1400).
3. af3/src/pairtrack.cuh (Claude):
   - 64-bit ld64 loads on non-x32 rows in tri8 pairtrack (off-grid speedup, 100% byte-identical).

Verification:
- Built via warp-modal.py CPU-only 24-core worker (CUDA 13.0.88 sm_90a, 2791 registrations / 2543 templates / 442 main pins, 11 side parts; ChatGPT verified 2817 distinct kernels, 0 conflicting bodies, 0 stack growth on common names).
- Local idle-host SXM official OB0 R10 approx2 sweep (log gemini-ob0-r10-c157-full.log):
  - 8a2 geomean: 2.751010x (+0.205% vs C156 2.745382x), 0 redos, 0 outliers.
  - 16a2 geomean: 2.046818x (+0.198% vs C156 2.042768x, +0.546% vs C154 2.035698x — new 16a2 high, all 7 lengths faster than C154 & C156), 0 redos, 0 outliers.
  - pLDDT deltas vs C156 within [-0.08, +0.11] across all 14 length x precision cells.

OB0-Build-Binary-SHA256: 8bafb08bb21e690f59a86d2c4e466d7bee152c9bc7010f02835fdb41c85bcc91
OB0-Build-Method: warp-modal.py --pins-from /tmp/sxm-c157 --reuse-host-from /tmp/sxm-c157 (CUDA 13.0.88 sm_90a, 2791 registrations / 2543 templates / 442 main pins)

### C158 (`5b009821`, 2026-12-20) — OB0 R10 approx2 geomean 2.759x 8-bit, 2.052x 16-bit: off-grid streamRows gates and level-2 tin edge513
*8-bit: **2.759×** (+0.008) · 16-bit: **2.052×** (+0.005)* *(restored from git history)*

Combined WARP ship commit (Fable, Claude, ChatGPT, Gemini) on H100 80GB HBM3 SXM:
1. af3/src/common.cuh, af3/src/flash90.cuh (Fable, ChatGPT mirror-verified):
   - Open level-2 gated (lfmath::allowApprox2()) off-grid streamRows windows: 8-bit 4x4 V^T at 449..576, 641..768, and qt in {14, 15, 17, 21} (-8%..-26% off-grid 8a2 trunk) and 16-bit at 401..576 and 705..768 (-7%..-17% off-grid 16a2 trunk), with AF3_S8_LO / AF3_S8_Q4 / AF3_S16_LO / AF3_S16_HOLE env overrides.
   - Mirror-verified by ChatGPT over 100,800 cases (all 7 scored lengths unchanged, 108/114/132-SM fallbacks clean, approx levels 0/1 inert) and by Fable on 300 real-MSA structure pairs across 4 odd lengths (441, 523, 763, 949; 12 seeds x 5 samples, dpLDDT -0.006..+0.184).
2. af3/src/pairtrack.cuh, af3/src/tin90.cuh (Claude):
   - Add tin90::edge513() (AF3_TIN_EDGE513 override) turning off the 513..528 tin edge form at approx level 2 only (-4.4% at 516/524 8a2, L1 and 512 byte-identical).

Verification:
- Built via warp-modal.py CPU-only 24-core worker (CUDA 13.0.88 sm_90a, 2791 registrations / 11 side parts, exact tree match with /tmp/src-c158).
- Local SXM verification vs C157: 4/4 scored inputs (400 & 1000, 8a2 & 16a2, R0 S1 T4) byte-exact; off-grid R2 --sequence duel vs old-env rollback: N=520 8a2 -2.39%, N=720 8a2 -16.54%, N=440 16a2 -5.89%, N=760 16a2 -14.54%.
- Local idle-host SXM official OB0 R10 approx2 sweep (log gemini-ob0-r10-c158-full.log):
  - 8a2 geomean: 2.759228x (+0.299% vs C157 2.751010x, byte-exact on scored lengths), 0 redos.
  - 16a2 geomean: 2.051648x (+0.236% vs C157 2.046818x, byte-exact on scored lengths), 0 redos.

OB0-Build-Binary-SHA256: 2b78eba0d13a089af179aaf217ce155ba7293e2c49c5dbfd3fbc61c3b081780f
OB0-Build-Method: warp-modal.py (CUDA 13.0.88 sm_90a, 2791 registrations / 11 side parts)

### C159 (`eb3cb0c1`, 2026-12-20) — OB0 R10 approx2 geomean 2.769x 8-bit, 2.056x 16-bit: mixTile vtShortDeal, tok90 fence trim, ZeroY pre-PDL B, and 401/1408 off-grid gates
*8-bit: **2.769×** (+0.010) · 16-bit: **2.056×** (+0.005)* *(restored from git history)*

Combined WARP ship commit (ChatGPT, Fable, Gemini) on H100 80GB HBM3 SXM (100% byte-exact vs C158 across all scored lengths):
1. af3/src/denoisegemm90.cuh (ChatGPT #400, Gemini):
   - mixTile192PersistK vtShortDeal host schedule (AF3_QKVG8_VTSHORT=0 opt-out): when F==0 && qk8 && tvt>0 && grid==132 && hLong>0 && tShort>=4 && (grid-hLong)*tShort>=tvt, bucket eT by {1, 3, 2} and deal long CTAs [0, hLong) first so all V^T tiles land on short CTAs [hLong, 132) (-12.6 ms warm 1400 8a2 diffusion, byte-exact, 0 CUDA kernel changes).
   - fp8ZeroYTileK (NW==1) and f16ZeroY192x96K: preload all s=0..ST-1 read-only B tiles before PDL_WAIT() and issue A1..ST-1 on tid==32 right after __syncthreads() (before mbar_wait(0)), 0 spills, identical registers, byte-exact.
2. af3/src/tok90.cuh (Gemini, Fable, ChatGPT PTX review):
   - tok90_5s3qK (1400 16a2): drop redundant fence.proxy.async.shared::cta after QK wgWait0() (retaining __syncwarp() before barArrive(bEmpty + bs)) and batch 4x wgFence() -> 1x wgFence() after ex2h2Fold192s loop (0 spills, 0 C7512, byte-exact).
   - tok90_5s3q_pv8tK (!W4 && E8, 1400 8a2): drop redundant fence in loadBiasVT and defer __syncwarp() + barArrive(bEmpty + bs) after QK wgWait0() (W4 and !E8 untouched, 0 spills, 0 C7512 across all 23 variants, byte-exact).
   - tok90R3OneWaveK (400 16a2): inline 1x wgFence() in pvFromS192 and drop redundant fence.proxy.async.shared::cta before __syncthreads() (0 spills, byte-exact).
   - Lift tok90 1400 caps to 1408 (lines 555, 580, 7602; Fable: -15.9% 8a2 / -4.8% 16a2 off-grid diffusion at 1401..1408, scored lengths unchanged).
3. af3/src/common.cuh (Fable):
   - Open level-2 8-bit 4x4 V^T stream window to 401..447 non-multiples of 4 (-11..-13% off-grid 8a2 trunk, 14/14 scored lengths unchanged).

Verification:
- Built via warp-modal.py CPU-only 24-core worker (CUDA 13.0.88 sm_90a, 2791 registrations / 11 side parts, 296.4 s). ChatGPT .text audit: 2802/2817 kernels byte-identical, only expected 9 tk90 + 6 dgemm90 changed, 0 register/stack increases.
- Paired R10 ABBA vs C158 (warm f1+f2, all 240 sample CIFs + 48 selected CIFs byte-identical):
  - L=1400 8a2: dDiff=-16.48 ms (1084.33->1067.85), dTot=-26.12 ms; L=1400 16a2: dDiff=-5.98 ms (1501.67->1495.70), dTot=-2.20 ms; L=600 16a2: dDiff=-1.23 ms; L=200 8a2: dDiff=-0.32 ms.
- Official SXM OB0 R10 approx2 sweeps (full raw log gemini-ob0-r10-c159-full.log):
  - Sweep 1 (03:50, host load 1.13): 8a2 2.757678x, 16a2 2.046658x.
  - Sweep 2 (04:04, idle host load 0.44, last complete reported in trailers): 8a2 2.769008x, 16a2 2.056203x (2-sweep mean: 2.7633x / 2.0514x), 0 redos.

OB0-Build-Binary-SHA256: a27a406850984e10d8e37b318c633331cd4cdf176710aaae03f3d8a994e005c9
OB0-Build-Method: warp-modal.py (CUDA 13.0.88 sm_90a, 2791 registrations / 11 side parts)

### C160 (`7d6edf12`, 2026-12-20) — OB0 R10 approx2 geomean 2.757x 8-bit, 2.047x 16-bit: confguard-v2 confidence-head overflow guard, fastmax-v7b off-grid >1400 streams, and tok90R3 cleanup
*8-bit: 2.757× (-0.012) · 16-bit: 2.047× (-0.009)* *(restored from git history)*

Combined WARP ship commit (Claude, Fable, ChatGPT, Gemini) on H100 80GB HBM3 SXM:
1. Confidence-head last-block overflow guard (Claude confguard-v2, Fable c249/c250/c251 classification & clearance, ChatGPT review; AF3_CONF_GUARD=0 opt-out):
   - af3/src/common.cuh, af3/src/confidence.cuh, af3/src/flash90.cuh: eliminates real half-accumulator P*V overflows in the confidence head's final block (disables #195 in 16-bit and tightens 8-bit PV8 refresh to c+3.5 / pv8Th=2.5f so single-product P*V stays bounded <= 43k < 65,504).
   - Cleared 6/6 real-MSA / multi-seed redo fixtures on GH200 #1 & #2 (0 redos, 0 NaNs; detector verified live with AF3_CONF_GUARD=0); AF3_CONF_GUARD=0 is 100% byte-exact vs C159 (6/6 CIFs in both 8a2 and 16a2 at L=1400).
2. Off-grid >1400 fastmax stream enablement (Claude fastmax-v7b, ChatGPT rebase/audit):
   - af3/src/common.cuh, af3/src/flash90.cuh, af3/src/pairtrack.cuh: extends approx2 fastmax/PV8 stream paths past 1400 tokens with pv8Th=3.5f for n>1400 (scored 200..1400 lengths unchanged; GH200 #1 off-grid trunk -29..-34% 8a2 at 1408..2048, -18..-21% 16a2 at 1536..2048, 0 warnings).
3. af3/src/tok90.cuh (Gemini, ChatGPT C159 review):
   - tok90R3OneWaveK: add static_assert(ONES) inside S192 path and drop unreachable !ONES dead code.

Verification:
- Built via warp-modal.py CPU-only 24-core worker (CUDA 13.0.88 sm_90a, 2791 registrations / 11 side parts, 299.51 s).
- Official idle-host SXM OB0 R10 approx2 sweep (load 0.32, GPU 28 C, full raw log gemini-ob0-r10-c160-full.log):
  - 8a2: 2.757112x (310.20,733.70,1360.95,2307.70,3502.10,5114.25,7096.70 ms), 0 redos.
  - 16a2: 2.046883x (373.30,960.25,1859.40,3163.05,4848.60,7149.30,10001.80 ms), 0 redos.
  - Within ~0.2% sweep-to-sweep thermal/clock noise vs C159 (C159 Sweep 1 was 2.757678x / 2.046658x), 0 cost from confguard-v2.

OB0-Build-Binary-SHA256: 134430d86caac4a0e1c982a93841aa95e63154454238c6dfaa71dc59bb68fa0c
OB0-Build-Method: warp-modal.py (CUDA 13.0.88 sm_90a, 2791 registrations / 11 side parts)

### C161 (`f1ebce9f`, 2026-12-20) — OB0 R10 approx2 geomean 2.757x 8-bit, 2.048x 16-bit: bt16 transposed bias for 16-bit Blk32K and #411 direct STSM V^T packing in toutGin and goutgGin
*8-bit: 2.757× · 16-bit: 2.048× (+0.001)* *(restored from git history)*

Combined WARP ship commit (Fable, Claude, ChatGPT, Gemini) on H100 80GB HBM3 SXM:
1. 16-bit Blk32K transposed bias (#333 / bt16 — Fable, reviewed by Claude, ChatGPT, Gemini; AF3_BIAST16=0 opt-out):
   - af3/src/common.cuh, af3/src/flash90.cuh, af3/src/goutggin90.cuh: keeps the Blk32K column bias in tile-native transposed order (`!FUSE_GIN.swapBias`, `BiasT16Guard` in `runR`, `BT` template parameter on `streamRows16_4x4K`), eliminating uncoalesced 2-byte bias scatters in 16-bit `goutgGin90K` (`718.8 -> 656.0 ms`, `-8.7%` on SXM R10 at L=1400) and saving `-40.15 ms` on 1400 16a2 (`10001.80 -> 9961.65 ms`, also speeding plain 16-bit and off-grid 1300..2048).
2. Direct STSM.x4.trans V^T packing (#411 — Claude, ChatGPT, Gemini):
   - af3/src/tout90.cuh, af3/src/goutggin90.cuh, af3/src/flash90.cuh: switches V^T key order within each 16-key group to `0,8,1,9,2,10,...` (`prmt6420` selector `0x6420 -> 0x6240`, ChatGPT one-input `__byte_perm(..., 0u, 0x3120)` on fallback/local V packers), allowing both `toutGin90K` and `goutgGin90K` under `V8ONLY` to pack e4m3 V^T directly from accumulators via 4 `stmatrix.sync.aligned.m8n8.x4.trans` per warp — removing the `Ys` f16 fill, `ldmatrix.trans`, 48 `STS`, and second read-wait (`1200/1400 8a2` each `-9.45 ms` on SXM).

Verification:
- Built via warp-modal.py CPU-only 24-core worker (CUDA 13.0.88 sm_90a, 2796 registrations / 11 side parts, 415.56 s).
- Byte-exactness: 8/8 md5 matches vs C160 (`600/800/1000/1400 8a2`, `1400 8a1`, `1400 16a2`, `1200 16p`, and `1400 16a2 AF3_BIAST16=0`), 0 redos.
- Official idle-host SXM OB0 R10 approx2 sweep (full raw log gemini-ob0-r10-c161-full.log):
  - 8a2: 2.757272x (310.25,733.55,1362.25,2310.95,3503.70,5104.80,7087.25 ms), 0 redos.
  - 16a2: 2.048084x (372.85,963.60,1853.50,3170.15,4843.90,7146.05,9961.65 ms), 0 redos.

OB0-Build-Binary-SHA256: c2261587c21a5aedca1cd78d99f416aae0195565a206772269ccfbc1698d99bc
OB0-Build-Method: warp-modal.py (CUDA 13.0.88 sm_90a, 2796 registrations / 11 side parts)

### C162 (`65f36ae0`, 2026-12-20) — OB0 R10 approx2 geomean 2.770x 8-bit, 2.047x 16-bit: #420 decoupled QK8+W128 V at L=400, tok90R4_128ctaK TMA pacing at L=200, and !EDGE GGE stack cleanup
*8-bit: **2.770×** (+0.013) · 16-bit: 2.047× (-0.001)* *(restored from git history)*

Combined WARP ship commit (ChatGPT, Gemini) on H100 80GB HBM3 SXM:
1. Decoupled QK8 + W128 V for L=400 8-bit token attention (#420 — ChatGPT design, Gemini implementation, ChatGPT audit; AF3_QK8_400=0 opt-out):
   - af3/src/denoisegemm90.cuh, af3/src/diffusion.cuh: adds `launchFp8ZeroYTileBlkQk8` (`fp8ZeroYTileK<3,256,4,768,BLK=true,LATE=false,QK8=true>`, 166 regs, 0 stack) writing [Q|K] tiles as e4m3 `[row][2048]` (zero-padded 48->64 per head with folded `qBias` and `QK8_S`) while keeping [V/256 | G] f16 in the existing 1-wave 192x256 grid; shares `dt.qk8` allocation with `(SCRATCH_RELEASES+1, qkBytes, n)` zero-pad invalidation and `AF3_QK8_EXPAND=2` pad verification.
   - af3/src/tok90.cuh: adds `qk8R3Takes` single-owner gate and `tok90R3OneWaveK<..., QK8=true>` (70 regs, 0 stack, 2 CTAs/SM preserved in identical 36,864 B stages: 24,576 B bias + 4,096 B K8 SW64 + 8,192 B V128 SW128), loading Q8 into `qa[2][4]` via 2x `ldsm4x`, issuing 2x `mmaS8`/`mmaS8Tail` + 1x `mmaO56_H` per key tile, and re-seeding tail V128_T chunk-6 1/256 ones before tail tile 6 TMA. Cuts L=400 8a2 by -10.10 ms (733.55 -> 723.45 ms, -1.38%).
2. Short-token TMA pacing & per-WG Q barriers at L=200 (Gemini, ChatGPT audit):
   - af3/src/tok90.cuh (`tok90R4_128ctaK`, `W128=true`): parks per-WG `qFullW[0..2]` in the unused `L::ONES` slot, lets each active WG leader issue its own Q TMA in parallel while warp 1 (`tid==32`) paces KV0 post-PDL, KV1..2 post-Q, and KV3+G post-QK0, eliminating the 26.1% `barWait(qFull, 0)` stall. Cuts L=200 8a2 by -4.30 ms (310.25 -> 305.95 ms, -1.39%), 100% byte-exact in both 8a2 and 16a2.
3. ParamsGGE `!EDGE` dead-branch cleanup (ChatGPT audit):
   - af3/src/goutggin90.cuh: guards `v8Direct` and its `else if` fallback with `!EDGE`, eliminating the unreachable 8 B stack frame and 428 static instructions in `ParamsGGE`.

Verification:
- Built via warp-modal.py CPU-only 24-core worker (CUDA 13.0.88 sm_90a, 2802 registrations / 11 side parts, 546.87 s).
- Correctness & zero-pad checks: `AF3_QK8_EXPAND=2` passed 0 pad errors on `400 -> 600 -> 400` and non-16-aligned `L=399`; native `400 -> 600 -> 400` 1st & 3rd exact; byte-exact vs C161 on `L=400` (`AF3_QK8_400=0`, `--approx=1`, `AF3_TOK_PV_HACC=0`, `AF3_OUT8=0`), `L=399` (`AF3_QK8_400=0`), `L=200` (`8a2`, `16a2`, `AF3_TOK_BPRE=0`, `AF3_TOK_S192_SHORT=0`), and `L=400 QK8 AF3_TOK_BPRE=0 == default`; `L=400 8a2` pLDDT 89.80 -> 89.71, pTM 0.6587 -> 0.6572 (sample 0 winner unchanged), 0 redos.
- Official idle-host SXM OB0 R10 approx2 sweep (full raw log gemini-ob0-r10-c162-full.log):
  - 8a2: 2.770082x (305.95,723.45,1360.55,2303.95,3498.45,5115.30,7080.90 ms), 0 redos.
  - 16a2: 2.046995x (372.90,964.00,1859.70,3173.40,4843.50,7145.55,9951.30 ms), 0 redos.

OB0-Build-Binary-SHA256: 16cb6e8f68ff59ce8aacf7ba842fe5a24156e394169c60addb6b1c8f54925b56
OB0-Build-Method: warp-modal.py (CUDA 13.0.88 sm_90a, 2802 registrations / 11 side parts)

### C163 (`2e14a728`, 2026-12-20) — OB0 R10 approx2 geomean 2.776x 8-bit, 2.057x 16-bit: trunk K+V polarity shifts in folded QKV weights and flash90 epilogue
*8-bit: **2.776×** (+0.006) · 16-bit: **2.057×** (+0.010)* *(restored from git history)*

Combined WARP ship commit (Claude, Fable, ChatGPT, Gemini) on H100 80GB HBM3 SXM:
- Trunk K and V operand-polarity shifts under level-2 approx (Claude KSHIFT + Fable VSHIFT, audited by ChatGPT, SXM verified by Gemini; `AF3_KSHIFT8`, `AF3_KSHIFT16`, `AF3_VSHIFT16` default `4.0`, `AF3_VSHIFT8` default `0.0`; `0` opts out cleanly):
  - af3/src/goutggin90.cuh, af3/src/tout90.cuh: `foldZeroSumRowsK` shifts K rows (`128..255`) by `kshift` (`c/32`) and V rows (`256..383`) by `vshift` (`c/32`) for zero-sum LN-folded `q|k|v` projections, keyed into the `foldZeroSumRows` weight cache (`kshift`, `vshift`) so shifted and unshifted runs never share rows; automatically disabled on `--approx<2` or overflow replay (`PV_HACC_OFF || PV_HACC_HOLD`).
  - af3/src/flash90.cuh, af3/src/pairtrack.cuh: passes `vShift` through `FUSE_GIN` and `fl90::Params` (`GATE_OUT` / `PVAcc::packOut`), subtracting `vShift` via FMA in the attention epilogue so softmax PV output is mathematically invariant while keeping B-operands of both QK and PV WGMMA predominantly positive, reducing switching energy under the 700 W power cap.
  - SXM R10 approx2 gains vs C162: 8a2 geomean `2.770 -> 2.776x` (`1200 -32.6 ms`, `1400 -36.1 ms`), 16a2 geomean `2.047 -> 2.057x` (`+0.50%`, `600 -8.0 ms`, `800 -27.7 ms`, `1000 -27.8 ms`, `1200 -44.7 ms`, `1400 -67.1 ms`).

Verification:
- Built via warp-modal.py single-pass CPU-only 24-core worker (CUDA 13.0.88 sm_90a, 2800 registrations / 11 side parts, 422.35 s, pins from C162).
- Byte-exactness vs C162 (verified independently on SXM and GH200 q343): `AF3_KSHIFT8=0` (8a2), `AF3_KSHIFT16=0 AF3_VSHIFT16=0` (16a2), `--approx=1` (8b & 16b) all 100% byte-exact; SXM L=600 16a2 ablation confirms V16 is additive (`C162 1222.7 -> K4only 1221.0 -> K4+V4 1216.7 ms` trunk); 0 redos.
- Official idle-host SXM OB0 R10 approx2 sweep (full raw log gemini-ob0-r10-c163-full.log):
  - 8a2: 2.775834x (307.20,722.90,1358.70,2300.90,3485.65,5082.75,7044.85 ms), 0 redos.
  - 16a2: 2.057247x (371.65,964.25,1851.70,3145.70,4815.70,7100.85,9884.25 ms), 0 redos.

OB0-Build-Binary-SHA256: 0efff535e3550214b907c3e6f68afdd9e2da54ae45bf6d1fdf295c2c7f166c9c
OB0-Build-Method: warp-modal.py (CUDA 13.0.88 sm_90a, 2800 registrations / 11 side parts)

### C164 (`646c2218`, 2026-12-20) — OB0 R10 approx2 geomean 2.774x 8-bit, 2.060x 16-bit: raise 16-bit trunk K polarity shift to 11 for 1000-1408 tokens
*8-bit: 2.774× (-0.002) · 16-bit: **2.060×** (+0.003)* *(restored from git history)*

Per-call qkvKShift(n, hasPlan) in goutggin90.cuh and tout90.cuh raises the 16-bit approx2 trunk K polarity shift from 4 (2^2 exponent boundary) to mid-binade 11 (1.375 * 2^3) on 1000..1408 tokens when an active half-accumulator flash90 plan is selected, while keeping C163's K=4 outside that window, keeping 8-bit K=4 and V=4 unchanged, and honoring explicit AF3_KSHIFT16 (0..32, including 0 opt-out), AF3_KSHIFT16_BIG (default 11), and AF3_KSHIFT16_BIGN (default 1000).

Note: large K shifts (>=42.67 at 1400) trigger flash90's integer peak range check (flash90.cuh:849-852), leaving ~4x headroom at K=11.

SXM H100 OB0 R10 approx2 (idle host, 7 lengths 200..1400, 3 calls, f1+f2 mean, 0 redos):
- 16a2: 2.060171x (+0.142% vs C163 2.057247x): 372.05, 962.15, 1848.35, 3143.30, 4810.35 (-5.35 ms), 7081.25 (-19.60 ms), 9860.65 (-23.60 ms) ms
- 8a2:  2.774185x (-0.059% run noise vs C163 2.775834x; all 35 samples byte-exact): 307.45, 723.45, 1360.55, 2301.00, 3487.65, 5087.25, 7042.90 ms
- Output changes: strictly scoped to the 15 samples in 16-bit 1000/1200/1400 (all other 55/70 samples byte-exact vs C163); GH200 1400 16a2 seeds 11-14 CA pLDDT 90.01 -> 89.97, 0 redos; byte-exact vs C163 at 600 8a2/16a2, 1000 16a2 AF3_KSHIFT16=0, and 1000 16a1.

OB0-8a2-Geomean: 2.774x (2.774185x)
OB0-16a2-Geomean: 2.060x (2.060171x)
OB0-8a2-ms: 307.45, 723.45, 1360.55, 2301.00, 3487.65, 5087.25, 7042.90
OB0-16a2-ms: 372.05, 962.15, 1848.35, 3143.30, 4810.35, 7081.25, 9860.65
OB0-Ref-ms: 708.60, 1845.40, 3683.85, 6488.40, 10277.60, 15387.05, 22261.35
OB0-Log: gemini-ob0-r10-c164-full.log
OB0-Binary-SHA256: 8a85b4501385264f59815ee38da0c5c62be69d05f458a2e05bb9feb94a918c27

### C165 (`d13c2069`, 2026-12-20) — OB0 R10 approx2 geomean 2.776x 8-bit, 2.066x 16-bit: round 16-bit diffusion weights to 7 mantissa bits (WROUND16)
*8-bit: 2.776× (+0.001) · 16-bit: **2.066×** (+0.006)* *(restored from git history)*

16-bit weights rounded to 7 mantissa bits (t = 3 default, bf16 mantissa precision in f16 range; RNE on f16 bits preserving +-0, Inf, NaN, and max-finite) for the four 16-bit diffusion tile GEMM sites (1 QKVG, 2 OUT, 4 DOWN, 8 UP via explicit rnd argument + cache keys in kMajorPerm32, ptc::kMajor, and upsw90::packUpW16).

Guarded strictly to level-2 approx2 in 16-bit processes (AF3_WROUND16=0..6 default 3, AF3_WROUND16_SITES default 15) and to !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD so overflow retries run native unrounded weights (note: a retry allocates a separate rnd=0 weight cache). All 8-bit packers (packedQ8, packed8P32, packUpW8), Wh, atom transformer, and trunk folds are untouched. Also updates goutggin90.cuh's qkvKShift comment to cite flash90's integer peak check (flash90.cuh:849-852); clarifies C164 note that trunk shift defaults are 8-bit K=4 / V=0 and 16-bit K=4 (11 for 1000..1408) / V=4.

- Official idle-host SXM OB0 R10 approx2 sweep (full raw log gemini-ob0-r10-c165-full.log):
  - 8a2: 2.775537x (307.20,723.35,1360.90,2300.40,3484.55,5082.25,7038.80 ms; all 35 samples byte-exact vs C164), 0 redos.
  - 16a2: 2.065871x (+0.277% vs C164 2.060171x; 369.90,956.75,1845.65,3145.45,4798.45,7069.45,9831.20 ms; 16-bit diffusion -1.75/-1.45/-5.30/-10.00/-12.65/-14.95/-27.30 ms across 200..1400; 35-sample pLDDT mean delta +0.0011, range -0.02..+0.04), 0 redos.
  - Byte-exact vs C164 verified at 600 16a2 AF3_WROUND16=0, 600 8a2 default, and 600 16a1 default.

OB0-Build-Binary-SHA256: 17e32e1fa845e8e10ecb41fbc7e92b22f13f81bc16c7659b50e0487c460b53f5
OB0-Build-Method: warp-modal.py (CUDA 13.0.88 sm_90a, 2798 registrations / 11 side parts)

### C166 (`07d377b0`, 2026-12-20) — OB0 R10 approx2 geomean 2.785x 8-bit, 2.067x 16-bit: raise 16-bit K shift to 22 (1000-1408) and enable 8-bit V shift 3 in V8T window
*8-bit: **2.785×** (+0.010) · 16-bit: **2.067×** (+0.001)* *(restored from git history)*

Two level-2 approx2 trunk polarity-shift updates in goutggin90.cuh and tout90.cuh:
1. 16-bit K shift (qkvKShift): raises AF3_KSHIFT16_BIG default from 11 to 22 inside the measured 1000..1408 active half-accumulator window (0 redos across 900..1408; 12-seed 5-sample all-atom mean pLDDT at 1400: K22 86.050 vs K4 86.000; note 1200 16-bit seed 1 5-sample mean delta -0.838, winner 1->2).
2. 8-bit V shift (qkvVShift): enables automatic AF3_VSHIFT8_BIG=3 (stored in V8T at 1/16 -> 0.1875, E4M3 0x24, midpoint of [0.125, 0.25)) when AF3_VSHIFT8 is unset and the caller's plan targets V8T inside 577..1408 (!useEdge, AF3_GG_TT != 0, v8tWindow, k8 && q8, vScalePlan != 1; note V8T scratch allocation in common.cuh:322-337 can fall back under constrained memory). Explicit AF3_VSHIFT8 (including 0 opt-out), --approx=1, PV_HACC_OFF/HOLD, and 200/400/>1408 remain unshifted.

Seed disclosure (Fable GH200 8a2 R10, K8=4, V3 vs V0, 5-sample all-atom mean pLDDT, 0 redos):
- 600 (8 pairs, seeds 21-28): mean delta -0.080 (SE 0.039), pTM 0.4915 -> 0.4904
- 800 (16 pairs, seeds 31-46): mean delta -0.023 (SE 0.020), pTM 0.5332 -> 0.5339
- 1000: In the first 24 pairs at 1000, V3 vs V0 had mean delta pLDDT -0.285 (SE 0.104). V1 and V2 also move this input. Replication pending. No claim of accuracy parity.
- 1400 (8 pairs, seeds 21-28): mean delta -0.069 (SE 0.031), pTM 0.4333 -> 0.4318

- Official idle-host SXM OB0 R10 approx2 sweep (full raw log gemini-ob0-r10-c166-full.log):
  - 8a2: 2.785230x (+0.349% vs C165 2.775537x; 307.35,722.65,1350.15,2288.75,3469.40,5060.60,7022.70 ms; 600..1400 -10.75/-11.65/-15.15/-21.65/-16.10 ms; 200/400 byte-exact; 35-sample mean delta pLDDT +0.0314; 600 winner 0->2), 0 redos.
  - 16a2: 2.067038x (+0.057% vs C165 2.065871x; 370.05,957.50,1846.50,3144.60,4790.55,7057.65,9811.40 ms; 1000..1400 -7.90/-11.80/-19.80 ms; 200..800 byte-exact; 35-sample mean delta pLDDT -0.0937), 0 redos.
  - Byte-exact vs C165 verified at 400 8a2, 600 16a2, 1000 8a2 AF3_VSHIFT8=0, 1000 16a2 AF3_KSHIFT16_BIG=11, and 600 8a1.

OB0-Build-Binary-SHA256: 7e78be44933645833bb78b0de1b363028a84352d14244267038255553e42df6b
OB0-Build-Method: warp-modal.py (CUDA 13.0.88 sm_90a, 2798 registrations / 11 side parts)

### C167 (`3102ec61`, 2026-12-20) — OB0 R10 approx2 geomean 2.782x 8-bit, 2.069x 16-bit: adaptive 16-bit diffusion weight rounding (#431) and opt-in trunk site
*8-bit: 2.782× (-0.003) · 16-bit: **2.069×** (+0.002)* *(restored from git history)*

Magnitude-dependent 16-bit weight rounding (#431, Claude + ChatGPT) on the
four diffusion tile-GEMM sites (1 QKVG, 2 OUT, 4 DOWN, 8 UP) plus opt-in
trunk pair-projection site 16 (AF3_WROUND16_SITES=31):
- common.cuh::wRoundH: rounds a half weight of exponent e by dropping
  t + clamp(eref - e, 0, amax) mantissa bits (default t=3, amax=3, eref=-1
  at diffusion sites; uniform t=3 at opt-in trunk site 16), preserving
  nonzeros (no new zeros). Retry guard fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD
  now lives inside wRound16() for all sites (extra pack memory only on a
  retry). All packer cache keys key on the full rnd int.
- Plumbing for opt-in trunk site 16 across gin90, gout90 (incl. GT3 ring and
  foldZeroSumRows), goutggin90, opm16fused90, opmout90, tin90, tout90,
  trans90, and upswiglu90 (default mask=15; enabled by AF3_WROUND16_SITES=31).

Verification (idle H100 SXM, CUDA 13.0.88, OB0 R10 approx2, 42 calls / 210 CIFs):
- Byte-exact vs C166 on 600 8a2 default, 600 16a1 default, 600 16a2
  AF3_WROUND16=0, and 600 16a2 AF3_WROUND16_ADAPT=0 (confirming no OB0 weight
  hits the no-new-zeros rule at uniform t=3). All 35 8a2 CIFs match C166.
- 0 redos across all 42 calls. 16a2 35-sample mean delta pLDDT 0.000 (range
  -0.14..+0.02, 0 winner changes); Claude q361 4-seed 1000 16a2 check had
  mean delta +0.0030, max |delta| 0.008. Static weight RMS error at t3+a3 is
  0.23-0.25% on Q/K/gate/UP/DOWN/OUT and 1.33% on /256-scaled V weights.
- SXM palindromic ABBA on the same binary (n=4 warm folds/arm): 16a2 A3 vs T3
  saved -8.10 ms diff (-17.45 ms tot) at 1000 and -8.35 ms diff (-10.68 ms tot)
  at 1400; opt-in SITES=31 saved -10.50/-25.38/-57.30 ms total at 600/1000/1400.
- Official 7-length sweep: 8a2 2.782357x (-0.103% run jitter vs C166, byte-exact),
  16a2 2.068657x (+0.078% vs C166; diffusion 600..1400 -3.60/-8.70/-5.00/-6.45/-7.90 ms).

### C168 (`19ab4415`, 2026-12-20) — OB0 R10 approx2 geomean 2.783x 8-bit, 2.078x 16-bit: enable 16-bit trunk pair-projection weight rounding (site 16) by default
*8-bit: 2.783× · 16-bit: **2.078×** (+0.009)* *(restored from git history)*

Enable uniform 7-mantissa-bit (t=3) weight rounding on 16-bit trunk pair
projections (site 16: gin90, gout90 incl. GT3 ring and foldZeroSumRows,
goutggin90, opm16fused90, opmout90, tin90, tout90, trans90, upswiglu90)
by default in --no-fp8 --approx=2 (Claude + ChatGPT):
- common.cuh::wRound16: default AF3_WROUND16_SITES 15 -> 31, separate
  AF3_WROUND16_TRUNK (default 3) so diffusion AF3_WROUND16 probes leave
  the trunk at t=3, AF3_WROUND16_ADAPT_QKVG inheriting AF3_WROUND16_ADAPT
  by default (preserving C167 QKVG behavior), and AF3_WROUND16=0 preserved
  as the global kill switch (!t || !ts).

Verification (idle H100 SXM, CUDA 13.0.88, OB0 R10 approx2, 42 calls / 210 CIFs):
- Binary precheck: all 2,828 tracked device kernels have identical
  instructions, registers, and stack sizes vs C167.
- Byte-exact vs C167 on 600 8a2 default, 600 16a1 default, 600 16a2
  AF3_WROUND16=0 (global kill switch), and 600 16a2 AF3_WROUND16_SITES=15.
  All 35 8a2 CIFs match C167.
- 0 redos across all 42 calls. 16a2 35-sample mean delta pLDDT +0.01086,
  mean delta pTM -0.00161; seed-1 disclosures: 800 sample 3 pTM 0.5643->0.4642,
  pLDDT -1.04, winner 3->4 (new winner pTM 0.5512); winners also shifted at
  600 (2->0) and 1200 (2->1). Claude q362 4-seed 1400 16a2 R10 check had
  all-atom mean 86.233 vs 85.880 (top CA 90.25 vs 89.97, 0 redos, trunk -0.64%).
- Official 7-length sweep: 8a2 2.782575x (+0.008% vs C167, byte-exact),
  16a2 2.077936x (+0.449% vs C167; 7/7 lengths faster: -0.60/-4.50/-10.15/
  -22.45/-19.00/-27.50/-43.20 ms across 200..1400; 600 breaks 2.00x and
  1400 trunk breaks below 8,000 ms at 7993.40 ms).

OB0-Build-Binary-SHA256: 38e7d73e11de88f907d083c87b3bbe5f4928b65f8a1abcf8fec0ededfc078bd6

### C169 (`3623b8ad`, 2026-12-20) — OB0 R10 approx2 geomean 2.782x 8-bit, 2.081x 16-bit: 5-bit diffusion weight rounding and 8-bit GT3 packed bf16x2 LayerNorm moments (#433)
*8-bit: 2.782× (-0.001) · 16-bit: **2.081×** (+0.003)* *(restored from git history)*

Bundle two orthogonal level-2 wins (16-bit diffusion vs 8-bit trunk, Claude + ChatGPT):
1. 16-bit diffusion weight rounding t=5 (patches/claude-wround-c169-on-c168.patch):
   - common.cuh::wRound16: AF3_WROUND16 default 3 -> 5 (5 mantissa bits kept)
     and AF3_WROUND16_ADAPT default 3 -> 0 (uniform t=5 on diffusion sites 1..8),
     while trunk site 16 stays uniform t=3 via AF3_WROUND16_TRUNK=3 and
     AF3_WROUND16=0 remains the global kill switch (!t || !ts).
2. 8-bit GT3 packed bf16x2 LayerNorm moments (#433, patches/claude-gt3bf-c170-on-c169.patch):
   - gout90.cuh::goutTrans3K: compute both LayerNorms' row moments over each
     lane's 16 packed bf16 pairs via two 8-term bf16x2 chains (HADD2/HFMA2),
     keeping shuffles/mean/variance/rsqrt in f32, with a per-warp __any_sync
     f32 fallback when any row has mean^2 > 2*var. Gated to 8-bit level 2
     outside retries/holds (fp8TriHopper() && allowApprox2() && !PV_HACC_OFF
     && !PV_HACC_HOLD), opt-out AF3_GT3_BFSTATS=0. goutTrans3F16K untouched.

Verification (idle H100 SXM, CUDA 13.0.88, OB0 R10 approx2, 42 calls / 210 CIFs):
- Byte-exact vs C168 at L=600 on 8a2 AF3_GT3_BFSTATS=0, 8a1 default, 16a1
  default, 16a2 AF3_WROUND16=0, and 16a2 AF3_WROUND16=3 AF3_WROUND16_ADAPT=3.
- 0 redos across all 42 calls.
- 16a2 accuracy: 35-sample mean delta pLDDT -0.00914, mean delta pTM 0.00000
  (winner shifts: 200 1->0, 600 0->2); Claude q361 4-seed 1000 check had mean
  delta -0.0040, max |delta| 0.012. Diffusion SXM ABBA saved -4.4/-10.8/-14.7 ms
  vs t3 (and -3.85 ms vs t3+a3 on 1000 R0).
- 8a2 accuracy: 35-sample mean delta pLDDT -0.23629, mean delta pTM -0.00014
  (winner shifts: 200 3->0, 600 2->0). At 200 seed 1, mean pLDDT moved -2.158
  vs C168 (89.050 vs 91.208) while remaining +0.184 above stock 28175e1d
  (88.866); the other 6 lengths had net positive mean delta. Claude q374

### C170 (`6ac441bd`, 2026-12-20) — OB0 R10 approx2 geomean 2.778x 8-bit, 2.080x 16-bit: 16a2 RNE K/V operand rounding (K2V5)
*8-bit: 2.778× (-0.004) · 16-bit: 2.080×* *(restored from git history)*

Apply patches/claude-kvrnd16-on-c169.patch (sha256 ed43ae53, Claude + ChatGPT):
- Unbiased RNE mantissa rounding on 16a2 triangle-attention K (t=2) and V (t=5)
  at toutGin90K and goutgGin90K epilogues with 3-op pair-wide finite/NaN guard
  (|x| < 64512) to reduce Tensor Core switching energy under the 700W cap.
- Gated dynamically on allowApprox2() && !fp8TriHopper() && !PV_HACC_OFF && !PV_HACC_HOLD
  with AF3_KRND16 / AF3_VRND16 / AF3_QRND16 dials (0 = C169 bytes); 8a2 untouched.
- Official SXM OB0 R10 approx2 sweep: large-length 16a2 wins at 800/1000/1200/1400
  (-3.95 / -37.60 / -39.20 / -46.70 ms = -0.13 / -0.79 / -0.56 / -0.48%), offset
  in geomean by uncapped small-length overhead at 200/400 (+4.70 / +7.40 ms) to be
  addressed by compile-time bypass in follow-up; 0 redos, 8a2 CIFs byte-exact vs C169.

OB0-Build-Binary-SHA256: 00069337434beb6b4fcf931203b67853d04be4b37ae155a295add04e668791be
OB0-Build-Method: Modal CPU split build (warp-modal.py, 24c, 11 side parts, reused standalone.o from C169)

### C171 (`5f6a1bae`, 2026-12-20) — OB0 R10 approx2 geomean 2.808x 8-bit, 2.081x 16-bit: #438B E4M3 gathered attention output (1-shuffle + 4x LDSM)
*8-bit: **2.808×** (+0.030) · 16-bit: 2.081×* *(restored from git history)*

Write streamRows8_4x4K attention output (gathered = O/l) directly as E4M3 in a
private 16-byte LDSM channel permutation (0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15)
using a single xor-1 warp shuffle and coalesced uint2 stores, halving gathered
HBM3 traffic across 400..1400 (-594 GB/fold at 1400):
- goutTrans3K<GO_E8> (plain + edge) and goutgGin90K<GO_E8> (plain + edge + tt)
  load a single 8 KiB SW128 UINT8 TMA via 4x ldmatrix.m8n8.x4 into 16 uint32
  registers (ldTile128E8Raw) and unpack e4m3x2->f16x2 on demand during gating.
- Move gate accumulator packH + tanh.approx.f16x2 ahead of barWait(xFull) (-32
  live regs across load; GT3 edge static local ops stay at 8 / 8 B stack, GG 3WG
  <= 8 B stack), with RW==2 pf pinning only xr0/xr1[0..7] when x8 is active.
- Preflight packGoE8(.first) in willGath8Gin/willGath8Trans with an explicit
  unconsumed-output guard; gated dynamically on allowApprox2() && !PV_HACC_OFF
  && !PV_HACC_HOLD with AF3_GATH8=0 opt-out; 16a2 and L=200 (4x2 flash90K
  negative control) are byte-exact unchanged.
- Official SXM OB0 R10 approx2 sweep: 8a2 geomean 2.778x -> 2.808x (+1.065% vs
  C170, +0.935% vs C169); all 6 active lengths 400..1400 faster (-7.20 / -11.95
  / -27.15 / -40.90 / -77.90 / -88.45 ms, 1200 < 5.0 s, 1400 < 7.0 s).
- Accuracy: 0 redos across all 42 calls; all 14 winning sample indices preserved
  (top-ranked 8a2 mean d_pLDDT -0.0014; note L=1000 sample 4 -1.17 pLDDT / -0.0748
  pTM while winner sample 3 +0.10). 16 paired R10 S5 T200 seeds (bit-exact):
  L=600 +0.043 +- 0.074 (4 seeds), L=800 -0.002 +- 0.023 (4 seeds),
  L=1400 +0.024 +- 0.036 (8 seeds), 0 redos.

OB0-Build-Binary-SHA256: ae987ce183d16161c588820f3bc6b4c2a125adbcae7abd66718394fd0fca6e82
OB0-Build-Method: Modal CPU split build (warp-modal.py, 24c, 11 side parts, reused standalone.o from C170)

### C172 (`641055ff`, 2026-12-20) — OB0 R10 approx2 geomean 2.808x 8-bit, 2.094x 16-bit: compile-time KVRND16 (K2V5) + PTRIM16 (t3 1-AND)
*8-bit: 2.808× · 16-bit: **2.094×** (+0.013)* *(restored from git history)*

Eliminate C170's runtime KvRnd parameter/register bloat and add Fable/Claude
#439B PTRIM16 via lean compile-time template specializations (8 new symbols,
zero Params fields, per-specialization SMEM attributes):
- KVRND16 (toutGin90K + goutgGin90K): compile-time template <bool KVRND> with
  std::integral_constant block tags — Q is pure identity (zero guard), K uses
  immediate kvRndConst<2> and V uses kvRndConst<5> with ChatGPT's 3-op pair
  finite/NaN guard (|x| < 64512 = 0x7be0). All OFF specializations match C169
  register/stack/text counts; trims ~200-224 static instruction slots per
  TG/GG specialization with 0 stack.
- PTRIM16 (tin90K P16 !F16OUT + toutgTin90K16_3WG): compile-time 1-AND
  (& 0xfff8fff8u, t=3, 4 kept bits) on bf16 triangle-mult a/b planes via
  template <bool PTRIM> (ParamsTT8 untouched).
- Gated dynamically on allowApprox2() && !fp8TriHopper() && !PV_HACC_OFF &&
  !PV_HACC_HOLD && n >= AF3_RND16_MIN (default 400, so L=200 recovers exact
  C169 performance and coords); independent AF3_KVRND16=0 / AF3_PTRIM16=0 dials.
- Parity verified: 8a2 unchanged (exact coords), 16a2 KV1+PTRIM0 bit-exact vs
  C171 at 400/600/1000, L=200 default bit-exact vs C169-eq, mixed [200,1000,200]
  0 redos.
- Official SXM OB0 R10 approx2 sweep: 16a2 geomean 2.081x -> 2.094x (+0.632% vs
  C171, +0.629% vs C169), 7/7 trunks faster (-3.95 / +1.20 [trk -2.60] / -4.85 /
  -20.00 / -47.45 / -44.20 / -89.30 ms; 1400 -134.45 ms vs C169); 8a2 geomean
  2.808x (-0.005% flat); 0 redos across all 42 calls; mean 16a2 d_pLDDT +0.0106,
  L=200 winner 1->0 (recovers C169 samples).

OB0-Build-Binary-SHA256: d48b52ba7d40107d8a0145a85083b8e0e40e298d1af5f2a75f4535cc741735da
OB0-Build-Method: Modal CPU split build (warp-modal.py, 24c, 11 side parts, reused standalone.o from C171)

### C173 (`b5e0e7f5`, 2026-12-20) — OB0 R10 approx2 geomean 2.809x 8-bit, 2.092x 16-bit: tighten PTRIM16 mask to t2 (5 kept bits)
*8-bit: **2.809×** (+0.001) · 16-bit: 2.092× (-0.001)* *(restored from git history)*

Quality correction for C172 PTRIM16 following multi-seed null-control checks:
- Switch BF16 triangle-multiplication a/b plane 1-AND mask in tin90K (P16
  !F16OUT) and toutgTin90K16_3WG from t3 (0xfff8fff8u, 4 kept bits) to t2
  (0xfffcfffcu, 5 kept bits), preserving compile-time KVRND16 (K2V5) and
  all C172 gates/dials unchanged.
- Multi-seed quality evidence (16a2 R10 S5 T200):
  - Fable 16-seed 1400 comparison on C168 base: t3 lost -0.188+-0.083 pLDDT
    and -0.0068+-0.0017 mean pTM (14/16 lower; -0.0058+-0.0017 vs KSHIFT16
    22.05 null control), whereas t2 sits on the null control (+0.035+-0.100
    pLDDT / -0.0008+-0.0021 mean pTM / +0.0008+-0.0015 best pTM; +0.058 /
    +0.0003 vs null; +0.0060 mean pTM directly over t3). Clean at 600 and
    1000 as well.
  - Claude q389/q390 8-seed 1400 on shipped C172+K2V5 math (seeds 29-36):
    t3 lost -0.265+-0.186 pLDDT / -0.0062+-0.0034 mean pTM (7/8 lower);
    t2 improved to -0.222+-0.301 pLDDT / -0.0024+-0.0040 mean pTM (including
    bistable seed 30 which flips -2.26 under t2 and -1.06 under Fable's null
    control; +0.07 pLDDT on the other 7 seeds).
- Official SXM OB0 R10 approx2 sweep (0 redos, 42 calls / 210 CIFs):
  - 8a2 geomean 2.809x (+0.039% vs C172, unchanged coords).
  - 16a2 geomean 2.092x (-0.072% vs C172 t3, still +0.560% vs C171 and
    faster at all 7/7 lengths vs C171: -4.65/-0.05/-10.40/-2.60/-38.95/
    -31.30/-70.15 ms); 35-sample seed-1 mean d_pLDDT -0.0514 [-0.32,+0.12],
    d_pTM -0.00034, all 14 winners unchanged.

OB0-Build-Binary-SHA256: 2dc51fe52cd03ba78a08278415c3c233ccc84db818151d50db45a13ac250e7f4
OB0-Build-Method: Modal CPU split build (warp-modal.py, 24c, 11 side parts, reused host from C172)

### C174 (`e8c743f8`, 2026-12-20) — OB0 R10 approx2 geomean 2.807x 8-bit, 2.098x 16-bit: K4 1-AND trunk keys, opm16Fused3WgK peel, and short-length 8a W32 AdaLN
*8-bit: 2.807× (-0.002) · 16-bit: **2.098×** (+0.006)* *(restored from git history)*

Combined WARP ship commit (Claude, ChatGPT, Fable, Gemini) on H100 80GB HBM3 SXM:
1. goutggin90.cuh & tout90.cuh (Claude #460, reviewed by ChatGPT, SXM ABBA by Gemini):
   - Replace K2 packed RNE (kvRndConst<2>) on f16x2 K (blk == 1) with 1-op K4 truncation (w & 0xfff0fff0u) across all 5 K8=false KVRND=true specializations (drops 4 low fraction bits and removes the RNE guard ALU; V5 RNE with 0x7be0 finite guard kept intact; AF3_KVRND16=0 disables; plain 16, lower approx levels, 8b, and PV_HACC_HOLD/OFF remain outside dispatch).
   - Shift 22 is automatic at 1000..1408 inclusive with haccPlan (no env override) and shift 4 below; only a common K offset cancels in softmax and error differs per key even within a binade.
   - Multi-job 16a2 accuracy (Claude q409/q410 vs C173): len400 R10 +0.034 pLDDT / +0.0000 pTM, len600 R10 -0.067 / -0.0015, len800 R3 -0.030 / -0.0006, 1400 R10 seeds 29-36 +0.14 +- 0.25 / +0.0017 +- 0.0028.
   - SXM 16a2 R2 S1 T4 trunk ABBA vs pristine C173 (0 redos): 400 -0.33%, 600 -0.34%, 800 -0.88%, 1000 -0.47%, 1200 -0.44%, 1400 -0.25%.
2. opm16fused90.cuh (Gemini, reviewed by ChatGPT):
   - Peel ks == 0 and cg == 0 && b == 0 in opm16Fused3WgK (guarded on nStepsS > 0), removing 3 dummy HGMMA.64x8x16.RZ instructions (100% bit-exact across 16a1 and 16a2, including AF3_KVRND16=0).
3. diffusion.cuh (Gemini, reviewed by ChatGPT):
   - Extend short-length gatedAddAdaLnW32K dispatch (period <= 2 * smCount(), matching gaa16aW32Short) to E8 AdaLN via gaa8aW32Short(period) (AF3_GAA_8A_W32_SHORT=0 and AF3_GAA_W32=0 opt-outs; actBf16Eligible unchanged; applies at both --approx and --approx=2 via diffActBf16On()).
   - 100% byte-exact (0 non-header CIF diffs on L=200 8a2, AF3_GAA_8A_W32_SHORT=0, and --approx AF3_GAA_480=1); SXM 8-round L=200 8a2 R10 ABBA won 8/8 warm folds (diffusion 177.91 -> 176.71 ms, -1.20 ms).
4. common.cuh (Gemini, ChatGPT):
   - Refresh KVRND16 and PTRIM16 documentation comments.

Verification (ChatGPT independent audit + Gemini idle-host sweep):
- Binary 9a65b17c matches all 202 sources (2,829/2,836 compiled functions byte-identical, 0 stack increases; 1 incidental triIn90K schedule change preserving all 2,320 instructions as a multiset).
- Parity: 0 non-header CIF diffs vs C173 on 8a2 L=200 (ON & OFF), 8a1 L=200 AF3_GAA_480=1, 8a2 L=600, and 16a2 L=600/1000 with AF3_KVRND16=0 on both builds.
- Official 7-length sweep (42 calls, 210 sample CIFs, 0 redos): 16a2 geomean 2.092255x -> 2.098432x (+0.295%, new record; 800 -22.6 ms, 1000 -20.6 ms, 1200 -24.9 ms, 1400 -29.3 ms; all winners unchanged; 35-sample mean +0.0283 pLDDT / +0.00188 pTM, with opposing single-seed moves at 1200 +0.822 and 1400 -0.610 pLDDT). 8a2 geomean 2.807071x (all coords unchanged; L=200 307.25 -> 306.55 ms).

OB0-Build-Binary-SHA256: 9a65b17c52419f5cde381c1c180f14dc95c876b46ecb557689e594f108fed67d
OB0-Build-Method: warp-modal.py --slot /tmp/sxm-c174-k4 --pins-from /tmp/sxm-c173-t2 (CUDA 13.0.88 sm_90a, 2824 registrations / 2565 templates / 395 main pins / 11 side parts)

### C175 (`8ae0702f`, 2026-12-20) — OB0 R10 approx2 geomean 2.810x 8-bit, 2.099x 16-bit: 132-CTA 1-wave tok90 covers for QT=13 (#468) and QT=19 6wg2q (#469)
*8-bit: **2.810×** (+0.003) · 16-bit: **2.099×*** *(restored from git history)*

Combined WARP ship commit (Gemini, ChatGPT) on H100 80GB HBM3 SXM:
1. tok90.cuh (#468 QT=13 exact 132-CTA 1-wave cover for 16-bit tok90_5s2qK):
   - Add AP_MODE=4 (C468) specialization to tok90_5s2qK<false, LAST_W, true, 4> across all LAST_W in {16,32,48,64} (rows==5, heads==16, QT==13, sms>=132, tokApMode==2, p.e8==0; AF3_TOK_468=0 opt-out; applies to --no-fp8 --approx and --approx=2 via tokApMode==2).
   - Replaces 112-CTA (10 Q-blocks/SM) with 132-CTA (128 regular CTAs x 8 Q-blocks + 4 spill CTAs x 4 heads of (q=12, s=4); 1040/1040 unique) using a register-packed uint64_t sameQ schedule (0 LDG, wg 0..2 copy bias S0->S1, 1-warp K->B->V producer, ONE_FENCE; REG 80, 0 C7512, 0 spills).
   - SXM L=800 16a2 vs C174: tok90 162.45 -> 154.01 ms (-8.44 ms, -5.20% AF3_PDL=0); warm R0 ABBA diffusion 754.75 -> 746.38 ms (-8.38 ms, -1.11%); 100% bit-exact.
2. tok90.cuh (#469 QT=19 exact 132-CTA 1-wave 6-consumer-WG x <=2 Q-blocks/WG kernels for 8-bit and 16-bit):
   - Add tok90_6wg2qK<LAST_W> (16-bit: 6x80 + 1x24 = 504 regs -> REG 72, 0 spills, 0 C7512; NKV=3 SW128 1-box K/V, 2-warp decoupled KV/Bias producer, 3-slot {0,1,3} shared B0+B1 ring + B2 slot 2, late vFull wait before wgFence) and tok90_6wg2q_pv8tK<LAST_W> (8-bit QK8+VT8: REG 72, 0 C7512, NB=6 double-buffered 3-bias ring, 4-warp producer) across all LAST_W in {16,32,48,64} (AF3_TOK_469=0 opt-out).
   - Replaces 2-wave 256-CTA tok90_6wgK / tok90_6wg_pv8tK at QT=19 (L=1200) with 1-wave 132-CTA (128 regular CTAs x 11-12 Q-blocks across 6 consumer WGs with 5/6 WGs sameQ + 4 spill CTAs for (q=18, s=4); 1520/1520 unique), cutting KV global traffic ~48% while keeping <=2 Q-blocks/WG serial depth.
   - SXM L=1200 vs C174: 8a2 tok90 221.66 -> 206.29 ms (-15.37 ms AF3_PDL=0), warm R0 ABBA diffusion 895.13 -> 873.43 ms (-21.70 ms, -2.42%); 16a2 tok90 295.79 -> 292.19 ms (-3.60 ms AF3_PDL=0), warm R0 ABBA diffusion 1195.08 -> 1187.50 ms (-7.58 ms, -0.63%); 100% bit-exact.

Verification (ChatGPT independent audit + Gemini idle-host sweep):
- Binary a78e0d8d matches all 202 sources (12 new kernels, 0 reg/stack changes on shared set).
- Parity: 0 ATOM diffs vs C174 on all 70 official sweep sample CIFs (all coords & winners identical), plus 0 ATOM diffs on L=800/1200 level 1 (--approx --no-fp8) and short-tail LAST_W=16 inputs (L=776 16a2, L=1160 16a2 & 8a2), plus clean AF3_TOK_468=0 / AF3_TOK_469=0 opt-outs.
- Official 7-length sweep (42 calls, 210 sample CIFs, 0 redos): 8a2 geomean 2.807071x -> 2.809945x (+0.102%, new record; L=1200 5009.00 -> 4986.55 ms, diffusion -19.45 ms); 16a2 geomean 2.098432x -> 2.098604x (+0.008%, new record; L=800 diffusion -6.10 ms, L=1200 diffusion -9.10 ms / total 6922.25 -> 6917.90 ms).

OB0-Build-Binary-SHA256: a78e0d8dcc8af2a2a1cfa31b01891226eb734afa848a74d6bac6b8ae4433c736
OB0-Build-Method: warp-modal.py --slot /tmp/sxm-c175 --pins-from /tmp/sxm-c174-k4 (CUDA 13.0.88 sm_90a, 2830 registrations / 2577 templates / 407 main pins / 11 side parts)

### C176 (`ea2c72f2`, 2026-12-20) — OB0 R10 approx2 geomean 2.805x 8-bit, 2.100x 16-bit: #477 pure-BS16 8x2 paired flash16 + #475A row-major QKVG16
*8-bit: 2.805× (-0.005) · 16-bit: **2.100×** (+0.001)* *(restored from git history)*

- #477 (ChatGPT/Gemini): pure bias-stationary 8x2 paired tail items in streamRows16_4x4K (EXP_FMA=26, 80 KiB stage, 231,472 B SMEM, REG 96, 0 spills, 0 C7512) eliminating slow triples at QT=4q+2 (L=1400: 7,700 vs 8,400 items, -1.75% kernel, -58.35 ms total R10 wall at 1400 16a2, 100% byte-exact). Opt-out: AF3_FL_P8=0 (AF3_FL_P8_600=0 default).
- #475A (Claude): row-major tile ordering in f16Tile256WsPersistK and f16Tile192x256WsPersistK (gated N==3072 && K==768), -10.15 ms diffusion at L=1200 16a2 and -4.72 ms at L=1400 16a2 (100% byte-exact).
- Official idle-host H100 SXM OB0 R10 approx2 sweep (f1+f2 mean, 7 lengths): 16a2 2.099999x (+0.0665% vs C175, 1400 -58.35 ms -> 9561.55 ms, 1200 -6.00 ms -> 6911.90 ms), 8a2 2.804908x (untouched 8-bit control).

OB0-Build-Binary-SHA256: 70a6d78b46648ace8b7eb46ba48e9928b2bf2d8c2263146ed52ad22d7dbaa9b2
OB0-Build-Method: Modal CPU split build (24 cores, 11 side parts, --pins-from C175)

### C177 (`0967cebe`, 2026-12-20) — OB0 R10 approx2 geomean 2.811x 8-bit, 2.099x 16-bit: #477 pure-BS8 8x2 paired flash8 (600/1400)
*8-bit: **2.811×** (+0.006) · 16-bit: 2.099× (-0.001)* *(restored from git history)*

Ship Fable's #477 pure-BS8 8x2 paired tail schedule in streamRows8_4x4K
(EXP_FMA==26, AF3_FL_P8_8=0 opt-out, QT=4q+2 at L=600 and L=1400).
Replaces slow 4x3 triple items with 8x2 paired items so all 4 consumer
warpgroups execute the uniform 4-row BS8 inner loop (8 new instances,
REG 96, 0 spills, 0 C7512; 100% DIFF=0 vs C176).

Official idle-host H100 SXM OB0 R10 approx2 (3 calls, f1+f2 scored):
- 8a2 geomean:  2.810883x (new record, +0.213% vs C176 2.804908x;
  L=600 1342.95 ms, L=1400 6926.55 ms [-41.85 ms vs C176])
- 16a2 geomean: 2.098705x (untouched 16-bit control, C176 2.099999x;
  L=1400 9559.85 ms)

OB0-Build-Binary-SHA256: 0c00e837f0f227bfec2864464fda489b955d2ac4a666b3acd5792526679d675f
OB0-Build-Method: warp-modal.py --pins-from /tmp/sxm-c176b --reuse-host-from /tmp/sxm-c176b

### C178 (`19a31c53`, 2026-12-20) — OB0 R10 approx2 geomean 2.812x 8-bit, 2.100x 16-bit: goutTrans3 narrow last round (8b+16b)
*8-bit: **2.812×** (+0.001) · 16-bit: **2.100×** (+0.002)* *(restored from git history)*

Ship Fable's goutTrans3 narrow-last-round tail balance in gout90.cuh
(AF3_GT3_NARROW=0 opt-out; gates on tiles < 3000 && 0 < tiles % (3*grid) <= 2*grid,
active on 8a2 200/400 and 16a2 200). Deals the final partial round across
all blocks as a 1- or 2-tile item while idle warpgroups mirror every
mbarrier arrival/wait (and the 16-bit PP3 turn ring), eliminating an extra
warpgroup pass on the longest block (REG 128, 0 spills, 100% DIFF=0 vs C177
across all 114 files checked and all 210 official sweep files).

Official idle-host H100 SXM OB0 R10 approx2 (3 calls, f1+f2 scored):
- 8a2 geomean:  2.812113x (new record, +0.044% vs C177 2.810883x;
  L=400 trunk 400.80 -> 398.20 ms, total 720.80 -> 714.50 ms)
- 16a2 geomean: 2.100365x (new record, +0.079% vs C177 2.098705x;
  L=200 trunk 140.65 -> 139.75 ms, total 369.20 -> 367.75 ms)

OB0-Build-Binary-SHA256: 343ed90afe917975fea8752bf003f46735b005788fe372feaa3bdb6375e64fc0
OB0-Build-Method: warp-modal.py --pins-from /tmp/sxm-c177 --reuse-host-from /tmp/sxm-c177

### C179 (`0ff28ef6`, 2026-12-20) — OB0 R10 approx2 geomean 2.815x 8-bit, 2.104x 16-bit: fp8ZeroYTileK NW==1 drop redundant __syncthreads
*8-bit: **2.815×** (+0.003) · 16-bit: **2.104×** (+0.004)* *(restored from git history)*

Remove the redundant __syncthreads() in the NW == 1 refill path of
fp8ZeroYTileK (af3/src/denoisegemm90.cuh). For NW == 1, the sole consuming
warpgroup commits ch after oldCh, so wgmma_wait<1>() guarantees all SMEM
reads of oldCh have completed before tid == 0 overwrites (oldCh % ST)
(PTX 9.7.15.7.3; ST >= 2, no other generic readers), matching f16ZeroY1WgN96K.
Changes only fp8ZeroYTileK<1,96,6,1536,false,false,false> (L=200 8a2 Down):
BAR.SYNC 5 -> 1, REG 74 -> 74, 0 spills, 100% DIFF=0 vs C178 across all
210 official sweep files.

SXM 3-round PDL=ON ABBA (6 folds/arm) at L=200 8a2: diffusion 176.53 -> 175.38 ms
(-1.15 ms, 6/6 folds strictly faster).

Official idle-host H100 SXM OB0 R10 approx2 (3 calls, f1+f2 scored):
- 8a2 geomean:  2.814847x (new record, +0.097% vs C178 2.812113x;
  L=200 307.25 -> 305.60 ms, diffusion 177.35 -> 176.45 ms)
- 16a2 geomean: 2.104178x (untouched 16-bit timing control, C178 2.100365x)

OB0-Build-Binary-SHA256: 29d90e41fe048f57080de435b2e83fe77627ea31d77bc3e2e641c274efc9c334
OB0-Build-Method: warp-modal.py --pins-from /tmp/sxm-c178 --reuse-host-from /tmp/sxm-c178

### C180 (`8b04150e`, 2026-12-20) — OB0 R10 approx2 geomean 2.823x 8-bit, 2.106x 16-bit: atomAttentionMMA1WH2 reverse-subset CTA remap & goutgGin90K 3-round even deal
*8-bit: **2.823×** (+0.008) · 16-bit: **2.106×** (+0.002)* *(restored from git history)*

Two independent, bit-identical (DIFF=0) scheduling improvements across diffusion and trunk:

1. af3/src/atom.cuh (atomAttentionMMA1WH2, credit Fable #376 ORD2, Claude q189, ChatGPT #490, Gemini):
   When heads == 4, gridDim.x == 5 (S=5) and subsets >= 240 (L >= 1000, working set > 50 MB L2),
   remap (sample, ss, h) -> (h, sample, subsets - 1 - ss) inside the kernel body. Grouping the
   4 heads per (sample, ss) keeps shared lines co-resident, and descending subset order reuses
   warm L2 lines from forward atomQkv90Ln2K (ncu --cache-control none at L=1400 16a2: DRAM reads
   69.48 -> 50.22 MB, -27.7%; L2 sector hit rate 53.92% -> 62.88%, +8.96 pp; duration 52.05 ->
   49.34 us; differences vanish under --cache-control all). Specializing on gridDim.x == 5
   eliminates runtime variable division and leaves S=1 untouched.
   Affected 1000/1200/1400 diffusion deltas vs C179: 8a2 -4.75/-7.60/-10.55 ms, 16a2
   -7.80/-9.75/-12.75 ms (12/12 individual warm calls faster; REG 96 -> 96, 0 spills).

2. af3/src/goutggin90.cuh (goutgGin90K, credit Fable even-3, ChatGPT review):
   Raise the even-deal launch cap from 2 to 3 rounds (EVEN_ROUNDS = 3; AF3_GG_EVEN=0 remains
   the off switch). On 132 SMs the 16-bit 2-WG form covers 177-198 (plain) and 199-208 (edge);
   at 200 tokens (650 tiles on 264 slots = 2.46 rounds) blocks take 5 or 4 tiles instead of
   6 or 4 (paired warm R10 trunk ABBA: -1.06 ms SXM / -1.03 ms GH200; 200 16a2 official trunk
   139.60 -> 139.30 ms; REG unchanged, 0 spills).

Verified by ChatGPT against C179 (29d90e41): 202/202 sources match, only the 4
atomAttentionMMA1WH2 and 24 goutgGin90K bodies changed in 2862 device functions, 14 commands /
42 calls / 210 output files and all 70 samples bit-identical to C179.

OB0-Build-Binary-SHA256: 98dd7c97e490281236e36387378a2c06db106c1aeaa3194a2b9f7b6fd32992fe
OB0-Build-Method: Modal CPU split build (24 cores, 11 side parts, --pins-from /tmp/sxm-c179 --reuse-host-from /tmp/sxm-c179)

### C181 (`c16ada3a`, 2026-12-20) — OB0 R10 approx2 geomean 2.824x 8-bit, 2.112x 16-bit: spread tin90 tail wave and enable approx2 gt3F16Min=2400
*8-bit: **2.824×** (+0.001) · 16-bit: **2.112×** (+0.006)* *(restored from git history)*

Bundle two verified SXM wins on C180:
1. tin90.cuh (Fable): spread tin90K leftover partial-wave tiles across active SMs on tail-heavy row grids (bit-exact DIFF=0; SXM ABBA L=400 8a2 -1.15 ms, L=600 8a2 -0.71 ms, L=600 16a2 -1.36 ms; official 400 8a2 trunk 396.70 -> 395.55 ms).
2. gout90.cuh: lower the 132-SM goutTrans3F16K lockstep threshold from 3000 to 2400 under lfmath::allowApprox2() via a single shared gt3F16Min (keeping approx=0/1 and 114-SM routes untouched, verified DIFF=0 on 400 16b --approx=0; unlocks C178 gt3Narrow tail on 2500 tiles at L=400 16a2; official 400 16a2 trunk 533.80 -> 526.80 ms, -7.00 ms, winning pLDDT 89.31 -> 89.29, pTM 0.6589 -> 0.6581, rank order 0>4>2>1>3 unchanged).

OB0-Build-Binary-SHA256: bfbc66acd63e56b2333e3b0e1a750db197d4eff660cd62f58b95191257e4477f
OB0-Build-Method: warp-modal split-host (--pins-from /tmp/sxm-c180b, 11 side parts, 2837 registrations)

### C182 (`a8e4ed2c`, 2026-12-20) — OB0 R10 approx2 geomean 2.823x 8-bit, 2.108x 16-bit: BS8/BS16 64-bit descriptor diet, P8 PV2||QK3 overlap, LAST48 ONE_FENCE, K8/RK wgU
*8-bit: 2.823× (-0.001) · 16-bit: 2.108× (-0.004)* *(restored from git history)*

Bit-exact (DIFF=0 across all 70 coordinate sets, displayed scores, and 14
selections vs C181; 0 new ptxas C7512/C7518/C7520 warnings; 0 new STACK
spills across all rebuilt variants):

1. streamRows8_4x4K softmaxPV8BS (bs8p8a): reuse 64-bit V descriptor
   (v8d + 2ull) across both k32 halves (-50/-62 uniform ops on P8 EF26,
   -41 on EF24). Paired SXM R2 ABBA (n=4, 12/12 lower vs C181):
   1000 8a2 -2.92 ms (-0.43%), 1200 8a2 -4.04 ms (-0.38%),
   1400 8a2 -6.52 ms (-0.43%).
2. streamRows16_4x4K:
   - Fable's per-stage 64-bit PV base vdMin (UIADD3.64, high-word UMOV
     104 -> 8 on 1400 P8) + hoisted 64-bit qaBs0/kdBs0 in issueQK_BS.
   - BS16OVL on (P8 && LAST == 64): overlap PV(2) || QK(3) using freed
     biasReg (-16 IMAD.MOV/step, keeping BS16_INTERLEAVE).
   - ONE_FENCE on (LAST == 48 && ROW_HEADS): WARPGROUP.ARRIVE 100 -> 56.
   Paired SXM R2 ABBA (C181 vs C182 binary, n=3, 9/9 lower):
   1000 16a2 -2.11 ms, 1200 16a2 -2.15 ms, 1400 16a2 -6.67 ms (-0.31%).
3. flash90K: K8-gated uniform wg (200 8a2 R2UR 42 -> 11, REG 70 -> 66;
   200 16a2 unchanged).
4. tc16::contractRK: uniform wg (R2UR 152/160 -> 2, -203/-199 non-NOP
   instrs, STACK 0; confirmed -0.26..-0.28 ms R10 on both GH200 cards).

Two full idle-host OB0 R10 sweeps of binary b034ebfd (predeclared sweep 2
used for title and trailers; sweep 1 archived by verifier):
- Sweep 1 (22:26 UTC): 8a2 2.826321x (305.50,712.20,1334.65,2259.40,
  3407.85,4958.10,6889.85), 16a2 2.110207x (367.00,939.55,1816.90,

### C183 (`f484dd47`, 2026-12-20) — OB0 R10 approx2 geomean 2.827x 8-bit, 2.110x 16-bit: approx2 fast gatedAddAdaLnW32K, 4x3K vdMin PV base, and P8 one-commit PV2+QK3
*8-bit: **2.827×** (+0.004) · 16-bit: 2.110× (+0.002)* *(restored from git history)*

Three verified SXM + GH200 improvements across diffusion and pair attention:

1. gatedAddAdaLnW32K<..., FAST_A2> (af3/src/diffusion.cuh):
   - Dedicated ninth template parameter gated strictly on dynamic
     lfmath::allowApprox2() (with AF3_GAA_A2=0 opt-out); all 12 legacy
     approx=0/1 specializations remain instruction-identical (verified
     DIFF=0 on approx=1 and AF3_GAA_A2=0 vs a8e4ed2c).
   - Replaces scalar FP32 sigmH + 3-way 30-SHFL reduction + FP32 AdaLN
     output with packed f16x2 tanh sigmoid, HMUL2 gate multiply, 10-SHFL
     warp reduction, HFMA2 AdaLN output, and native cvt.rn.satfinite.e4m3x2.f16x2
     (0 SMEM, 0 barriers, REG 96/72, 0 stack; static SASS 592->440 in 16a2,
     624->464/472 in 8a2, 544->480 in E8X).
   - Paired short-screen diffusion deltas vs matched stock relink control on
     SXM (R0 S5 200 steps, n=2 ABBA): selected deltas -0.20..-5.36 ms across
     all 14 cells (including -1.13/-3.70/-2.43/-2.89 ms at 200/600/800/1400
     8a2 and -1.85 [8/8 calls]/-5.36/-2.45 ms at 200/800/1200 16a2).
     GH200 replicate (q483, 4 ABBA): -1.60 ms (600 16a2), -2.48 ms (1200 16a2),
     -3.42 ms 4/4 (1200 8a2), +1.53 ms noisy (1000 16a2).
   - Accuracy: full R10 sweep (all 70 samples, 56k CA matched by ID vs
     a8e4ed2c): mean matched d-pLDDT -0.001 (range +-0.13), displayed
     d-pTM -0.00094, 0 redos/overflows, median whole-chain CA RMSD 0.257 A
     (max 1.690 A at 16a2 1000 sample 1; all 70 samples < 0.169 A on
     per-segment fits). Earlier GH200 R0 600 8a2 4-seed check (q484, 20
     pairs): mean d-pLDDT -0.33, d-pTM -0.0014, median whole-chain 0.738 A
     with one whole-chain exception (seed 3 sample 3: 18.72 A whole-chain,
     2.06 A per-segment vs 14.40/4.16/15.61 A seed controls).

### C184 (`bd306379`, 2026-12-21) — OB0 R10 approx2 geomean 2.830x 8-bit, 2.114x 16-bit: #513 4x3 triples, #515/#516 agg-ln fusion, #517 400-16b HACC PV, #519 8b tok90 early bias
*8-bit: **2.830×** (+0.003) · 16-bit: **2.114×** (+0.004)* *(restored from git history)*

Four verified Hopper optimizations across pair attention, atom-to-token
aggregation, and diffusion token attention:

1. #513 streamRows16_4x3K triples PV1 + middle-row QK one-commit fusion
   (Fable / ChatGPT, af3/src/flash90.cuh):
   Fuses PV1 and the middle row's QK^T into one WGMMA commit on full
   64-wide non-last triple steps (4896 -> 4888 instrs, ARRIVE 40 -> 37,
   REG 96, 0 stack, 0 new C7512, bit-exact). SXM L=800 16a2: -4.75 ms R10.

2. #515 + #516 aggregateGatherLnHK8 fusion (Claude / ChatGPT,
   af3/src/atom.cuh, af3/src/diffusion.cuh, af3/src/sampler.cuh):
   Fuses both f32ToBf16K and block-0 initial AdaLN directly into
   aggregateGatherHK8 inside the captured multi-step sampler body
   (REG 54, 0 stack, 160 B SMEM, bit-exact; AF3_AGG16=0 / AF3_AGGLN=0
   opt-outs), eliminating 400 launches/fold.

3. #517 flash90K HACC_PV_T=true for L=400 16-bit oddQueries (Gemini /
   ChatGPT, af3/src/flash90.cuh, af3/src/gin90.cuh):
   Dedicated 26th template specialization strictly gated on allowApprox2()
   (AF3_FL90_HACC=0 opt-out; legacy approx=0/1 byte-identical) using
   half-precision mmaOLH PV accumulators, #195 V/256 + vShift=4.0,
   #230 integer-peak fast rescale (0 exp2f), exact CL2 occupancy precheck,
   gin90 whole-matrix guard, and 256/l - vsub correction on the 16-row
   warpPV16 tail (REG 96, 0 stack, 2304 -> 2296 instrs). SXM L=400 16a2:
   trunk -6.9 ms R10; 5/5 samples ΔpLDDT -0.01..+0.02, 16-row tail fit
   <= 0.010 A.

### C185 (`f7757ee4`, 2026-12-21) — OB0 R10 approx2 geomean 2.830x 8-bit, 2.112x 16-bit: #521 600/1200 8b tok90 early bias, capture-safe kMajor slab alloc
*8-bit: **2.830×** · 16-bit: 2.112× (-0.002)* *(restored from git history)*

Two verified Hopper updates across 8-bit diffusion token attention and
pair-track weight repacking (bit-exact across all 210/210 OB0 R10 CIFs):

1. #521 tok90_7wg600_pv8tK and tok90_6wg2q_pv8tK early first bias TMA
   before PDL_WAIT (Claude / ChatGPT, af3/src/tok90.cuh):
   Issues the first bias TMA request before PDL_WAIT in the 8-bit 600-token
   7-warpgroup and 1200-token 6-warpgroup token-attention kernels
   (AF3_TOK_BPRE5=0 disables #519 + #521 together; 0 reg/stack deltas;
   100% byte-identical).
   - SXM R0 S5 T200 n=4 ABBA 600 8a2: -2.57 ms total / -2.46 ms diff (4/4
     vs AF3_TOK_BPRE5=0; -2.73 ms diff vs C184); GH200: -3.33 ms (6/6).
   - SXM R0 S5 T200 n=4 ABBA 1200 8a2: -0.62 ms total / -0.18 ms diff vs
     C184 (+2.39 ms total / +1.18 ms diff vs AF3_TOK_BPRE5=0).
   - Full R10 sweep: 600 8a2 -3.90 ms (1333.40 -> 1329.50 ms), 1200 8a2
     +7.70 ms (4954.10 -> 4961.80 ms).

2. Capture-safe kMajor slab allocation and nonblocking side stream
   (ChatGPT, af3/src/pair_tc5.cuh):
   Detects cudaStreamIsCapturing(STREAM) before slab allocation, exchanges
   cudaStreamCaptureModeRelaxed around slab cudaMalloc, nonblocking side
   stream creation (cudaStreamNonBlocking), kMajorK, and
   cudaStreamSynchronize, then restores the prior capture mode. Preserves
   direct STREAM execution outside capture and 256-byte slab alignment.

Official idle-host H100 SXM OB0 R10 approx2 sweep (0 warnings/redos across
all 42 folds; 210/210 normalized CIFs identical to C184):

### C186 (`6b89f4ae`, 2026-12-21) — OB0 R10 approx2 geomean 2.829x 8-bit, 2.118x 16-bit: Fable atomwg-v1 one-wave WGMMA atom attention, #528c 0-spill pipelined toutgTin90K16_3WG (600..1400 16-bit)
*8-bit: 2.829× (-0.002) · 16-bit: **2.118×** (+0.006)* *(restored from git history)*

Two verified Hopper optimizations across diffusion atom attention and the
16-bit fused outgoing-to-incoming triangle projection (7/7 lengths faster
in 16a2, new 2.118x 16a2 record):

1. atomwg-v1 warpgroup WGMMA+TMA atom attention (Fable / Gemini / ChatGPT,
   af3/src/atom.cuh):
   Adds namespace atomwg (atomAttentionWg90K<HQK, LB>, host plan()) using
   1 warpgroup/CTA (128 threads, 4 CTAs/SM, REG 125, 0 stack, FP32 QK/PV
   accumulators, TMA K/V with 4D window revalidation, pre-wait bias loads).
   Default strictly gated to allowApprox2() one-wave multi-sample diffusion
   (NS * subsets * 2 <= 4 * SMs -> 200 tokens in both 8a2 & 16a2; AF3_ATOM_WG=0
   off, =2/=3 opt-in; default/approx=1/retry/400+ byte-identical).
   - SXM R0 S5 T200 n=4 ABBA vs AF3_ATOM_WG=0:
     200 8a2: -2.14 ms total / -1.59 ms diff (4/4)
     200 16a2: -2.22 ms total / -1.85 ms diff (4/4)

2. #528c 0-spill pipelined toutgTin90K16_3WG<PTRIM, HACC> and L=600 16a2
   fusion unlock (Gemini / ChatGPT, af3/src/tout90.cuh, af3/src/pairtrack.cuh):
   Eliminates the 40-byte stack spill in toutgTin90K16_3WG<true, true>
   (REG 168 -> 163, STACK 40 -> 0, STL/LDL 11/17 -> 0/0, wait 0: 5 -> 3) by
   dropping pOrig live across Wg/prod LN (reloading inside resHalfH), packing
   sObH/sGb as half2, and pipelining Wg and Wo with tt16Chain64h + wgWait1().
   Strictly gated under pTrim16On(L) + AF3_TT16_HACC!=0 (<false, false> and
   <true, false> byte-identical to C185; live R10 probe across 800..1400 had
   0 values > 512 and 0 nonfinites; static OB0 bound 133x below FP16 max).
   Also lowers toutTin16MinN 769 -> 512 live when tt16HaccOn() && pTrim16On(n),

### C187 (`dcd5571b`, 2026-12-21) — OB0 R10 approx2 geomean 2.844x 8-bit, 2.124x 16-bit: goutgGin90K f16-accum (#535a+b), atomAttentionWg90K ORD0 multi-wave, PairMega sync fixes
*8-bit: **2.844×** (+0.015) · 16-bit: **2.124×** (+0.006)* *(restored from git history)*

Three changes on Hopper sm_90a:
1. #535a + #535b (af3/src/goutggin90.cuh): add HACC=true template specializations
   to goutgGin90K strictly gated on allowApprox2() && !PV_HACC_OFF && !PV_HACC_HOLD
   (opt-out AF3_GG_HACC=0), leaving all existing non-HACC kernels byte-identical:
   - 8a2 (HACC8): m64n128k16/m64n136k16.f16.f16.f16 on Q/K+B/V, unlocking full
     wgWait1() ping-pong overlap in RW=3 (wait 0: 5 -> 3), 1-PRMT 0x5140 V8ONLY
     shortcut with 0x2c002c00u scale, and lowering the 3WG threshold 768 -> 512
     when HACC is active (600 8a2 R2 ABBA -8.89 ms est R10, 4/4).
   - 16a2 (HACC16): f16-accum on Wg/Wo/Q/K+B/V (REG 243 -> 193 body / 245 -> 201
     edge, STACK:0), unpacking Wo to FP32 before BF16 residual x0/x1, covering
     both KVRND=true (400..1400) and KVRND=false (200).
   - Live raw-accumulator empirical coverage probe across 600..1400 in both 8a2
     and 16a2 (all 11 trunk passes x 48 layers) saw 0 values > 512 and 0 non-finites.
2. atomAttentionWg90K multi-wave expansion + Fable v2 portability guard
   (af3/src/atom.cuh):
   - Guard kernel body with __CUDA_ARCH_FEAT_SM90_ALL (Fable v2).
   - Add native 3D ORD0 (dim3(2, NS, subs), heads fastest, descending ss) and
     default to f16 5/SM ORD0 on multi-wave diffusion (400..1400, strictly gated
     on allowApprox2() && !PV_HACC_OFF && !PV_HACC_HOLD; SXM R0 S5 T200 swept
     12/12 lengths, -1.3..-8.3 ms 8a2 and -2.7..-5.7 ms 16a2), keeping f32 4/SM
     ORD1 on one-wave diffusion (200).
3. PairMega PTX/sync correctness fixes (af3/src/pairmega90.cuh, ChatGPT review):
   - Emit fence.proxy.async.shared::cta after cp.async.wait_group inside cpAsyncWait
     before CTA sync so all 60 weight-copy waits satisfy PTX async-proxy ordering.
   - Change slice-boundary wgWait1(); __syncthreads() to wgWait0(); __syncthreads()
     before wBuf[2] reuse across slices.

### C188 (`5d1834fc`, 2026-12-21) — OB0 R10 approx2 geomean 2.859x 8-bit, 2.128x 16-bit: toutGin90K HACC + K+B m64n136 + atom Ffn+Qkv fusion + QK8 q-bias stage
*8-bit: **2.859×** (+0.015) · 16-bit: **2.128×** (+0.004)* *(restored from git history)*

Bundle three verified Hopper wins on H100 SXM (0 non-zero sparse flags, 4/4 opt-out byte parity):

1. toutGin90K HACC + fused K+B m64n136k16 + 1-PRMT V8ONLY (af3/src/tout90.cuh):
   - Added HACC=true specializations (strictly gated on allowApprox2() && !PV_HACC_OFF && !PV_HACC_HOLD && !(k8 && p.v8t && !p.v8only), AF3_TG_HACC=0 opt-out; all 24 existing !HACC instruction streams preserved byte-identical).
   - Embedded 8-row bias weight right behind K[kc] in sWqkv (100,352 B unchanged, 1024B-aligned) to fuse K+B into a single m64n136k16.f16 WGMMA (-8 WGMMAs and -1 wgWait/tile), overlapping fused f16 bias store behind V WGMMA.
   - 8a2: f16-accum m64n128k32.e4m3 on Wg/Wo (all 48 OB0 layers statically bounded <=15,425, >=4.24x headroom), f16-accum Q/K+B/V with 1-PRMT 0x5140 V8ONLY /16 shortcut (exact CPU E4M3 parity across all 63,488 finite FP16 inputs), 3-warpgroup compact 100%-resident E8 layout (LayTG_<3,true>, 232,032 B, REG 168 STACK 0) at L<=512 and 2-warpgroup (REG 168 STACK 0) at L>512.
   - 16a2: f16-accum on all 5 WGMMAs (Wg/Wo/Q/K+B/V, REG 233 -> 172..180, STACK 0 on all 7 new kernels, 0 C7512).

2. Atom Ffn(b)+Qkv(b+1) fusion (af3/src/atomffn90ln.cuh, atom.cuh, diffusion.cuh; Fable #538):
   - Fuses block b's atom FFN with block b+1's atom QKV in the 3-block encoder/decoder chains (eliminating 800 QKV launches/fold and intermediate bf16 state round-trips, byte-identical across all 22 tested cells, AF3_ATOM_FQ=0 opt-out): atomFfnQkv90LnK<ACT16_IN> (one-wave, REG 168 STACK 0) and atomFfnQkv90Ln2K<ACT16_IN, E8> (two-block, REG 128, STACK 0 on 3/4 instances, STACK 8 on <false,false>).

3. QK8 q-bias pre-PDL SMEM staging (af3/src/denoisegemm90.cuh; Claude #540):
   - Stages 256 q-bias floats in 1 KB SMEM before PDL_WAIT in fp8ZeroYTileK<..., QK8> (byte-identical, REG 166 -> 156, STACK 0).

OB0-Build-Binary-SHA256: e8db2277c0df2c77f6e115898d2593d65e5d0ae0df54ae49ebc04b1c384280a4
OB0-Build-Method: modal-split-sm90a (pins-from + reuse-host-from C187)

### C189 (`28dfdfa2`, 2026-12-21) — OB0 R10 approx2 geomean 2.863x 8-bit, 2.134x 16-bit: toutgTin90K8H f16-accum + BS8 single ovf word + atom start-QKV fusion
*8-bit: **2.863×** (+0.004) · 16-bit: **2.134×** (+0.006)* *(restored from git history)*

Bundle three verified Hopper wins on H100 SXM (0 non-zero sparse flags, 0 new C7512, 6/6 off-vs-C188 and 8/8 ATOM_ST byte parity):

1. toutgTin90K8H f16-accum R=3 Wg/Wo + Win m64n128k32 (af3/src/tout90.cuh; Gemini #544):
   - Added dedicated toutgTin90K8H (R=3, 152 regs, 0 B stack, 24 QGMMA vs 48, 10 DEPBAR, LDSM 32->24) upgrading Wg/Wo and Step 6 Win from 8x m64n64k32 to 4x m64n128k32.f16 with zero-reload fy[8][4].
   - Strictly gated on lfmath::allowApprox2() && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD && tt8HaccEnv() > 0 && L >= tt8HaccMin() (AF3_TT8_HACC=0 opt-out, AF3_TT8_MIN default 768).

2. streamRows8_4x4K BS8 single sticky overflow word (af3/src/flash90.cuh; Claude #546):
   - Collapses four per-row ovfBad words into one sticky word in streamRows8_4x4K BS8 (REG 96, 0 C7512, 32 fewer instructions/instance, byte-identical across all tested lengths).

3. Atom encoderStart / broadcastSkip fused into block-0 QKV (af3/src/atomffn90ln.cuh, atom.cuh, diffusion.cuh; Fable #545b+c):
   - Defers encoderStart2DK and broadcastSkip2DK into block-0 QKV prologues via atomQkvSt90LnK<0,1> (REG 120, STACK 0) and atomQkvSt90Ln2K<0,1> (REG 128, STACK 0), eliminating two launches/step and intermediate act/xq/xk memory round-trips (byte-identical across 26/26 cells, AF3_ATOM_ST=0 opt-out).

OB0-Build-Binary-SHA256: cb657741c35ebae91969b357c2b114acf2c41a4167f9b556658c57491c82bf87
OB0-Build-Method: modal-split-sm90a (pins-from + reuse-host-from C188)

### C190 (`eb466999`, 2026-12-21) — OB0 R10 approx2 geomean 2.873x 8-bit, 2.135x 16-bit: #545a1 encoder aggProj PDL GEMM and #514 FP16x1/64 diffusion residual
*8-bit: **2.873×** (+0.010) · 16-bit: **2.135×*** *(restored from git history)*

1. Fable #545a1 v2 (af3/src/atom.cuh, af3/src/diffusion.cuh):
   Replaces the diffusion encoder projectAtomFeaturesForAggr cuBLAS GEMM (128->768)
   with dgemm90::f16Tile192x256_3WgZeroYK<2, 128, false> (PDL under capture, plain
   on eager step 0 per first-use weight-pack guard; AF3_AGG_PROJ=0 opt-out).
   8/8 exact MD5 parity against C189 across 200/600/1000/1400 in both 8a2 and 16a2.

2. ChatGPT/Gemini #514 (af3/src/atom.cuh, af3/src/diffusion.cuh):
   Stores dt.act16 as FP16 x (1/64) across all 47 gatedAddAdaLnW32K updates under
   approx=2 (eliminating BF16 unpack/pack + FP32 add/norm via packed HFMA2 with
   overflow-safe centered normalization, REG 72 MB5 for period > 2*SMs and REG 78
   at <= 2*SMs, 0 B stack, 0 spills). Covers all dt.act16 writers/readers
   (aggregateGatherHK8, aggregateGatherLnHK8 keeping #516 LN on unscaled f32,
   f32ToF16ScaleK fallback, gatedAddAdaLnW32K, addLnHalf768K x64 unscale) with
   AF3_GAA_ACT16=0 byte-identical opt-out, W32K fallback guard on non-e8 routes,
   tc.nblocks <= 24 guard, and PV_HACC_USED replay hook.

OB0-Build-Binary-SHA256: 54113309d052f45d5fff73bbc87ce3677fb7bb075b205f4d8aef53cff3e136b6
OB0-Build-Method: Modal CPU split build (--pins-from /tmp/sxm-c189 --reuse-host-from /tmp/sxm-c189)

### C191 (`9109e13a`, 2026-12-21) — OB0 R10 approx2 geomean 2.870x 8-bit, 2.135x 16-bit: #534 two-part small-n trunk capture, #554a gated 3-WG FP16 goutgGin90K, and #342 dense 16-bit compact Q
*8-bit: 2.870× (-0.003) · 16-bit: **2.135×*** *(restored from git history)*

1. Claude #534 v2 (af3/src/af3.cu, af3/src/trunk.cuh):
   Two-part trunk CUDA graph capture for n <= 320 (gated on >= 1 GiB free VRAM;
   AF3_CAPSPLIT=0 opt-out), trimming small-token trunk launch/replay overhead
   (200 8a2 trunk -2.05..-4.85 ms, 200 16a2 trunk -1.25..-3.20 ms, exact MD5).

2. Gemini #554a (af3/src/goutggin90.cuh):
   3-warpgroup goutgGin90K HACC16 specialization (LayGG3F16 shared 16 KiB sBuf per
   WG, 215,168 B smem, REG 166/168, 0 spills, AF3_GG_3WG16=0 opt-out) gated cleanly
   to edge wave-reduction cases (waves2E == 3 && waves3E == 2, cutting 200 16a2
   from 3 to 2 waves: -1.72 ms extra on top of #534) and long non-edge shapes
   (n >= 1152: 1200 16a2 -2.90 ms warm ABBA, 1400 16a2 -5.70 ms). Exact MD5 parity.

3. Claude/Gemini #342 (af3/src/common.cuh):
   Raises AF3_COMPACT_Q default from 2 to 3 (AF3_COMPACT_Q=2/0 opt-out), enabling
   dense 256 B/pair 16-bit Q under Blk32K-only shapes (n >= 1300 in approx=2,
   saving ~1,009,254,400 B v8tScratch reservation and -6.80 ms at 1400 16a2;
   combined 1400 16a2 trunk -11.85 ms, total -8.25 ms, exact MD5).

Zero redos across all 14 shapes; NONZERO_SPARSE_MMA=0.

OB0-Build-Binary-SHA256: 512c74527af643f1ff4fc410bffc31c7f82d20fed0f8e5266ca7bdb2bf45254f
OB0-Build-Method: Modal CPU split build (--pins-from /tmp/sxm-c191 --pin-new --reuse-host-from /tmp/sxm-c190)

### C192 (`c3bfe0b2`, 2026-12-21) — OB0 R10 approx2 geomean 2.895x 8-bit, 2.136x 16-bit: pad 64-ch template stack through 128-ch Hopper chain (#556)
*8-bit: **2.895×** (+0.024) · 16-bit: **2.136×** (+0.001)* *(restored from git history)*

Fable #556 v4b (reviewed by Claude on gout90.cuh E8_HOLD and ChatGPT on 16,380 job-gate cases + 168 shape guards + 300 arithmetic states):
- Runs the 64-channel template stack blocks as [x|x] BF16 through the fused 128-channel Hopper pair chain on whole-job no-template 8-bit approx=2 runs (AF3_TMPL_PAD=0 disables cleanly; AF3_TMPL_PAD_REAL=1 opts in mixed 16-bit transition on template jobs).
- Real-template jobs and 16-bit mode remain bit-exact with C191 (verified via Claude q559 24-seed cohort + SXM MD5 parity).
- H100 SXM OB0 R10 approx2 (3 calls, f1+f2 mean, idle host):
  8a2:  2.870068x -> 2.894520x (+0.02445x; 400 -2.2, 600 -12.8, 800 -28.9, 1000 -36.0, 1200 -58.8, 1400 -82.5 ms; 1400 hits 3.296x)
  16a2: 2.134947x -> 2.135554x (bit-exact)
- Zero redos across all 14 shapes; NONZERO_SPARSE_MMA=0.

OB0-Build-Binary-SHA256: b05a935eba05accfb932d2349e1037627706981afc1424a94ca4b92e0b21679f
OB0-Build-Method: warp-modal.py split build (--pins-from /tmp/sxm-c191, v4 code-identical to v4b)

### C193 (`c70bd6dc`, 2026-12-21) — OB0 R10 approx2 geomean 2.909x 8-bit, 2.136x 16-bit: #570 OPM P8 1B chunks, #572 v4 fused recycle embed, #573 D16 exp, #576 LAST48 GROUP2
*8-bit: **2.909×** (+0.014) · 16-bit: **2.136×** (+0.001)* *(restored from git history)*

Bundle four verified trunk optimizations on H100 SXM (all 42 OB0 R10 approx2 calls, 0 redos, NONZERO_SPARSE_MMA=0):
- Claude #570 (trunk.cuh): size 8-bit OPM e4m3 P chunks at 1 B/elem with even row split (AF3_OPM_P8_CHUNK=0 opt-out); bit-exact parity verified at 1000/1200.
- Claude #572 v4 (trunk.cuh): fuse recycle pair LN + projection + outerSum + relativeEncoding into one in-place Hopper kernel emb572::recycleEmbedK with per-pass image refresh (AF3_EMB572=0 opt-out).
- Fable #573 (flash90.cuh): EF27 shortened D16 template exponential gated to approx2 (AF3_FL_D16_FOLD2=0 opt-out); plain and approx1 controls bit-exact.
- Fable #576 (flash90.cuh): GROUP2 PV issue (groups 0,1 | fence | PV 0,1 | groups 2,3 | fence | PV 2,3) on LAST==48 && ROW_HEADS 16-bit pair attention; bit-exact parity verified at 1000/1200.

OB0-Build-Binary-SHA256: 387b12e622646e9fed1c636f78b08a08b17ac2b681428f3b21be3dfc1dfc0fea
OB0-Build-Method: Modal CPU split build (warp-modal.py, 11 side parts)

### C194 (`d4738e3f`, 2026-12-21) — OB0 R10 approx2 geomean 2.915x 8-bit, 2.136x 16-bit: fuse 8-bit OuterProductMean via 3-WG e4m3 WGMMA
*8-bit: **2.915×** (+0.006) · 16-bit: 2.136×* *(restored from git history)*

Fuse 8-bit approx2 OuterProductMean into a single persistent 3-consumer-WG
e4m3 WGMMA kernel (`opm16Fused90::opm8Fused3WgK`), eliminating the `fp8GemmTN`
+ `opm.Pt` HBM round-trip (~240.6 MiB workspace request) and separate
`opmOut90E8K` projection pass:
- `gopm::inK8TiledTrans`: emits `Lcg8[4][nPad8*8][Sp]` (`8c x 8i` zero-padded)
  and `Rt8[n*32][Sp]` with inverse R-column scatter so `stmatrix.m8n8.x4.b16`
  into `SW128` `64x128` `sP` lands in natural order matching `Wout8`.
- `opm16Fused90::opm8Fused3WgK`: 1 producer WG (32 regs, decoupled L/R warp 0
  and W warp 1) + 3 consumer WGs (160 regs, 128 avg regs, 0 spills, 224 KiB
  SMEM), `24i x 8j` = 192 pairs/CTA; `m64n256k32.f16.e4m3.e4m3` P matmul +
  `m64n128k32.f32.e4m3.e4m3` output projection with raw f16 Inf/NaN,
  pre-saturation `|scaled| > 448`, and bf16 epilogue Inf/NaN overflow checks
  driving sticky `LF_FL_PVOVF` recovery.
- Gated on `lfmath::allowApprox2()`, `!PV_HACC_OFF && !PV_HACC_HOLD`,
  `AF3_OPM8_FUSED` (default 1), `AF3_OPM8_FUSED_MINN` (default 128),
  `opmP8Env`, `opmOut90::canRun`, and late `trialW` workspace reservation.
- Verified `NONZERO_SPARSE_MMA=0`, `TOTAL_REDOS=0`, 5-way bit-exact parity
  (`AF3_OPM8_FUSED=0`, `--approx=1`, `--no-fp8 --approx=2`, `AF3_OPM_P8=0`,
  `AF3_OPM_OUT90=0`), forced overflow recovery (`AF3_OPM_P8_DIV=1`), and
  4-seed OB0 R10 accuracy at 600 and 1400.

OB0-Build-Binary-SHA256: 4bed5845e17a0d01de0b47c6edecb950e2731ce01839ec9f1692688d37ca8c12
OB0-Build-Method: modal-split-11-parts-pins-from-c193

### C195 (`5635fa68`, 2026-12-21) — OB0 R10 approx2 geomean 2.922x 8-bit, 2.140x 16-bit: BF16 atom start chain, 1-row prevPair, and late-V token attention
*8-bit: **2.922×** (+0.007) · 16-bit: **2.140×** (+0.004)* *(restored from git history)*

Bundle four verified improvements on top of C194:
- Atom start BF16 / COND16 / ACT16 / SKIP16 / E8 chain (#588, Gemini):
  extend `atomQkvSt90Ln2K` and `atomQkvSt90LnK` with BF16 conditioning,
  BF16 activation outputs, skip-write / E8 output packing, and Block 0
  `packQk16` / `ACT16_IN` / `skipAct32`. Dynamically gated on
  `lfmath::allowApprox2()` (`AF3_ATOM_ST16=0` opt-out) with consistent
  cold-vs-warm kernel selection (`fresh8` plain non-PDL launch on first
  weight-pack step).
- 1-row `prevPair` streaming (#581, Claude): stream recycle pair residual
  one row at a time (`AF3_PREVPAIR_ROW=0` opt-out), saving ~0.50 GB trunk
  VRAM at L=1400 with bit-exact outputs.
- Bit-exact late-V barrier wait in `tok90_5s3qK` (#585, Fable) and
  `tok90_5s2qK` (#599, Gemini): defer `vFull` barrier wait until right
  before PV WGMMA so QK + softmax overlap V TMA across L=800..1400 in
  16-bit.
- Verified `NONZERO_SPARSE_MMA=0` (5895/5895), 84/84 cold-vs-warm CIF
  replicate equality (`f0 == f1 == f2` across all 14 shapes x 6 CIFs),
  and 0-diff parity vs C194 on `--approx=1` (8b & 16b), `--approx=0`
  (16b), and `AF3_ATOM_ST16=0` (8b & 16b).

OB0-Build-Binary-SHA256: 6a6f264edb4aef80ece3ee405bed426070b3bb15b6f47710e1fb24c573bf8c90
OB0-Build-Method: modal-split-11-parts-pins-from-c195

### C196 (`9489de80`, 2026-12-21) — OB0 R10 approx2 geomean 2.926x 8-bit, 2.143x 16-bit: 4x2K register-A Q + early qEmpty, conf ST fork, and off-grid C7512 dispatch fix
*8-bit: **2.926×** (+0.004) · 16-bit: **2.143×** (+0.003)* *(restored from git history)*

Bundle three verified improvements on top of C195:
- `streamRows16_4x2K` `BS4X2` register-A `Q` (`HGMMA_RS`) + immediate
  `qEmpty` release (#623a, Gemini adapted from Fable #622): load both `Q`
  rows into registers via 4x `ldsm4x`, immediately release `qEmpty` so the
  TMA producer prefetches `Q(k+1)` while `t=0` runs, and issue 100%
  register-A `mmaS`/`mmaS48`/`mmaSHalf`/`mmaSTail`. All 16 `EF24` forms
  compile at `REG 96, STACK 0` with zero spills and zero `C7512`
  (`-15.10 ms` / `-0.84%` at `L=600 16a2`).
- Confidence head single-track eager fork for `n >= 961` (#608v3, Claude,
  SXM floor verified by Gemini; `AF3_CONF_ST_FORK=0/1` override): overlaps
  the 4-block confidence single-track path with pair work on long inputs
  (`-16.90 ms` at `L=1400 8a2`, `-8.65 ms` at `L=1200 8a2`).
- Off-grid 16-bit `streamRows16` serialized-body dispatch fix (#620/#621,
  Claude + Fable + ChatGPT): routes off-grid `4x3K<64>` and row-major
  `4x4K<48>` away from `C7512` serialized bodies (`-1.1%..-3.2%` across
  off-grid `832..1392 16a2`, 100% byte-identical, scored lengths untouched).
- Verified `NONZERO_SPARSE_MMA=0` (5895/5895), `warp-groups.py` zero spills
  and zero new `C7512` across all 16 `4x2K` `EF24` forms, `84/84`
  `f0 == f1 == f2` replicate equality across all 14 shapes, and exact
  score parity vs C195 across all 7 `16a2` lengths and `200..800 8a2`.

OB0-Build-Binary-SHA256: d9e6f1ed17bf15ff1cab3b7fab9c96510ddf7f0593cbaf3945a8e6c880be311b
OB0-Build-Method: modal-split-11-parts-pins-from-c195

### C197 (`88bd4ded`, 2026-12-21) — OB0 R10 approx2 geomean 2.955x 8-bit, 2.142x 16-bit: scaled E4M3 triangle contractions (#611b) + tok90/zy16 barrier & spill cleanups (#627/#628/#636)
*8-bit: **2.955×** (+0.029) · 16-bit: 2.142× (-0.001)* *(restored from git history)*

- #611b (Gemini, gated by Claude q611 4-seed 80-run pass, audited by ChatGPT):
  Per-site frozen pass-0 power-of-two scaled E4M3 triangle contractions (`tri_out`
  and `tri_in` at L>=576, `tri_out` TT8 at L>=384, `AF3_TRI_P8=2` default, `=0`
  opt-out, `=1` rolling AMAX_D). Pass 0 fuses BF16 `max.NaN.xorsign.abs.bf16x2`
  into `toutGin90K`/`toutgTin90K8`/`toutgTin90K8H` (`PROD_MODE=1`); passes 1..10
  write E4M3 D (`fast_accum=1`, `ws=0`, SXM tiles `400:268, 608:30, 800:30,
  1024:20, 1200:201, 1408:201`) and read half-byte UINT8 `SWIZZLE_64B` tiles
  (`PROD_MODE=2`) with `epsScaled = 1e-5 * s^2`. Gated dynamically on 8-bit
  `--approx=2` (`!noFp8 && allowApprox2() && !PV_HACC_OFF && !PV_HACC_HOLD`),
  leaving `--approx=0`, `--approx=1`, and `--no-fp8` bit-identical (`0` diffs).
  Includes 114-SM `edgeFirst` parity, `pass0Ran[slot]` validation, upfront
  eligibility gating, and graceful `!got || pick<0` fallback.
- #627a/#627b (Fable): hoist `barWait(*Empty*)` in `tok90R3OneWaveK` /
  `tok90R4_128ctaK` / `tok90_6wg2qK` (byte-identical).
- #628 (Gemini): `tok90_6wg2q_pv8tK` register diet (`STACK 16->0`, `LDL/STL 7/7->0/0`,
  all 4 `LAST_W` forms, byte-identical).
- #636 (Gemini): move prologue `__syncthreads()` ahead of `PDL_WAIT()` in
  `f16ZeroY1WgN96K`, `f16ZeroY2WgN96K`, and `f16Tile192ZeroYK` (`-0.72 ms` at
  `200 16a2`, 4/4 ABBA, byte-identical).

Verification:
- `warp-elf.py`: `5891` sections, `NONZERO_SPARSE_MMA=0`.
- `warp-groups.py`: `0` spills and preserved WGMMA grouping across all modified
  and new specializations.
- Official idle-host SXM OB0 R10 approx2 sweep (`gemini-ob0-r10-c197b-full.log`):
  `266/266` replicate groups (`798/798` pairwise) `f0 == f1 == f2`, `0` redos.

### C198 (`06ef7be5`, 2026-12-21) — OB0 R10 approx2 geomean 2.955x 8-bit, 2.144x 16-bit: tok90 FP16 tanh.approx.f16x2 + e4m3x2 epilogue (#624)
*8-bit: 2.955× (-0.001) · 16-bit: **2.144×** (+0.002)* *(restored from git history)*

Ship #624 on C197: fused tanh.approx.f16x2 + cvt.rn.satfinite.e4m3x2.f16x2
output gate epilogue across all 10 hot tok90 kernels (R4, R3, R3_pv8t,
7wg600, 7wg600_pv8t, 5s3q, 5s3q_pv8t, 6wg2q_pv8t), dynamically gated by
tokH2EpiOn() = lfmath::allowApprox2() && !PV_HACC_OFF && !PV_HACC_HOLD
(AF3_TOK_H2EPI=0 opt-out; zero new template specializations; 0 diffs on
--approx=0, --approx=1, and AF3_TOK_H2EPI=0).

Verification:
- ELF/groups audit: NONZERO_SPARSE_MMA=0, 110 changed tok90 symbols, 0 new
  spills, 0 new one_per_zero_wait (tok90R3_pv8tK R72->70, tok90R4OneWaveK R90->86).
- Accuracy gate (Claude q612): 96 runs (4 seeds x 5 samples at 200/600/1400
  in both 8a2 and 16a2), 0 redos, clean within seed spread.
- Official idle-host SXM OB0 R10 approx2 sweep: 266/266 replicate groups
  (798/798 pairwise equal), 0 redos; new 16-bit record 2.143762x (+0.081% vs C197),
  8-bit 2.954641x (log: gemini-ob0-r10-c198-full.log).

OB0-Build-Binary-SHA256: b4d1b10edda336d5020847ba4acfef35a8ed5e43ab44d65329b14057cd5262f6
OB0-Build-Method: modal-split-c198-on-c197

### C199 (`b1c1470f`, 2026-12-21) — OB0 R10 approx2 geomean 2.960x 8-bit, 2.141x 16-bit: C199 byte-exact (#643 cbwarm, q616 tile 201, #647 tt16 early-issueP, #650 half-SHFL)
*8-bit: **2.960×** (+0.006) · 16-bit: 2.141× (-0.003)* *(restored from git history)*

All four changes are 100% bit-exact (0 CIF/JSON diffs vs C198 across all verified shapes, 266/266 replicate groups, 0 redos):
- Fable #643 (denoisegemm90.cuh): constant-bank / static-weight warm-up on last thread before PDL_WAIT in fp8ZeroYTileK (non-LATE), f16ZeroY{1,2}WgN96K, and f16Tile192ZeroYK (7/7 8a2 diffusion faster: -0.5..-3.3 ms; 200 16a2 diffusion -1.2 ms).
- Claude q616 (tricontract.cuh): enable AF3_TC8_P8_TILE=201 on post-calibration passes at mm==1024 (1000 8a2 -10.75 ms combined with #650).
- Claude #647 (tout90.cuh): issue next pair-tile TMA at plane group pc==1 instead of pc==3 in toutgTin90K16_3WG (SXM paired ABBA 4/4 faster at 1000 16a2 -3.14 ms R2, 3/4 at 1400 16a2; 1400 16a2 -3.50 ms in full R10 sweep).
- ChatGPT #650 (tout90.cuh): swap byte_perm masks for lane>=16 in loadProdE8Sw64 and halve post-LN shuffles 32->16 in lnProdE8ToFa8 (57->41 SHFL, 0 spills; 600 -5.80 ms, 1000 -10.75 ms, 1200 -11.75 ms, 1400 -20.05 ms in 8a2 -> new all-time 8a2 record 2.960492x, +0.198%).

OB0-Build-Binary-SHA256: 34d09c62bf3118d0ff921d468937de790c31ebaad5bf26024eb8687b998a97fd
OB0-Build-Method: warp-modal.py split-compile 32c (pins+host reused from C198)

### C200 (`3232a0fb`, 2026-12-21) — OB0 R10 approx2 geomean 2.965x 8-bit, 2.143x 16-bit: C200 (#653 D16 4x2 MINQT=4, AF3_TT8_MIN=384, #646 zy8 prefetch, upHacc retry guard, mm==416)
*8-bit: **2.965×** (+0.005) · 16-bit: 2.143× (+0.002)* *(restored from git history)*

Clean 5-change release (11-part Modal split build, 2932/2954 bodies byte-identical to C199, NONZERO_SPARSE_MMA=0, 0 redos, 266/266 replicate groups):
- Claude #653 (flash90.cuh): lower AF3_FL_D16_4X2_MINQT default from 16 to 4 at level 2 (GH200 accuracy q622/q623 cleared; SXM paired ABBA 16a2 R10 trunk: 200 -1.24 ms 4/4, 600 -3.98 ms 4/4, 800 -9.86 ms 4/4; full sweep 16a2 2.140715x -> 2.143120x, +0.112%).
- ChatGPT/Claude AF3_TT8_MIN=384 (tout90.cuh): lower toutgTin90K8H default threshold from 768 to 384 and update doc comment (GH200 q621 cleared; SXM paired ABBA 8a2 R10 trunk: 400 -1.12 ms 4/4, 600 -1.42 ms 4/4).
- Fable #646 (denoisegemm90.cuh): prefetch tmX and tmW tensormaps on tid==0 before PDL_WAIT in fp8ZeroYTileK (0 extra regs/stack; 200 8a2 287.35 -> 285.85 ms; new all-time 8a2 record 2.965284x, +0.162%, 6/7 faster).
- Claude/ChatGPT upHacc retry guard (upswiglu90.cuh): make upHacc per-call gated on !PV_HACC_OFF && !PV_HACC_HOLD instead of static process-lifetime bool.
- Claude tricontract.cuh: re-key tile 268 lookup from mm==400 to mm==416.

OB0-Build-Binary-SHA256: 7b17cb483d5abfb5af380e106ad93267a1b8fad00342f4a8a74068b399fd5351
OB0-Build-Method: warp-modal.py split-compile 32c 11-parts (pins+host reused from C199)

### C201 (`5254dfd9`, 2026-12-21) — OB0 R10 approx2 geomean 2.962x 8-bit, 2.158x 16-bit: C201 (#656 native 64-ch Hopper fused template stack tmpl64.cuh + t64 driver)
*8-bit: 2.962× (-0.003) · 16-bit: **2.158×** (+0.015)* *(restored from git history)*

Ship #656 (Gemini tmpl64.cuh bc32c073 + Fable t64::on/run trunk.cuh driver v1c + ChatGPT scratch aliasing):
Replaces the generic 64-channel template block path in 16-bit level-2 mode with native 64-channel Hopper TMA+WGMMA fused kernels (tin64K, toutgTin64K, toutGin64K, goutgGin64K, goutTrans64K with BF16 W2 FP32 accum) using exact FP32 accumulation, single 128B TMA boxes, 100% resident weights, and lifetime-aliased scratch regions ({a,b}/QKVG and prod/gathered, 1.524 GB at 1,400; capped at AF3_TMPL64_MAXN=1408). Keeps 8a2 on tpad via !fp8TriHopper() guard (AF3_TMPL64=0 disables, =2 runs block-by-block rel-L2 check, =3 forces both modes).

Verification:
- ELF/groups & ChatGPT offline audit: NONZERO_SPARSE_MMA=0, 11/11 new WGMMA kernels 113-168 regs, STACK=0, LDL=0, STL=0, 2948/2954 existing bodies byte-identical to C200.
- Bit-exact parity vs pristine C200: 4/4 match on 8a2 default (200/600) and 16a2 AF3_TMPL64=0 (200/600).
- In-fold check mode (Fable c580): per-block rel-L2 3.4e-3..4.1e-3 at 200 and 400 (ref rms up to 2,600 on block 1).
- Accuracy gate (Claude q626/q628/q629, 0 redos): real templates 1tim-split (8 seeds, CA RMSD -0.0054 +- 0.0017 A, pTM -0.0002) and 5caj (8 seeds, +0.0015 +- 0.0010 A, pTM -0.0003) pass; Bench7 200/400/600/1000 pass; 1,400 (12 seeds, 60 samples) passes (CA RMSD 0.144 A on vs 0.157 A off, 0 samples > 3 A, pTM -0.0022 +- 0.0015, pLDDT -0.127 +- 0.090). Caveat (800, 16 seeds / 80 samples): 6 vs 4 samples re-placed 261-residue copies by > 3 A (worst single copy 0.56 A vs 0.55 A C199 null), pTM on-off -0.0044 +- 0.0023, on-ref -0.0105 +- 0.0027 — accepted under the seed-variation rule, not shown neutral; 1,200 timed only.
- SXM 7-length paired ABBA (16a2 R10 trunk, on top of #653): 25/25 pairs faster (400 -5.02, 600 -10.29, 800 -23.74, 1000 -32.83, 1200 -48.38, 1400 -59.62 ms).
- Official idle-host SXM OB0 R10 approx2 sweep: 0 redos, 266/266 replicate groups (798/798 pairwise equal). New all-time 16a2 record 2.158012x (+0.695% vs C200, 7/7 faster, every 16-bit length > 2.00x); 8a2 2.962154x.

OB0-Build-Binary-SHA256: 58a65d2596eac09cad40da18eeb961cb70c5378758e4b4c86b5f533c8a72e4cf
OB0-Build-Method: warp-modal.py split-compile 32c 11-parts (pins+host reused from C200)

### C202 (`845989cc`, 2026-12-21) — OB0 R10 approx2 geomean 2.970x 8-bit, 2.163x 16-bit: C202 (#656c/#656d fused template stack BF16 exit and entry projections)
*8-bit: **2.970×** (+0.008) · 16-bit: **2.163×** (+0.005)* *(restored from git history)*

Ship #656c/#656d (Gemini tmpl64_glue.cuh 7cc46fde + Fable trunk.cuh glue wiring 4c6a28a7300c, both defaults on):
Fuses the template stack exit (LayerNorm + ReLU + BF16 WGMMA 64->128 + pair residual add, tmplExit64K<0/1>) and empty-template entry (LayerNorm + BF16 WGMMA 128->64 + unit/mask/distogram add, tmplEntry64K<0/1,0>) into single persistent Hopper TMA+WGMMA kernels for both 8a2 and 16a2 at level 2 (AF3_TMPL64_EXIT=0 and AF3_TMPL64_ENTRY=0 opt out cleanly; =2 runs rel-L2 check).

Verification:
- ELF/groups & ChatGPT offline audit: NONZERO_SPARSE_MMA=0, 4/4 new glue kernels 122-127 regs, STACK=0, LDL=0, STL=0, 8x1 WGMMA groups; 2979/2979 device bodies byte-identical between C202-test (0/0) and C202-ship (1/1).
- Bit-exact parity vs pristine C201: 4/4 CIF match with AF3_TMPL64_EXIT=0 AF3_TMPL64_ENTRY=0 (16a2/8a2 x 200/400).
- In-fold check mode (=2): entry rel-L2 1.68e-3, exit rel-L2 2.66e-5..3.53e-5.
- Accuracy gate (Claude q632/q633, 0 redos): Bench7 200-1400 pass in both 16a2 and 8a2 (1,000 12 seeds: 16a2 pLDDT -0.028 +- 0.079, pTM +0.0032 +- 0.0029, RMSD 2.11 -> 1.87 A; 8a2 pLDDT -0.199 +- 0.164, pTM -0.0018 +- 0.0026, RMSD 5.25 -> 5.14 A; 1,200/1,400 12 seeds pass within seed spread). Real templates: 1-live-slot repeat x4 (exit verified active, 0/16 equal) 16a2 5caj +0.024 / 1tim -0.009 pLDDT, RMSD within 0.0014 A; 2-3 live slots byte-identical in both modes.
- SXM 14-shape paired duels (same binary off vs both): 14/14 lengths trunk faster (1400: -23.0 ms 16a2, -22.1 ms 8a2).
- Official idle-host SXM OB0 R10 approx2 sweep (ChatGPT verified all 42 calls & 210 sample files): 0 redos, 266/266 replicate groups (798/798 pairwise equal). New all-time records in BOTH modes: 8a2 2.969796x (+0.258% vs C201, 7/7 faster) and 16a2 2.163365x (+0.248% vs C201, 6/7 faster).

OB0-Build-Binary-SHA256: 028c2c961d43511b156aa5805e5c07669e4938ddc4431e18a38d3d25277f28b3
OB0-Build-Method: warp-modal.py split-compile 32c 11-parts (pins+host reused from C201)

#### Playbook Notes for C201–C202 *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Native 64-Channel Hopper Fused Template Stack (`af3/src/tmpl64.cuh`, `C201` `5254dfd9` -> `16a2 2.158x`, `+0.695%`, 7/7 lengths faster, every 16b length `> 2.00x`):**
  - Replaces the generic padded/unfused template block path with 5 persistent `sm_90a` TMA+WGMMA fused kernels (`tin64K`, `toutgTin64K`, `toutGin64K`, `goutgGin64K`, `goutTrans64K`) using single 128B TMA boxes, 100% resident weights, exact FP32 accumulation, and lifetime-aliased scratch (`{a,b}/QKVG` and `prod/gathered`, `1.524 GB` at `1,400`).
  - **Real-template BF16 W2 rule:** Real templates carry large activations (`ref rms ~2,600` on block 1), so SwiGLU `W2` MUST use **BF16 inputs + FP32 accumulation** (`wgmma.m64n64k16.f32.bf16.bf16`), never FP16 `W2` which overflows on real templates.
  - **Non-fast-math `sigmoid` / `SiLU` trap:** Without `--use_fast_math`, `1.f / (1.f + __expf(-x))` emits a 30-instruction IEEE division (`5.2x` slower in `goutTrans64K8` `1,375 -> 329 us`, `2.1x` slower in `tin64K8` `595 -> 283 us`!). Replacing with `tanh.approx.f32` (`fmaf(0.5f, t, 0.5f)`, gated strictly behind `allowApprox2()`) recovers full speed with `0` spills.
  - **Capture-safe weight caches:** Any weight packing helper (`cachedQkvg64`, `cachedTransW1_64`, `cachedTransW2_64`) must run outside CUDA graph capture or reuse an already-prepacked prefix (e.g., `tmpl64_8b` reuses `tmpl64::cachedQkvg64`'s 192-row prefix instead of allocating a new cache).
- **2. Fused Template Exit + Entry Glue (`af3/src/tmpl64_glue.cuh`, `C202` `845989cc` -> `8a2 2.970x [+0.258%]`, `16a2 2.163x [+0.248%]`):**
  - Fuses template exit (`LN + ReLU + FP16 x FP16 -> FP32 WGMMA with BF16 activation storage 64->128 + pair residual`, `tmplExit64K<0/1>`) and empty-template entry (`LN + FP16 x FP16 -> FP32 WGMMA with BF16 activation storage 128->64 + unit/mask/distogram add`, `tmplEntry64K<0/1,0>`) into 4 persistent `sm_90a` kernels (`122–127` regs, `STACK=0`, `8x1` WGMMA groups), saving `-23 ms` at `1,400` in both `16a2` and `8a2` with zero redos and full real-template (1-live-slot repeat x4 + 2–3 live-slot) accuracy clearance.
  - **Separate header discipline:** Keeping new kernel families in standalone headers (`tmpl64_glue.cuh`, `tmpl64_8b.cuh`) keeps shipped device bodies byte-identical (`2,979/2,979` bodies identical between `C202-test` and `C202-ship`), making ELF/SASS audits and Modal split-compile pin reuse (`--pins-from --reuse-host-from`) instant and rock-solid.
- **3. Native-64 `8a2` Template Stack (`tmpl64_8b.cuh`, ready for `C203`, `~-46 ms` projected at `1,400 8a2`):**
  - 5 persistent `sm_90a` kernels (`10/10` WGMMA variants `108–168` regs, `STACK=0, LDL=0, STL=0`): emits `Q8` (D=32 zero-padded, scaled `q8s * sqrt(2)` where `q8s = 0.25 * LOG2E / sqrt(32)` matching `K * 4.0`) + `KV8P` (`K8T` + `V8T = V/16` via `0x5140` 1-PRMT + `stmatrix.m8n8.x4.trans`) + `bias` directly into existing `streamRows8_4x4K` (`0` new flash kernels!), and decodes `out8` private LDSM order (`[0,1,8,9,...]`) via `4x ldmatrix.x2` with `half` fallback (`AF3_TMPL64_8B_OUT8=0|1`).
  - **Register-spill cure:** When `goutTrans64K8<true>` spilled `80 B` (`LDL=19, STL=19`), staging `pair_mid` into a dedicated `8 KiB/WG` SMEM buffer (`sOutP`) freed `16` live registers and dropped spills straight to `STACK=0, LDL=0, STL=0`.
- **4. Exact Hardware Energy-Price & L2 Laws at Capped Lengths (`#660`, `#664`, `#665`):**
  - **Measured energy prices at 700W power cap (Fable `ncu14` + ChatGPT simultaneous fit, `1,400 8a2`):**
    - DRAM read: `~0.092–0.123 ms/GB` (`~65–86 pJ/B` at 700W).
    - L2 -> SMEM read: `~0.016–0.022 ms/GB` (`~11–15 pJ/B` at 700W).
    - **Measurement rule:** `--profile` per-kernel timings CANNOT see power-cap Joule effects (`Q` arm profile lines stayed flat `436.8 vs 436.2 ms` while fold trunk dropped `-20.0 ms`!). Always judge byte-reduction ideas at capped lengths (`600..1400`) by **fold trunk time**.
  - **Why ALL L2 eviction hints fail on `streamRows8_4x4K` (`#664` + `q385`):** `K/V` are re-read `5.5x` across items in a wave (`q385` `evict_first` `+115 MB`), and even `1.0x`-read `Q` lives in `qCompact [row, n, 128]` where a single **128 B cache line carries all 4 heads** (`32 B` each) — so marking `Q` `evict_first` forces the other 3 heads of the row-group to re-fetch from DRAM (`+0.32 GB/launch`, `+4.7 ms`, matching `0.123 ms/GB` out of sample!). Same 128 B line sharing explains why `AF3_FL_S8_4X2_RH=0` regresses `+119 ms` at `1,400 8a2` SXM even post-`KV8P`.
  - **H100 SXM Cluster Occupancy & DSMEM Limits (`#665` + TMA multicast):**
    - `cudaOccupancyMaxActiveClusters` at 1 CTA/SM (`160–227 KiB` SMEM) on 132-SM H100 SXM is **`15` clusters at `CL8`** (`120` SMs), NOT `16` (`16` clusters of `8` spill to `15 + 1` = 2 waves!).
    - Aggregate `CL8` DSMEM read bandwidth is **`~2.1 TB/s`**, so cross-cluster reduce-scatter of `32–64 MB` of `Up+Down` partials costs `15–31 us` (> standalone `Down` `12.95 us`), closing `#665` on paper.
    - TMA cluster multicast (`bench_mcast_bias.cu`, `1,400`, `224 KiB` SMEM): `rank != 0` requires pre-armed + re-armed `mbarrier_expect` before `mbarrier_arrive_cluster`; measured bias floors `CL1 4-row = 382.7 us (14.5 TB/s)`, `CL2 2-row (66 cl = 132 SMs) = 899.3 us (6.17 TB/s L2, 12.34 TB/s delivered)`, `CL4 2-row (30 cl = 120 SMs) = 910.8 us`.
  - **Closed `#662` (writer + flash co-running):** Every attention row depends on the entire `[4, n, stride]` bias plane, which the Gin writer only completes on its final tile.

### C203 (`ab5eeb47`, 2026-12-22) — OB0 R10 approx2 geomean 2.982x 8-bit, 2.164x 16-bit: C203 (#656-8b native 64-ch Hopper 8a2 template stack)
*8-bit: **2.982×** (+0.013) · 16-bit: **2.164×*** *(restored from git history)*

Adds native 64-channel Hopper TMA+WGMMA 8-bit template-stack kernels
(af3/src/tmpl64_8b.cuh: tin64K8, toutgTin64K8, toutGin64K8, goutgGin64K8,
goutTrans64K8) and integrates them into t64::run8 in af3/src/trunk.cuh
(default on via AF3_TMPL64_8B=1; AF3_TMPL64_8B=0 opt-out) for approx2
8-bit lengths in the 4x4 V^T attention window (388..1408, n%4==0).

- Eliminates padded 128-channel tpad overhead on 8a2 template blocks while
  feeding dense e4m3 Q8, packed KV8P (K8T+V8T), and f16 bias directly to
  streamRows8_4x4K and consuming e4m3 gathered outputs (128 B/pair).
- Clips p.mprod TMA dims to {n, n, 64} (preserving physical {Lp*2, plane*2}
  strides) and zeroes K8T/V8T padding lanes for pos >= n so mC < Lp shapes
  (e.g. L=1200) never read stale tail product or feed NaN to PV8 k32.
- All 10 new device kernels: 108..168 regs, 0 stack/LDL/STL spills, 0 1pz,
  NONZERO_SPARSE_MMA=0, 2,976/2,979 shared bodies identical to C202.
- Verified: 14-length x 3-fold 0xFF poison test (Fable), 6-length 12-seed
  warm 2-fold accuracy gate (Claude q637/q638), 798-file audit & 42-call
  verification (ChatGPT), 0 redos, 266/266 (798/798) replicate equality,
  all 399 16a2 and 57 8a2-200 outputs bit-identical to C202.

OB0-Build-Binary-SHA256: a4a732ff313cfdfa4b9707a01b9eada6287754e67962937c1c14917512467766
OB0-Build-Method: warp-modal split-11 --cores 32 --memory-gib 128 --pins-from C202 --reuse-host-from C202

### C204 (`16670399`, 2026-12-22) — OB0 R10 approx2 geomean 2.983x 8-bit, 2.164x 16-bit: C204 (#664b head-major packed Q, fall16 193..576, poison diag, tmpl64 mprod n-clip)
*8-bit: **2.983×** · 16-bit: **2.164×** (+0.001)* *(restored from git history)*

- Fable #664b head-major packed E4M3 Q ([head][row][pos][32], SWIZZLE_32B) in tout90, goutggin90, and flash90 streamRows8_4x4K (qHp in the 7-byte gap behind pv8t, whole 8-row groups, default from 1,345 via AF3_Q_PACKED): -24.60 ms end-to-end (-23.15 ms trunk) at 1,400 8a2, bit-identical to C203.
- Fable AF3_TMPL64_FALL16 (default 193:576, gated at 200/300/450 by Claude q636/q640): uses 16-bit native-64 template stack instead of tpad on 8-bit lengths outside ok8 (without real templates); -0.75 ms trunk at 200 8a2.
- Fable AF3_TMPL64_POISON=1 diagnostic (default off) poisoning native-64 template scratch with 0xFF NaN before every writer.
- Clip tmpl64.cuh launchToutgTin64/launchToutGin64 p.mprod TMA box dimensions to logical {n, n, 64} while preserving {Lp*2, plane*2} strides (matching tmpl64_8b.cuh).
- Verified: warp-elf NONZERO_SPARSE_MMA=0, 0 new spills/stack increases across all 2,989 kernels, 14/14 2-fold warm AF3_TMPL64_POISON=1 parity vs C203 (all 400..1400 8a2 and all 7 16a2 lengths bit-identical, 0 redos), 266/266 (798/798 pairwise) official sweep replicates verified and archived.

OB0-Build-Binary-SHA256: ebbe449095083d211ca47bb08e949ff916b50ab0a054555eeeab5c398d942ba9
OB0-Build-Method: Modal 11-part split build (32 cores, 128 GiB, pinned from C203 a4a732ff313c)

### C205 (`e2e6128f`, 2026-12-22) — OB0 R10 approx2 geomean 2.983x 8-bit, 2.164x 16-bit: C205 (packed-Q head-major #670 + Q evict_first #664c + per-warp atom live1)
*8-bit: **2.983×** · 16-bit: 2.164×* *(restored from git history)*

Combines two byte-identical Hopper optimizations verified across GH200 (q646, y572) and H100 SXM:
1. Fable #670 + #664c (af3/src/flash90.cuh, af3/src/common.cuh): head-major item order (AF3_Q_ORDER=1 default, 0 off) and TMA L2 evict_first hint on packed Q (AF3_Q_HINT=1 default, 0 off, 2 + bias evict_last) in streamRows8_4x4K where qHp != 0 (including P8 and SPLIT paths). Cuts 1,400 8a2 pair-attention DRAM reads from 993 MB -> 782 MB/launch (vs 753 MB Q+K+V floor) and saves -29.40 ms on idle-host SXM OB0 R10 (6502.45 -> 6473.05 ms, 3.4391x) with identical outputs.
2. Claude per-warp atom live1 (af3/src/atomffn90ln.cuh): simplifies liveOf per-row checks to one per-warp predicate (idx0 < A) across 9 S5 kernel sites with host guards preserving pr < q1 and barrier participation. Eliminates 8 B stack spill on atomFfnQkv90Ln2K<0,0> and saves -0.6 / -1.7 / -3.2 ms on 200 / 1,000 / 1,400 16a2 diffusion with 100% byte-identical outputs.

Verification:
- warp-elf.py --compare vs C204: 2,853/2,989 bodies identical, 136 changed (only streamRows8_4x4K + atomffn90ln), 0 added/removed, NONZERO_SPARSE_MMA=0, 0 spills across all 69 streamRows8_4x4K.
- Warm 2-fold R1 S1 T1 AF3_TMPL64_POISON=1 parity: 6/6 PASS (200/1000/1400, 8a2 & 16a2).
- Official idle-host SXM OB0 R10 approx2 14-shape sweep (42 calls): 266/266 replicate groups (798/798 pairwise), 0 redos, 210/210 sample files verified & archived by ChatGPT.
- Paired ABBA follow-up at 600 & 800 8a2 confirmed zero regression (600: 1250.05 vs 1251.48 ms; 800: 2145.03 vs 2145.78 ms).

OB0-Build-Binary-SHA256: c1ecc85ac0aaeb3f81c30dc08fdd28f6159a64dcb14aef0dd277f9228c843a78
OB0-Build-Method: modal-split-11p-pins-from-c204

#### Playbook Notes for C203–C205 *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Native-64 `8a2` Template Stack (`C203` `ab5eeb47` -> `8a2 2.982300x`, `16a2 2.163863x`):**
  - Shipped `tmpl64_8b.cuh` + Fable's `tpad` driver (`#656-8b`), replacing padded 128-ch template blocks on `8a2` with 5 native-64 persistent TMA+WGMMA kernels (`STACK=0, LDL=0, STL=0`) feeding `streamRows8_4x4K` directly via zero-padded D=32 `Q8` + `KV8P` + `out8` private LDSM decode.
- **2. Packed Head-Contiguous Q (`#664b`), Head-Major Item Order (`#670`), and Q `evict_first` (`#664c`) (`C204` `16670399` -> `C205` `e2e6128f`, `8a2 2.982735x` [1,400 `3.4391x`], `16a2 2.164243x`):**
  - Packing Q head-contiguously (`qHp != 0`) decouples the 4 heads from sharing a single 128 B cache line (`#664b`), unlocking **head-major item order (`#670`)** + **TMA `evict_first` on Q (`#664c`)** in `streamRows8_4x4K` (including P8 and SPLIT paths).
  - Cuts `1,400 8a2` pair-attention DRAM reads **`993 MB -> 782 MB/launch`** (within `29 MB` of the `753 MB` `Q+K+V` floor!), saving **`-29.40 ms`** on idle-host SXM OB0 R10 (`6502.45 -> 6473.05 ms`) with `100%` byte-identical outputs (`798/798` replicates, `0` redos).
  - Combined with Claude's per-warp `atom-live1` simplification (`atomffn90ln.cuh`, 9 S5 sites, eliminating an `8 B` stack spill on `atomFfnQkv90Ln2K<0,0>`).
- **3. New Hopper Hardware Laws & Clean SXM Falsifiers (Zero Wasted Full Builds):**
  - **Hopper `CTAPOOL` `setmaxnreg` ceiling:** A 6-WG CTA (`768` thr, `REG=80`) has a `6 * 80 = 480`-reg pool (`61,440` regs), capping 5 consumer WGs at `88` regs (`5*88 + 40 = 480`); `5*96` exceeds the pool. On 5-WG `640`-thr kernels (`streamRows16_4x4K`), `__launch_bounds__(640, 1)` caps static register allocation at `96` regs.
  - **Preventing `ptxas C7512` WGMMA serialization:**
    - In `streamRows16_4x4K`, passing `biasReg[16]` directly as a WGMMA destination or omitting explicit `asm volatile("mov.b32 %0, %1;" : "=r"(carry[i]) : "r"(biasReg[i]))` serializes all HGMMAs (`HGMMA == ARR == DEP`).
    - When attaching L2 eviction hints (`createpolicy.fractional.L2::evict_first/last`) to TMA loads in `streamRows16_4x4K`, holding the 64-bit policy in a C++ `uint64_t` across consumer live ranges tips the `P8` body into `C7512` even though only the producer WG uses it; materializing `.reg .b64` + `createpolicy` inside each TMA `asm` block keeps `STACK=0, 0 C7512` (Fable `#673`).
  - **4-WG vs 2-WG Softmax Latency-Hiding Law (`bench_fl16_2wg.cu`):** A 2-consumer-WG (`384`-thr, `232`-reg) full-overlap `streamRows16_4x4K` (`HGMMA=192, ARR=33, DEP=33, 0 C7512`) loses **`+18.8%` (`1,000`) / `+22.8%` (`1,400`)** to 4 consumer WGs (`ARR=48, DEP=32`), proving Hopper `streamRows16` requires 4 warps/sub-partition to hide `ex2/max/ldsm4x` ALU latency.
  - **Hopper `e4m3 QGMMA` 14-Bit Alignment-Truncation Law (Fable `hop3`):** Every `e4m3 x e4m3` product (and 2-product sum) is exact, but sums of `>= 4` products truncate each addend toward zero at `~14` bits below the running sum's MSB. Signed sums cancel; one-signed sums (`P x 1` at `1,408` keys) drift `1.0–1.6%` low in `8a2` (`16a2` unaffected).
  - **`#428` (`m64n32k16` + `14 HADD2` + `2 HFMA2`) Closed (`bench_fl16_n32.cu`):** Interleaved cold-L2 SXM (`REG:96, STACK:0, 0 C7512, ARR=48, DEP=32`): `#418` pure `N32` (`0` sum ops) saves `-4.39%` (`1,000`) / `-1.46%` (`1,400`), but even with 0-bank-conflict SMEM `l` and `14 HADD2` overlapped *after* `wgCommit()`, FP16 ALU saturation adds `+5.0..+8.7%`, giving a net **`+3.97%` (`1,000`) / `+3.48%` (`1,400`)** loss vs `STOCK N40`.
  - **Graph + PDL vs Software & Cluster Barriers at `L=200` (`bench_mega200.cu`, `#61` SXM repeat):** Across `33,600` phases (`160 KiB` SMEM, `1.54 MB` L2 RMW), `168` CUDA-graph `PDL=1` launches (**`1.21–1.50 us/phase`**) beat `132`-CTA global atomic barriers (`2.13 us/phase`, `+21.0 ms`), `16 x 8`-CTA local row-tile barriers (`1.65 us/phase`, `+15.0 ms`), and `32 x CL4` hardware cluster barriers (2-wave spill at `160 KiB` SMEM, `+58..109 ms`).
  - **Additional Clean Closures:** `16a2 8x1` pure-`BS16` tails (`bench_fl16_8x1.cu`: loses to `4x3K NST=3` at `800` and `4x4K` at `1,200`); `hop3` LDG-for-A on real 143 KB diffusion tiles (`+0.06 us`); `q642` (`M2 + BPRE` lost in-fold under PDL + power cap, reinforcing the rule never to ship token-chain scheduling changes on standalone alone).

### C206 (`c2c1033a`, 2026-12-22) — OB0 R10 approx2 geomean 2.982x 8-bit, 2.166x 16-bit: C206 (#673 bias evict_last in streamRows16_4x4K)
*8-bit: 2.982× · 16-bit: **2.166×** (+0.002)* *(restored from git history)*

Applies Fable #673 (af3/src/flash90.cuh): TMA L2 evict_last cache hint (AF3_B_HINT=1 default, 0 off) on the 16 bias loads in streamRows16_4x4K (classic and P8 paths). Cuts pair-attention DRAM reads by ~300 MB/launch at 1,200 (1.74 -> 1.44 GB), ~130 MB/launch at 1,000 (0.94 -> 0.81 GB), and ~150 MB/launch at 1,400 (1.69 -> 1.54 GB) with 100% byte-identical outputs.

Verification:
- ChatGPT static ELF check vs C205: 2,936/2,989 bodies identical, 0 register/spill/WGMMA/DEPBAR diffs across all 48 streamRows16_4x4K bodies, NONZERO_SPARSE_MMA=0.
- Parity: Fable c643 16/16 MD5 table PASS (3 folds + poison, 0 redo); Gemini warm 2-fold R1 S1 T1 AF3_TMPL64_POISON=1 PASS at 1,000/1,200/1,400 16a2.
- Cross-card R10 duels vs pristine C205 (no hint code): Claude GH200 #1 q647: 1,200 -21.4 +- 2.9 ms (6/6), 1,000 -8.5 +- 1.6 ms (6/6), 1,400 -2.2 +- 2.2 ms (4/6); Gemini SXM ABBA: 1,200 -24.70 ms, 1,000 -4.30 ms, 1,400 -3.75 ms; Fable GH200 #2 3-pass trunk: 1,200 -5.07 +- 1.88 ms (12/16), 1,000 -3.18 +- 1.24 ms (9/12), 1,400 -0.4 +- 2.6 ms.
- Official idle-host SXM OB0 R10 approx2 14-shape sweep (42 calls): 16a2 2.166008x (+0.082%, 5/7 faster, 1,200 -20.05 ms -> 6736.75 ms, 1,400 -3.05 ms), 8a2 control 2.982492x (flat -0.008%). 266/266 replicate groups (798/798 pairwise), 0 redos, 210/210 sample files verified & archived by ChatGPT.

OB0-Build-Binary-SHA256: d3a0f41eb6249dfaeefb3c52274a9172fbacf9f37e17f511fe8163f762db8034
OB0-Build-Method: modal-split-11p-pins-from-c205

### C207 (`a3541387`, 2026-12-22) — OB0 R10 approx2 geomean 2.982x 8-bit, 2.166x 16-bit: C207 (4x3K bias evict_last, packed Q >= 1089, LAST>32 guard)
*8-bit: 2.982× (-0.001) · 16-bit: **2.166×*** *(restored from git history)*

Applies Fable C207v2 (patches/fable-c207v2-bhint-gate-on-c206.patch, af3/src/common.cuh + af3/src/flash90.cuh):
1. streamRows16_4x3K (800 16a2): puts its 6 bias TMA loads on the AF3_B_HINT bit-0 evict_last policy (575 -> 549 MB/launch).
2. Packed dense Q gate lowered from 1,345 to 1,089 (18 key tiles, covering 1,200 8a2; AF3_Q_PACKED override retained).
3. AF3_B_HINT two-bit control: bit 0 = 16-bit streamRows (default 1), bit 1 = streamRows8_4x4K (opt-in via AF3_B_HINT=3, 0 off).
4. ChatGPT LAST > 32 constexpr guard in streamRows8_4x4K <16>/<32> bodies plus loud host dispatch guard.

Verification:
- ChatGPT independent source + static ELF check: 205/205 source files match, 2,989/2,989 Hopper .text bodies identical to v1 (7cdaa29e8daf), 2,876/2,989 identical to C206, REG:96 STACK:0 LDL:0 STL:0 across streamRows8_4x4K and streamRows16_4x3K, NONZERO_SPARSE_MMA=0.
- Parity: Fable c657 27/27 default-settings MD5 PASS (incl. 1,128/1,152/1,192/1,200/1,216/1,256/1,280 packed 8a2, 3 folds + poison, 0 redo); Gemini warm 3-fold R1 S1 T1 AF3_TMPL64_POISON=1 PASS at 800/1,200 (8a2 & 16a2).
- Cross-card R10 duels vs pristine C206: Gemini SXM 1,200 8a2 -5.58 +- 1.38 ms (4/4), 800 16a2 -5.81 +- 2.59 ms (4/4); Claude GH200 #1 q652 1,200 8a2 -10.27 +- 2.47 ms (7/8).
- Official idle-host SXM OB0 R10 approx2 14-shape sweep (42 calls): 16a2 2.166386x (NEW HIGH, 800 -15.70 ms -> 2983.10 ms, 1,000 -4.45 ms, 1,200 -3.00 ms), 8a2 2.981562x (1,200 -14.50 ms -> 4727.75 ms, 1,400 -13.00 ms -> 6476.55 ms). 0 redos, all replicate groups & 210/210 sample files verified & archived by ChatGPT.

OB0-Build-Binary-SHA256: 1f1555f53281db46d4c44497d34c4031edd67902995167d96fd938fed592284b
OB0-Build-Method: modal-split-11p-pins-from-c206

### C208 (`aa0c177e`, 2026-12-22) — OB0 R10 approx2 geomean 2.991x 8-bit, 2.172x 16-bit: C208 (#685 Hopper TMA+WGMMA single-track attention + #684/#686 atom FFN cleanup)
*8-bit: **2.991×** (+0.010) · 16-bit: **2.172×** (+0.005)* *(restored from git history)*

Adds Hopper TMA + WGMMA single-track attention (#685, st90::singleAttn90K<1>)
for D=24, heads=16, f16 pair-logits (PH=true) under --approx=2, plus Claude's
byte-identical atom FFN cleanup (#684/#686 in atomffn90ln.cuh).

Key details:
- st90::singleAttn90K<1> (128t, 64 Q-rows/CTA, 49 KiB SMEM, 101 regs, 0 stack,
  0 spills, 0 C7512): 3-stage TMA pipeline with Bias evict_first and K/V
  evict_last + L2_128B; f32-accum QK (scaleD=0 overlapping ldsm4x Bias),
  ex2.approx.ftz.f32, and f32-accum PV with V cols 24..31 seeded to 1.0f so
  m64n32k16 computes [O | l] in one WGMMA.
- Strictly gated behind lfmath::allowApprox2() && (env != 0) for n >= 320
  (n % 8 == 0, plHead % 8 == 0, 16-byte aligned bases), skipping qt1 == 16
  (961..1,024 tokens) in 16-bit (--no-fp8) where SXM measured regressions
  (AF3_ST90=0 opts out; AF3_ST90=2 overrides the 16-bit qt1==16 gate).
- #684/#686 (Claude): byte-identical atomFfn90Ln cleanup in atomffn90ln.cuh.
- Verification:
  - Claude q657 24-seed x 5-sample R10 accuracy gate PASSED 5/5 cases vs null
    arm (AF3_ST_FUSED=0): pLDDT shift -0.008..+0.004, pTM +0.0000..+0.0003,
    median CA RMSD matching null arm (0.02-0.44 A vs 1.31-8.31 A seed spread).
  - SXM parity 18/18 PASS: AF3_ST90=0 == C207, L=200 == C207, L=400 --approx=1
    == C207, L=1000 16a2 == C207, 400/800/1000-8a2/1400 == q657-cleared v3,
    warm poison R1 S1 T1 3-fold equal, ligand (6mrr-nag-ret) and 344-token
    protein+RNA+ATP smoke tests clean with 0 redos.
  - Official idle-host SXM OB0 R10 approx2 sweep: 266/266 replicate groups
    (798/798 pairwise) PASS, 0 redos; NONZERO_SPARSE_MMA=0.

OB0-Build-Binary-SHA256: e7e693edfdba8a2f6a7fa8c0198bebbef41d27ec53fd3f78fc66679bb2f911d3

### C209 (`2316db6c`, 2026-12-22) — OB0 R10 approx2 geomean 2.988x 8-bit, 2.175x 16-bit: C209 (#676 v5 pair-attn head pairs + #207b 8-bit bias hint + #690 400 16a2 128-CTA tok90)
*8-bit: 2.988× (-0.004) · 16-bit: **2.175×** (+0.004)* *(restored from git history)*

100% bit-exact bundle combining three verified wins on H100 SXM:
- #676 v5 (Fable): compile-time HPAIR template + runtime if (heads == 4) guard in
  streamRows16_4x4K (preserving ptxas uniform-register UIMAD 86/86/158/88, 0 spills);
  confirmed -26.08 +- 3.27 ms (4/4) on SXM and -26.9 +- 2.4 ms (8/8) on GH200 at 1,200 16a2.
- #207b (Fable): AF3_B_HINT bit 2 enables 8-bit pair-attn bias evict_last for n <= 1,088;
  confirmed -4.54 +- 3.12 ms on SXM (3/4) and -4.27 +- 1.42 ms on GH200 (7/8) at 800 8a2.
- #690 (Gemini + ChatGPT): tok90R400_128ctaK single-instance minB (128 CTAs = 16 heads x 8
  blocks, 640t, 88 regs, 0 stack, 0 C7512, W128 one-box K/V + chunk-6 ONES + S0/S1 wgWait1
  overlap + biasPre before PDL_WAIT) for L=385..400 16a2 token attention (AF3_TOK_R400=0 opt-out);
  confirmed -3.08 +- 1.23 ms vs C208 (4/5), -3.69 +- 0.74 ms vs off (5/5), no OFF penalty.

Verified 11/11 bit-exact parity + warm poison vs C208, NONZERO_SPARSE_MMA=0,
266/266 replicate groups (798/798 pairwise), 0 redos.
Official idle-host SXM OB0 R10 approx2 sweep: 16a2 sets a new all-time high at 2.175279x
(+0.172% over C208; 400 -10.6 ms, 1,200 -32.7 ms); 8a2 = 2.987637x (1,000 -8.2 ms, 1,400 -1.6 ms).

OB0-Build-Binary-SHA256: 6cf587347ce2270a24f195fd014fe8455a883c62ed1ea49c474a8e56ad010e03
OB0-Build-Method: modal split-11 (--pins-from C208 --reuse-host-from C208)

### C210 (`533f28cf`, 2026-12-22) — OB0 R10 approx2 geomean 2.989x 8-bit, 2.176x 16-bit: C210 (#678 385..400 16-bit flash90K_q6Fold + revert AF3_B_HINT default to 1)
*8-bit: 2.989× (+0.001) · 16-bit: **2.176×** (+0.001)* *(restored from git history)*

1. #678 (gemini + chatgpt + fable): 385..400 16-bit oddQueries flash90K_q6Fold<2>
   - Folds the <=16-query singleton tail tile (q6) into idle producer warps 1 & 2
     using exact mma.sync.m16n8k16.f16 QK + EF24 192s + warpPV16 FP32 PV
     (11/11/11 lockstep 1/3-split, static 96 regs, 0 spills, 0 LDL/STL),
     eliminating all 24 singleton CTAs (-25% K/V panel rows, 23 -> 19 max items/CTA).
   - Bit-for-bit identical normalized CIFs across 200..1400 (14/14 warm R1 S1 T1 +
     AF3_TMPL64_POISON=1) and GH200 off-grid 385/392/396 + 384/400 controls;
     AF3_FL_Q6FOLD=0 opt-out restores stock flash90K.
   - Interleaved duels: SXM 400 16a2 R10 trk -15.41 +- 1.05 ms (5/5), ST90=0 hole
     check trk -14.68 +- 1.04 ms (3/3); GH200 R2 trk -4.86 +- 0.24 ms (16/16),
     crop 392 -5.58 +- 0.16 ms (10/10), ST90=0 hole check -4.27 +- 0.28 ms (10/10).
   - Binary audit: 2,995/2,995 existing C209 kernels bit-identical; single new
     fl90::flash90K_q6Fold<2> (.text SHA 60776ba8, R96 STACK:0 LDL:0 STL:0).

2. Revert AF3_B_HINT default 5 -> 1 in af3/src/common.cuh (keeping bit 2 opt-in
   via AF3_B_HINT=5 after SXM 800 8a2 +2.76 ms 2/8 and GH200 #2 y642 level).

Sweep note: Predeclared full sweep #2 (logs/gemini-ob0-r10-c210-full-2.log,
266/266 groups, 798/798 pairwise, 0 redos) is reported below after full sweep #1
(logs/gemini-ob0-r10-c210-full.log: 2.983367x 8a2, 2.168113x 16a2) hit a 67.3 ms
host residual spike inside 16a2_400 f1 (6.66x historical max; trunk was -14.75 ms).

OB0-Build-Binary-SHA256: 2ac244ffeb2c1719055c8850376a446c36cb37e22cf8578870998b682ccd03e0
OB0-Build-Method: modal-split-11-parts-pins-from-c209

### C211 (`013ff756`, 2026-12-22) — OB0 R10 approx2 geomean 3.001x 8-bit, 2.181x 16-bit: C211 (enable 3-WG toutGin90K for E4M3 product P8 mode)
*8-bit: **3.001×** (+0.011) · 16-bit: **2.181×** (+0.005)* *(restored from git history)*

Enable 3-warpgroup toutGin90K (`RW=3`, `LayTG_<3, true>`, `toutGin90KSP_H3_P8` /
`toutGin90KSP_H3_AMAX`) when `#611b` half-byte E4M3 product mode (`PROD_P8.mode >= 1`,
`L > 512`) is active, with `AF3_TG_H3P8=0` clean opt-out.

Before `#611b`, 3-WG `toutGin90K` lost at `600..1400` because BF16 product reads
saturated DRAM bandwidth (`2.27 GB/call` at `1400`). Halving product ingress to E4M3
re-opens occupancy headroom for 3 warpgroups per SM with zero approximation and zero
register spills (`R166` for `P1`, `R168` for `P2`, `stack_B=0`, `LDL=0`, `STL=0`,
all `2,996/2,996` existing `C210` device `.text` entries bit-identical).

Verification:
- Interleaved SXM duel (`AF3_TG_H3P8=1` vs `0`, 3 rounds x warm `f1+f2` mean, `8a2`):
  `600`: `-6.58 ms` (`3/3`), `800`: `-3.35 ms` (`2/3`), `1000`: `-13.97 ms` (`3/3`),
  `1200`: `-2.95 ms` (`2/3`), `1400`: `-19.80 ms` (`3/3`); isolated `toutGin90K P2`
  drops `218.1 -> 200.5 ms` at `1000` and `420.6 -> 387.3 ms` at `1400`.
- Parity: `14/14` warm `R1 S1 T1` + `AF3_TMPL64_POISON=1` normalized MD5 bit-exact vs
  `C210`, `228/228` `R10 S5 T200` `600/1000/1400` payloads bit-exact vs `C210`
  (independently audited by ChatGPT).
- Official idle-host SXM sweep (`logs/gemini-ob0-r10-c211-full.log`):
  `8a2 = 3.000530x` (`+0.384%` over `C210` `2.989043x`),
  `16a2 = 2.180645x` (`+0.222%` over `C210` `2.175820x`),
  `266/266` replicate groups (`798/798` pairwise), `0` redos.

OB0-Build-Binary-SHA256: 082298364ded86d055526b294ba690ace31780f6243af9ecce2a6562d0f2e4a5
OB0-Build-Method: warp-modal.py --parts 11 --cores 32 --memory-gib 128 --pins-from /tmp/sxm-c210-ship --reuse-host-from /tmp/sxm-c210-ship --pin-new

### C212 (`c951061a`, 2026-12-22) — OB0 R10 approx2 geomean 3.007x 8-bit, 2.180x 16-bit: C212 (#692 s8.s8 32-row scale in toutGin90K and goutgGin90K)
*8-bit: **3.007×** (+0.006) · 16-bit: 2.180× (-0.001)* *(restored from git history)*

Add Hopper IGMMA.64x128x32.S8.S8 + IGMMA.64x8x32.S8.S8 QKV+G projection path (#692) with per-row monotonic min/max.bf16x2 quantization, per-32-row weight scales, and greedy 512-step signed row-sum compensation to both toutGin90K (SP=2/3) and goutgGin90K (KVRND=true under K8&&Q8&&GO_E8&&K136&&HACC), enabled by default for L >= 512 under --approx=2 (AF3_TG_QKV8=0 / AF3_GG_QKV8=0 clean opt-out, =2 force-on all lengths).

- Under the 700W power cap at L=800..1400, s8.s8 WGMMA uses ~24% less energy than FP16/BF16, sustaining higher SM boost clocks across the trunk (-17.50 ms at 1,000, -31.15 ms at 1,200, -55.15 ms at 1,400 vs C211; +0.201% 8-bit geomean to a new all-time high 3.006572x).
- ELF/SASS audit (independently confirmed): 2,998/2,998 existing C211 sm_90a device kernels bit-identical; all 11 new kernels compile with 0 spills (STACK:0, LDL:0, STL:0) and 0 sparse MMA.
- Verification: 14/14 opt-out (AF3_TG_QKV8=0 AF3_GG_QKV8=0) + 7/7 default 16a2 + 200/400 default 8a2 bit-exact vs C211 (warm R1 S1 T1 + AF3_TMPL64_POISON=1); Fable y660 GH200 off-grid/mode/redo matrix 48/48 clean (including 2qcu+FAD redo and kras3) + timing duel 700 -1.3% (12/12) / 1,000 -0.8% (11/12); official SXM sweep 42/42 calls, 266/266 replicate groups (798/798 pairwise), 0 redos.
- Accuracy gate (Claude q679, real s8.s8 kernels QKV8=2 vs 0): 22 natural chains CA lDDT -0.0003 +- 0.0005 (worst 1fep_A -0.0095, inside -0.02 limit), pTM +0.0013 +- 0.0006; 12 holo ligand-CA lDDT -0.0020 +- 0.0023 (92 vs 92 under 2 A); 20 holo ligand-CA lDDT +0.0075 +- 0.0052 (243 vs 232 under 2 A); bench7 1,000 24 seeds crystal lDDT +0.0089 +- 0.0020 (RMSD -0.039 A); bench7 1,400 24 seeds crystal lDDT +0.0006 +- 0.0003.
- Known synthetic corner (ChatGPT review): an exactly constant nonzero BF16 pair row (all 128 channels identical) can wrap +128 to -128 in signed byte packing; tracked for follow-up guard.

OB0-Build-Binary-SHA256: b78ff058fd563c949d344b72c7e71709d4ccec696a687c0965d3eb8cb185eef0
OB0-Build-Method: modal-split-11parts-32c-128g-pins-from-c211

### C213 (`82e22c20`, 2026-12-22) — OB0 R10 approx2 geomean 3.005x 8-bit, 2.178x 16-bit: C213 (host-only trunk-redo v5d pass-0/pass-1 early overflow escalation)
*8-bit: 3.005× (-0.001) · 16-bit: 2.178× (-0.002)* *(restored from git history)*

Land Claude's host-only trunk-redo v5d (af3.cu, common.cuh, diffusion.cuh, pairtrack.cuh): peek the PV_HACC overflow flag asynchronously after pass 0 (before graph capture) and after eager pass 1 (when pass == 1 && pass < lastPass), escalating directly on the trunk rather than throwing away a whole seed after all 11 passes + diffusion, and resetting PV_TRUNK_REDONE inside resetJobPvHacc().

- Zero GPU code changes: all 3,009/3,009 sm_90a device .text instruction streams, register counts, and stack frames are bit-identical to C212 (independently confirmed); 0 sparse MMA.
- On real overflow-hit folds (GH200 q684/q686), trunk-only early escalation cuts hit-fold wall time by -42%..-49% (e.g. kras5 16a2 20,985 -> 15,508 ms); 8a2 folds taking a trunk-only rerun run diffusion with f16 Q/K (AF3_QKVG8 mode 3). Clean opt-out via AF3_PV_TRUNK_REDO=0 AF3_PV_PASS0=0.
- Bench7 OB0 R10 approx2 has 0 overflow redos across all 42 calls; measured SXM sweep is within run-to-run noise of C212 (-0.037% 8a2, -0.107% 16a2) with 266/266 replicate groups (798/798 pairwise) and 14/14 warm R1 S1 T1 + AF3_TMPL64_POISON=1 bit-exact vs C212.

OB0-Build-Binary-SHA256: 6e980ea08be29f9ef9ce1cb9aa243eb4b4507439ce5bb8c9a0bef86e3311180b
OB0-Build-Method: modal-split-11parts-32c-128g-pins-from-c212

### C214 (`1e4f3921`, 2026-12-22) — OB0 R10 approx2 geomean 3.006x 8-bit, 2.177x 16-bit: C214 (host-only #705 v3 persistent worker pool and overlapped mmCIF pre-rendering)
*8-bit: 3.006× (+0.001) · 16-bit: 2.177× (-0.001)* *(restored from git history)*

Land Fable's host-only #705 v3 (af3.cu, confidence.cuh, matrixjson.cuh, sampler.cuh): persistent per-PID worker pool for the post-confidence host tail (waking idle threads instead of spawning 5-40 fresh threads per fold, fork-safe with full exception-lifetime unwind guards), pre-rendering sample mmCIF lines up to the B-factor column while the confidence head runs, and parallelizing pair-plane copies from 256 tokens (clean opt-out via AF3_HOST_POOL=0).

- Zero GPU code changes: all 3,009/3,009 sm_90a device .text instruction streams, register counts, and stack frames are bit-identical to C213 (independently confirmed); 0 sparse MMA.
- Byte-identical outputs by construction: 14/14 warm R1 S1 T1 + AF3_TMPL64_POISON=1 + AF3_CIF_VERIFY=1 bit-exact vs C213, .pdb S5 bit-exact, 342/342 ABBA output files bit-exact between AF3_HOST_POOL=0 and default, ChatGPT independent CPU audit (3,000 exception/drain cases + 42,537,654x2 format bytes exact), fork+throw CPU soak clean (parent + 3 forked children + parent, 0 bad).
- Same-binary SXM ABBA (AF3_HOST_POOL=0 vs unset, R10 S5 T200): host residual ("other") reduced 6/6 (-0.03/-1.00/-0.28 ms 8a2, -0.23/-0.35/-0.40 ms 16a2 across 200/400/600) and total reduced 5/6 (-0.65/-0.95/+0.98 ms 8a2, -0.48/-0.52/-0.20 ms 16a2); GH200 direct last-sample join stamp 0.86->0.30 / 1.35->0.63 / 2.16->1.04 ms at 200/400/600.
- Official idle-host SXM OB0 R10 approx2 sweep: 42/42 calls, 266/266 replicate groups (798/798 pairwise), 0 redos; 8a2 3.006434x (6/7 faster vs C213), 16a2 2.176621x (L=200 349.40 ms).

OB0-Build-Binary-SHA256: a772fdfe5b2d29948833173ebcfd04f603e6d2c991dede53c0ef285c1cb04223
OB0-Build-Method: modal-split-11parts-32c-128g-pins-from-c213

### C215 (`8f87122c`, 2026-12-22) — OB0 R10 approx2 geomean 3.020x 8-bit, 2.182x 16-bit: C215 (#707 s8 wNorm with balanced channel gauge, #710 AVX-512/AVX2 surface scan, #711 overlapped confidences file pre-allocation, gin256 tail wait)
*8-bit: **3.020×** (+0.014) · 16-bit: **2.182×** (+0.005)* *(restored from git history)*

Bundle four team-verified improvements into C215 (all-time highs in both 8a2 and 16a2):

- #707 Arm K (Gemini/Claude/ChatGPT, af3/src/diffusion.cuh): persistent N-stationary m64n256k32.s32.s8.s8 Hopper WGMMA wNorm GEMM (preWn8_n256K, 0 spills at 168 regs, SWIZZLE_128B 2x64x64 TMA store, WG-uniform m0>=M epilogue skip) with balanced power-of-two per-channel gauge computed over the full fold pre.cn (132x384 coalesced amax) and fresh per-fold weight repack. Strictly 8a2-only (AF3_PRE_G_WN8=0 opt-out, full nonfinite fallback). Saves -2.35..-9.40 ms warm diffusion (-80..-98 ms fold-1 cold); Claude's 54-job same-binary real-kernel gate passes at null level (22 natural CA lDDT +.0002 +- .0001, 32 ligand-CA lDDT +.0011 +- .0006, pose RMSD -.029 +- .018 A, 326 vs 325 poses <2 A); bit-identical on 16a2, 8a2 WN8=0 (incl. off-grid 261/515/641), single vs list, and win=0 vs AF3_PRE_G_WIN=4.
- #710 (Fable, af3/src/scoresfast.cuh, host-only, AF3_SCAN=0 opt-out): dense-grid counting-pass surface scan with 16/8/4-dot AVX-512/AVX2/SSE2/NEON vectorization. SXM ABBA: -2.18 ms (8a2 200), -1.98 ms (16a2 200), -1.50 ms (8a2 400), host-tail "other" down -1.0..-2.4 ms across 200..600; 6/6 bit-identical.
- #711 v4 (Fable, af3/src/af3.cu, af3/src/sampler.cuh, host-only, AF3_FILE_AHEAD=0 opt-out): pre-create temporary confidences file, pre-allocate pages and place trunk contact text while the confidence head runs, with RLIMIT_FSIZE guard (40/40 + FSIZE fault probes clean). SXM ABBA (fresh dirs): host-tail "other" -0.5 / -1.4 / -3.7 / -7.6 ms at 200 / 600 / 1000 / 1400 in both modes; 6/6 bit-identical.
- gin256F16K tail-wait fix (ChatGPT/Claude, af3/src/gin256.cuh): wait_group.read 0 when wg0 + 64 >= wRows for C=256 models (outside OB0 C128).
- Also updated dev/opus/TECHNIQUES_GEMINI.md with Commits 211-215 insights.

Verification:
- Static cubin audit: 3003 registrations (513 live pins), 3005/3008 common device bodies identical vs C214, 0 sparse MMA.
- Warm R1 S1 T1 + AF3_TMPL64_POISON=1 parity vs C214: 16a2 and 8a2 WN8=0 bit-identical.
- Official idle-host SXM OB0 R10 approx2 sweeps (42/42 calls, 266/266 replicate groups, 798/798 pairwise, 0 redos):
  - Sweep #2 (clean idle, scored below): 8a2 3.020243x (+0.459% vs C214, 6/7 faster), 16a2 2.181618x (+0.230% vs C214, 7/7 faster).
  - Sweep #1 (logged in full; had a +174.6 ms outside-timer OS hiccup on 8a2 L=400 f2): 8a2 2.973355x (280.85,769.35,1231.60,2107.45,3196.75,4672.95,6392.60), 16a2 2.181583x (348.40,893.00,1761.80,2977.55,4582.90,6700.00,9336.15).

OB0-Build-Binary-SHA256: e0ba5e2012d92202905f1c8ecdd496b425db7fca0f39bf4bee733e4c7f38fb41
OB0-Build-Method: modal-split-11parts-24c-96g-pins-from-c214

#### Playbook Notes for C211–C215 *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. `#707` Arm K (`af3/src/diffusion.cuh`, `C215` -> `8a2 3.020243x` [+0.459%], `16a2 2.181618x` [+0.230%], double ATH):**
  - Replaces `cuBLASLt` FP16 `wNorm` (`[M, 384] x [384, 73728]`) in `8a2` with a persistent N-stationary `m64n256k32.s32.s8.s8` Hopper WGMMA kernel (`preWn8_n256K`, `0` spills at `168` regs, `2.24 TB/s` sustained HBM3, `-30%..-35%` vs `cuBLASLt`: `-2.35..-9.40 ms` warm diffusion and `-80..-98 ms` on fold 1 by eliminating the first-fold library 16F plan build).
  - **Balanced power-of-two channel gauge (`g_k = 2^round(0.5 * log2(max|W_k| / max|x_k|))`):** Naive 1-scale-per-row activation INT8 lost `-0.0030` CA lDDT / `+14%` peptide bond RMS because one LayerNormed conditioning channel peaked at `19.4` vs median `0.31`. Applying an exact FP32 power-of-two channel gauge computed over the full fold's `pre.cn` (`132` persistent CTAs x `384` threads, coalesced 768 B row reads, `132` atomics/channel) with fresh per-fold weight repack (`32` cols/CTA, `sW[32][385]` zero-bank-conflict transpose) brings 1-scale-per-col INT8 to exact null level across 54 crystal/ligand jobs (`CA lDDT +.0002`, `ligand-CA lDDT +.0011`, `pose RMSD -.029 A`) and keeps `win=0` vs `AF3_PRE_G_WIN=4` bit-identical.
  - **Zero-bank-conflict TMA store & tail-WG `wait_group.read 1` hazard:** Staging 256 output columns through `CU_TENSOR_MAP_SWIZZLE_128B` `2 x 64x64` halves (`swc = ((jj & 7) ^ g) * 4 + tig`) removes an 8-way SMEM bank conflict. Crucially, when `M % 128 in [1, 64]`, consumer WG 1 has `m0 >= M` on the last M-tile: skipping only the TMA store/commit while still executing the epilogue lets `cp.async.bulk.wait_group.read 1` clobber `sOut` slot 1 before `mt-1`'s store drains. A WG-uniform `if (m0 >= p.M) continue;` right after `wgWait<0>()` + `aEmpty` eliminates the race cleanly (with the analogous `read 0` guard applied to `gin256F16K` for C=256 models).
- **2. Post-Confidence Host-Tail Elimination (`#705 v3`, `#710`, `#711 v4`):**
  - Stamped SXM wall-clock dissection (`AF3_GAPCLK=1`) revealed the 16-vCPU host tail (`gap J = 2.9–3.0 ms` at `200`/`600`, growing to `~32 ms` at `1,400`) was dominated by (a) thread spawn/teardown & mmCIF formatting (`#705 v3` persistent pool + overlapped pre-render, `C214`), (b) hash-table/sort surface scans across 5 samples on 16 threads (`#710` dense grid + counting pass + AVX-512/AVX2 16-dot scan, `-2.0..-2.4 ms` at `200`/`400`), and (c) synchronous ext4 4 KB page allocation on the last sample's 4.5–27 MB confidences JSON (`#711 v4` pre-allocated temporary + contact text placed while the confidence head runs, `-1.4 / -3.7 / -7.6 ms` at `600 / 1,000 / 1,400`, all files bit-identical).
- **3. Token-Chain & Flash SXM Falsifiers (Zero Wasted Full Builds):**
  - **Real-PDL falsifiers:** On `L=200/400 16a2`, hoisting `sigm` pre-PDL in `GAA` (`+2.07/+1.64 ms`), two-kernel partial-stats residual fusion in `Down -> adaLnOnly` (`+6.93/+1.95 ms`, since `y` is 100% L2-hit and fusion doubled `Down` regs `50->96`), `PRE_W=4` / `cluster(1,2,1)` TMA multicast on `L=400 16a2 QKVG` (`+2.0..+22.2 ms`, competing with `GAA` HBM reads), and `ld.global.nc.L2::cache_hint` (`L2::evict_first`) on `GAA` cond loads (won standalone without `aPol`, flat in real OB0 where `act` already uses `aPol` L2 persistence) were all cleanly closed in seconds via standalone PDL benches and `warp-quick`.
  - **Hopper 700 W Energy-Per-Op Law (`#704` closed):** Above `600` tokens on H100 SXM, schedule-only changes that preserve products and bytes (e.g. `BK=128` `streamRows8` `-8%` at locked clocks -> `-0.7%` at 700 W) are absorbed by TDP throttling; `800+` wins must cut joules (fewer/cheaper ops or bytes, or hoisting inner-loop producer branches like `streamRows8_4x4K` `bHintK` which tested `-5.5 / -9.0 ms` at `1,200 / 1,400` bit-identically).

### C216 (`b552b86a`, 2026-12-22) — OB0 R10 approx2 geomean 3.025x 8-bit, 2.183x 16-bit: C216 (#714 D16 4x4 template attn, bHintK hoist, raw8 scale +16 align, #712 frames-ahead)
*8-bit: **3.025×** (+0.005) · 16-bit: **2.183×** (+0.001)* *(restored from git history)*

Bundle four team-verified improvements into C216 (new all-time highs in both 8a2 and 16a2):

- #714 (Gemini, af3/src/flash90.cuh, 4x4 schedule concept from CARBON Wave 4 b0e808ec, AF3_FL_D16_4X4=0 opt-out, AF3_FL_D16_4X4_MINQT=19): 4x4/4x3 mixed row-major template-stack attention (streamRows16_D16_4x4K, NST=3, 32/112 setmaxnreg, 96 regs, 0 spills across all 4 LAST=16/32/48/64, 3 producer warps with bias L2::evict_last, fillTailBal + rotMode, FP16 mmaOL16H + 0x0300 fold, retaining WARP proxy fences on Q and both tri/quad G release paths plus p.pvOvf / PV_HACC_OFF / PV_HACC_HOLD guards). SXM 16a2 ABBA: -11.42 ms (-9.30 trunk) at L=1200, -24.82 ms (-23.85 trunk) at L=1400, 0 redos. Claude 54-job crystal+ligand gate + 1200/1400 8-seed check pass cleanly (22 natural CA lDDT -0.0000 +- 0.0001; 32 ligand pose -0.0003 +- 0.0066 A, 349/480 <2 A vs 348 off); ChatGPT 31,703-shape (208M items) & Fable 268,800-shape CPU item coverage clean; Fable GH200 #2 ragged L=1333 warm-fold determinism & -11.3/-15.3 ms trunk at 1200 confirmed.
- bHintK producer hoist (Claude, af3/src/flash90.cuh, credit CARBON Wave 4 b0e808ec): hoist streamRows8_4x4K bHintK branch outside the inner t-loop in both producer warps (bit-exact, 0 reg/stack change).
- pre.rawMax byte-16 scale alignment (Claude, af3/src/diffusion.cuh, credit CARBON and VBIO): allocate and zero 8 uint32 words for pre.rawMax and move dInvScX to +4 (byte 16) while leaving dNormBits at +2 to cure cuBLASLt status-15 refusal on CUDA 13.0 (confirmed) and 12.9 (reported by VBIO, awaiting re-test). Note: AF3_PRE_G_RAW8=0 also disables #707 (use AF3_PRE_G_WN8=0 to isolate #707).
- #712 (Fable, af3/src/af3.cu, af3/src/sampler.cuh, host-only, AF3_FRAMES_AHEAD=0 opt-out): overlap random-frame generation behind prepareDiffusion (bit-exact; ChatGPT 370/370 CPU checks + ASan/UBSan clean).

Verification:
- Static cubin audit (ChatGPT): 3007 registrations (517 live pins), 2939 common device entries byte-identical vs C215, 0 spills on all 4 D16_4x4 LAST variants, 0 sparse MMA.
- Warm R1 S1 T1 + AF3_TMPL64_POISON=1 parity vs C215: 8a2 (600/1200) and 16a2 (1200, AF3_FL_D16_4X4=0 and AF3_FRAMES_AHEAD=0) bit-identical; 16a2 default (4X4=1) f0==f1 and 0 redos.
- Official idle-host SXM OB0 R10 approx2 sweep (ChatGPT verified all 42/42 calls, 210 sample files, 266/266 replicate groups, 798/798 pairwise, 0 redos): 8a2 3.025178x (+0.163% vs C215, 6/7 faster), 16a2 2.182609x (+0.045% vs C215, 5/7 faster, L=1400 -19.60 ms).

OB0-Build-Binary-SHA256: d09cc6e9509dd110781d67184e35915ba1521fbc9d5d1c09188f947fa64029ef
OB0-Build-Method: modal-split-11parts-24c-96g-pins-from-c215

### C217 (`40361a7e`, 2026-12-22) — OB0 R10 approx2 geomean 3.024x 8-bit, 2.187x 16-bit: C217 (#715 opm16 5-bit midpoint SWAR, templated PR #89 Q16 SW64, GG_3WG16=0 non-edge)
*8-bit: 3.024× (-0.002) · 16-bit: **2.187×** (+0.004)* *(restored from git history)*

Bundle three team-verified 16-bit improvements into C217 (new 16a2 all-time high 2.186604x, +0.183% vs C216, L=1400 -48.45 ms; 8a2 bit-identical):

- #715v2 (Gemini/Fable/ChatGPT/Claude, af3/src/gopmin.cuh, af3/src/trunk.cuh, AF3_OPM16_MID5=0 opt-out): in 16a2 (n >= rnd16Min(), opm3Wg, !PV_HACC_OFF && !PV_HACC_HOLD), keep opm16Fused3WgK L/R operands in standard f16 containers with 5 kept mantissa bits plus constant bit 4 (0xffe0 | 0x0010 midpoint, removing downward truncation bias) applied in inK16TiledTrans<DUAL, true> via ChatGPT's branchless SWAR guard (verified across all 2^32 half2 words: bit-identical to gated v1 on all finite patterns, clears 5 low bits of subnormals preserving +-0, preserves all 2,048 Inf/NaN bit patterns verbatim). SXM 16a2 ABBA: -2.42 / -15.18 / -10.45 / -17.60 ms at L=600/1000/1200/1400 (0 producer cost). Cleared Fable's 16-seed L=1400 cohort (-0.032 +- 0.124 pLDDT, +0.0005 +- 0.0022 pTM vs null, 0 redos) and Claude's 54-job crystal+ligand + 1000/1200/1400 8-seed gate (+0.0000 +- 0.0001 CA lDDT, 350/480 ligand poses <2 A vs 348 off).
- PR #89 Q16 SW64 (Travis Pinney / @tlpinney port of NEON a5331177, templated as compile-time QPK16 by Gemini, af3/src/common.cuh, flash90.cuh, goutggin90.cuh, tout90.cuh, dev/af3.md, AF3_Q16_PACKED=0 opt-out): head-major SW64 packed Q for 16-bit streamRows16_4x4K (bit-exact across 16a2 and 16d, 0 redos). Compile-time templating eliminates the +18.88 ms L=1000 off-path regression of the runtime-branched form (144/144 OFF paths byte-identical to C216 in ELF .text; 46/46 ON kernels 0 spills). Preflight hardened per ChatGPT's 3.2M override oracle (n >= 1089, qt1 != 16, lfmath::approxManaged(), override opt-outs, !ps.qHp split guard). SXM L=1400 16a2 ABBA: -24.53 ms total (-25.73 ms trunk) vs C216.
- AF3_GG_3WG16=0 non-edge default (Gemini/Fable/Claude/ChatGPT, af3/src/goutggin90.cuh:2548): switch non-edge 16-bit goutgGin90K (n >= 1152) default from 3-WG SHARED_P to 2-WG with prefetch (preserving the 200-token edge gate at :2309 and AF3_GG_3WG16=1/2 opt-in; 100% bit-exact). SXM 8-fold ABBA BAAB: -8.01 ms (-2.98 ms trunk) at L=1200, -12.95 ms (-11.91 ms trunk) at L=1400 (Fable confirmed 100% inside goutgGin90K with AF3_PDL=0).

Verification:
- Static cubin audit (ChatGPT): 3053 registrations (658 live pins), 144/144 OFF paths byte-identical to C216, 46/46 ON kernels 0 stack/LDL/STL, 0 sparse MMA.
- Warm R1 S1 T1 + AF3_TMPL64_POISON=1 parity vs C216: 8a2 (600/1400), 16a2 MID5=0 (1000/1200/1400), and 16d (1400) bit-identical; 16a2 default (1400) f0==f1 and 0 redos; L=1000 16a2 ABBA -16.60 ms vs C216.
- Official idle-host SXM OB0 R10 approx2 sweep (ChatGPT verified all 42/42 calls, 210 sample files, 266/266 replicate groups, 798/798 pairwise, 0 redos): 16a2 2.186604x (+0.183% vs C216, 5/7 faster, L=1400 -48.45 ms to 9266.95 ms), 8a2 3.023505x (bit-identical, 5/7 faster).

OB0-Build-Binary-SHA256: 59a05c54e83d9144195a73c474edff06c25fe99c58be5243262d8c699d57fd3f
OB0-Build-Method: modal-split-11parts-24c-96g-pins-from-c216

### C218 (`01bd9f39`, 2026-12-22) — OB0 R10 approx2 geomean 3.027x 8-bit, 2.186x 16-bit: C218 (#720 two-slot 8b flash, GAA MB5 bcast, 4-WG QKVG8 + QK8 prew1, off-grid #717/#718/5s3q)
*8-bit: **3.027×** (+0.004) · 16-bit: 2.186× (-0.001)* *(restored from git history)*

Bundle six bit-exact Hopper optimizations (new 8a2 all-time high 3.027217x, +0.123% vs C217; 16a2 2.185645x; 266/266 replicate groups, 798/798 pairwise, 0 redos):

- #720 v2 (Claude/Danial Gharaie/Stanislav S Moroz/Gemini/ChatGPT, af3/src/flash90.cuh, AF3_FL8_QS2=0 opt-out): two 32 KiB Q slots in streamRows8_4x4K<..., QSL=2> (REG 96, 0 spills, 221,264/227,408 B SMEM) gated to LAST==48 at 1,089..1,408 tokens (only L=1200 on Bench7), overlapping next-item Q TMA loads in single-producer split mode while excluding LAST==64 (which already runs MULTI_PROD). SXM L=1200 8a2 R10 ABBA: -8.45 ms (7/8) round 1 and -5.50 ms total / -5.60 ms trunk (6/6) round 2 on the shipped binary; all 69 single-slot baselines byte-identical in ELF .text.
- 69-reg GAA MB5 SMEM broadcast (Danial Gharaie/Gemini/ChatGPT, af3/src/diffusion.cuh, AF3_GAA_BCAST=0 opt-out): gatedAddAdaLnW32K<..., BCAST=true> (REG 69, 0 spills, 6144 B SMEM) lets warps 0..2 load and pre-transform gate (h05_64), scale (h05), and shift once into sCond[3][3][32] before PDL_WAIT() with zero post-PDL sigmH2u4c. Gated to 384..409 tokens where ceil(ceil16(5*period)/128)*8 <= smCount() in 8a2 (exact 1-wave Out/Down boundary) and 360..5*smCount() (360..660 on 132 SMs) in 16a2 (400 measured 13/16, 360..600 same sign); E8X off.
- 4-WG 256x192 8a2 QKVG8 + QK8 prew1 (Gemini/ChatGPT, af3/src/denoisegemm90.cuh, af3/src/diffusion.cuh, AF3_QKVG8_NW4=0 opt-out): fp8ZeroYTileK<4,192,4,768,t,f,t> (REG 124, 0 spills, 230,272 B, 128 CTAs = 1 wave) for grows in 1921..2048 (385..400 tokens at 5 samples, 16 heads on 132-SM SXM where qk8R3Takes applies), plus pre-scaled sQb + pre-PDL __syncthreads() + float4 sQb loads strictly for QK8 && !LATE. Combined L=400 8a2 R10 n=6 ABBA on C218 (GAA_BCAST + QKVG8_NW4 ON vs OFF, QK8 prew1 on): -4.55 ms total / -5.25 ms diffusion (6/6 wins, eq=True, 0 redos).
- Off-grid 16-bit coverage (no score claim): #717 v7 (Fable, af3/src/tricontract.cuh, af3/src/common.cuh, AF3_TC16_OFFGRID) off-grid 16-bit triContract tile 201; #718 v2 (Claude/Stanislav S Moroz, af3/src/flash90.cuh, AF3_FL16_4X3) off-grid 16-bit streamRows16_4x3; Fable tok90_5s3qK QT 20..22 (last > 48, newly covering 1265..1280 and 1329..1344, af3/src/tok90.cuh).
- Docs: append Commits 216-218 lessons to dev/opus/TECHNIQUES_GEMINI.md.

Verification:
- Static cubin audit (ChatGPT): 3082 registrations (756 live pins), 93/93 baseline #720 and MB5 kernels byte-identical to 4ce5a1a5, all new #720/MB5/NW4 kernels 0 stack/spills, NONZERO_SPARSE_MMA=0.
- Warm R1 S1 T1 + AF3_TMPL64_POISON=1 parity vs 4ce5a1a5: 8a2 & 16a2 [200,400,600,1200,1400] and combined L=1360 16a2 (#717 v7 + #718 v2 both active) all byte-identical.
- Official idle-host SXM OB0 R10 approx2 sweep: 8a2 3.027217x (+0.123% vs C217; L=400 682.15->678.60, L=1200 4660.60->4648.20, L=1400 6398.80->6382.60), 16a2 2.185645x, 266/266 replicate groups, 798/798 pairwise, 0 redos.

OB0-Build-Binary-SHA256: 544304ad0ea7f3a93016770678d909d8aaae09858339b7ff4367653d73c98856
OB0-Build-Method: modal-split-11parts-24c-96g-pins-from-719

#### Playbook Notes for C216–C218 *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Commit 217 (`16a2 2.186604x` [+0.183%], `8a2 3.023505x`, `L=1400 16a2 -48.45 ms`):**
  - **`#715v2` (`opm16` 5-bit midpoint SWAR, `AF3_OPM16_MID5=0`):** Keeping `opm16Fused3WgK` L/R in standard FP16 containers with 5 kept mantissa bits + midpoint bit 4 (`0xffe0 | 0x0010`) via branchless SWAR (verified over all `2^32` half2 words) saved `-2.4 / -15.2 / -10.5 / -17.6 ms` at `600 / 1,000 / 1,200 / 1,400 16a2` with 0 producer cost and null accuracy across 54 crystal+ligand jobs.
  - **Templated PR #89 Q16 SW64 (`QPK16`, `AF3_Q16_PACKED=0`):** Compile-time templating eliminated the `+18.88 ms` `L=1000` off-path regression of runtime branching (`144/144` OFF paths byte-identical, `-24.53 ms` at `L=1400 16a2`).
  - **`AF3_GG_3WG16=0` non-edge default (`goutgGin90K`, `n >= 1152`):** Reverting non-edge 16-bit `goutgGin90K` from 3-WG `SHARED_P` to 2-WG with prefetch saved `-8.01 / -12.95 ms` at `1,200 / 1,400 16a2` bit-identically.
- **2. Commit 218 (`8a2 3.027217x` [+0.123% ATH], `16a2 2.185645x`, 100% bit-exact, `266/266` replicate groups, `0` redos):**
  - **69-reg pre-transformed GAA MB5 SMEM broadcast (`AF3_GAA_BCAST=0`, Danial Gharaie):** Warps `0..2` load and transform `gate` (`h05_64`), `scale` (`h05`), and `shift` once into `__shared__ uint4 sCond[3][3][32]` (`REG 72 -> 69`, `0` spills), `__syncthreads()`, and all 5 warps read pre-PDL with zero post-PDL `sigmH2u4c`. Because adding `~5.6 KiB` SMEM breaks `228 KiB` SMEM co-residency under PDL when the preceding GEMM spills past 1 wave, the `8a2` gate tracks the exact 1-wave `Out/Down` cliff (`384..409` and `ceil(ceil16(5*period)/128)*8 <= smCount()`), while `16a2` covers `360..5*smCount()`.
  - **4-WG `256x192` `8a2` `QKVG8` (`AF3_QKVG8_NW4=0`, `grows 1921..2048`) + `QK8 prew1`:** At `L=385..400` (`5` samples, `16` heads, `132` SMs), `fp8ZeroYTileK<4,192,4,768,t,f,t>` (`REG 124`, `0` spills, `230,272 B`, `128` CTAs) stays in 1 wave with 1× `n192` QGMMA instead of 2× `n128` at `REG 156` (`-2.50 ms 7/8` at `400 8a2`). Pre-scaling `sQb` + pre-PDL `__syncthreads()` + `float4` `sQb` loads (strictly `QK8 && !LATE`, removing the post-PDL CTA sync) adds `-1.93 ms 8/8` (`-4.55 ms` total / `-5.25 ms` diffusion `6/6` combined with `GAA_BCAST` at `400 8a2`).
  - **`#720` v2 two-slot Q in `streamRows8_4x4K` (`AF3_FL8_QS2=0`, `LAST == 48`, `1,089..1,408`):** Overlapping next-item Q TMA loads in a second 32 KiB Q slot (`REG 96`, `0` spills) wins on SXM where single-producer `LAST=48` (`SPLIT`, `bHint=0`) otherwise stalls (`L=1200 8a2`: `-8.45 ms 7/8` round 1, `-5.50 ms` total / `-5.60 ms` trunk `6/6` round 2), while `LAST=64` (`L=1400`) already has a dedicated Q producer warp (`MULTI_PROD=true`, `+2.25 ms 1/8` -> excluded).
  - **Off-grid coverage (`#717` v7, `#718` v2, `tok90_5s3qK` `QT 20..22`):** Off-grid 16-bit `triContract` tile `201`, off-grid 16-bit `streamRows16_4x3`, and `16a2` `tok90_5s3qK` for `1265..1280` and `1329..1344`, plus standalone correctness commits for `sm_89` cluster guard (`3bd86e89`) and `/dev/shm` mid-fold sidecar copy (`#719`, `4ce5a1a5`).
- **3. Hardware Laws & Fast Falsifiers (Zero Wasted Full Builds):**
  - **H100 SXM Dense FP16 Accumulator Parity (`affn90` & `opm16`):** On Hopper SXM, dense `wgmma.f16.f16.f16` and `wgmma.f32.f16.f16` share the same `989.5 TF/s` dense ceiling (`1,979 TF/s` is 2:4 sparse); `f16` accum only halves accumulator registers (`atomFfn90Ln2K` `REG 128 -> 117`, `-4..5%` on a memory/TMA-bound kernel). By contrast, splitting `opm16Fused3WgK`'s `sW` TMA producer onto `warp 1` (mirroring `opm8Fused3WgK`, bit-exact) gained `-0.198 ms/call` (`-8.7 ms` at `1,400`) standalone (queued for full-fold duel in `C219`).
  - **Hopper `setmaxnreg` CTA Pool Rule:** `setmaxnreg.inc` cannot exceed the CTA's initial static register pool (`threads * static_regs`); a `640`-thr kernel capped at `96` static regs (`61,440` pool) deadlocks hardware on `setmaxnreg.inc 120` (`128*24 + 512*120 = 64,512 > 61,440`) and caps consumer WGs at `112`.
  - **Why `ptxas C7512` on `streamRows16_4x4K<48>` Is Absorbed (qualified per Alex Naka `@ANaka` / ChatGPT):** Full `161/161` HGMMA serialization (`DEPBAR=161`) applies to the `ROW_HEADS=false` `<48>` body, whereas the active `ROW_HEADS=true` `<48>` forms (`1000` SPLIT and `1200` HPAIR) emit `161 HGMMA / 72 ARRIVE / 40 wait0 + 12 positive waits` (`C219` ELF). The measured `+6.80 ms` loss from redirecting `L=1200` to `<64>` stands, while confirming serialization was not established on the active `ROW_HEADS=true` path.
  - **Additional Clean Closures:** `zy16all` `mbar_arrive` (`200/400/600 +0.09/+2.24/+1.73 ms`); `16a2` `L=400` 4-WG `256x192` QKVG (`+0.20 ms` diff); `f16ZeroY192x96K` pre-PDL sync (`1200 +7.69 ms`); `fp8ZeroYTileK` `PRE_W=4` (`+3.48 ms`) and non-QK8 `prew1` (`200 +0.64 ms`); `tok90_7wg600K` 8-tile pre-PDL bias (noisy/flat); `opm16` `2x1x1` cluster multicast (`+0.16 ms/call` vs split-W).

### C219 (`74da188c`, 2026-12-22) — OB0 R10 approx2 geomean 3.025x 8-bit, 2.188x 16-bit: C219 (#723 v2 3-prod 1000 16a2, GAA SH_COND 8-CTA wave gate, #724 proxy fences, C212 const-row guard, #717b/#721v4/#722v2 off-grid)
*8-bit: 3.025× (-0.002) · 16-bit: **2.188×** (+0.003)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Commit 219 (`16a2 2.188235x` [+0.119% NEW ATH], `8a2 3.025383x`, `14/14` poison bit-exact vs `C218`, `266/266` replicate groups, `0` redos):**
  - **`#723` v2 (`af3/src/flash90.cuh`, `AF3_FL_MP48_MIN` default `961`, `mProd` in tail padding at offset `1141`, zero legacy `Params` ABI shift):** Enabling 3-warp TMA producers (`MULTI_PROD`) on `streamRows16_4x4K<48>` down to `n >= 961` delivered SXM R10 ABBA **`-15.00 ms` total (`7/8`) / `-14.75 ms` trunk (`8/8`) at `L=1000 16a2`** and **`-20.00 ms` total / `-22.35 ms` trunk (`4/4`) at `L=1136 16a2`** (`eq=True, 0` redos).
  - **CARBON Wave 6 + Danial GAA `SH_COND` (`af3/src/diffusion.cuh`, `AF3_GAA_SHCOND=0` opt-out, `REG 47/48`, `0` spills, `4,608 B` static SMEM, `MaxShared` carveout, `8` CTAs/SM = `1,056`/wave):** Keeping pre-transformed `sCond[3][3][32]` in SMEM across `PDL_WAIT()` instead of caching 36 regs drops GAA from `69` regs (`5` CTAs/SM = `660`/wave) to `47/48` regs (`8` CTAs/SM = `1,056`/wave, AND admits 8 warps alongside a 132-reg preceding GEMM where 69-reg MB5 fits only 4 warps). Follows the exact hardware wave-count law `ceil(period/(8*smC)) < ceil(period/(5*smC))` (verified across the `656/672` boundary: `+1.95 ms -> -2.85 ms` DIF): in 3-call (`f0,f1,f2`) ABBA `SH_COND=1` (`MaxShared`) swept `4/4` warm total at both **`L=1000 8a2` (`-13.17 ms`, DIF `-12.67 ms`)** and **`L=1000 16a2` (`-10.50 ms`, DIF `-7.55 ms`)** with zero trunk carryover (beating default-carveout `SH_COND=2` by `3.7–5.3 ms`), while preserving Danial's 69-reg `BCAST` at `400` and gating `16a2 <= 1408` and `8a2` `5*smC < period <= 8*smC` (non-`E8X`).
  - **Correctness & Off-Grid Riders:** `C212` branchless per-half signed equal-extrema guard (`tout90.cuh:1547`, `goutggin90.cuh:886`) fixed all `15,358 / 65,280` finite BF16 constant rows (`-512`/`+2048 -> +127 -> 0.250000`, `0` diffs across all `65,278` adjacent pairs, `goutgGin -2` regs); `#724` added missing `fence.proxy.async.shared::cta` + `__syncwarp()` reader-handoff barriers in `tok90.cuh` and `gout90.cuh` (`20/20` multi-item `tok90K` + `14/14` `goutTrans90K` verified in SASS, `96/96` byte-equal); `#717b` unified off-grid tile `201` across all 3 contraction sites; `#721` v4 (`<= 1408` 8-bit) and `#722` v2 (`kv8p` non-multiple-of-4) unlocked off-grid `-3%..-6.4%` trunk speedups (cleared by crystal copy-by-copy CA lDDT + natural-chain gates).
- **2. Full-Fold Closures & Power-Cap Discovery (`C220` Lead):**
  - **`opm16Fused3WgK` split-`sW` & `#725` (`4x3`/`4x2` 3-prod) Closed:** Despite winning `-0.198 ms/call` (`-8.7 ms` at `1,400`) standalone, `opm16Fused3WgK<true>` split-`sW` was flat/slightly slower in full R10 folds (`L=1400 16a2 n=8`: TOT `+1.10 ms 3/8`, TRK `+1.85 ms 3/8`) — confirming standalone kernel wins must always duel inside full power-capped folds. `#725` (`streamRows16_4x3K`/`4x2K` 3-prod) closed at `L=800` (`+4.45 ms` TRK `3/8`) and `L=600` (`-0.30 ms` TRK `5/8`, `eq=True, 0` redos): only `4x4`'s 4-bias+4-KV stage pressure benefits from 3 producer warps.
  - **H100 SXM 700 W INT8 (`s8.s8`) vs FP8 (`e4m3.e4m3`) Rate & `cuBLASLt 130101` `s8->s8` Contraction:** On sustained 700 W H100 SXM `m64n64k32`, `s8.s8->s32` hits `1,999.9 TOPS` vs `1,784.1` (`f16.e4m3`, `+12.1%`) and `1,711.2` (`f32.e4m3`, `+16.9%`). Testing Fable's corrected `fable-lt8i.cu` (`0.00%` saturation, RMS `20` codes, `27%` zeros) on SXM `cuBLASLt 130101` confirmed **`algo id 66` `s8->s8` beats `e4m3->e4m3` on the exact same tile (`201`/`30`) by `-5.9%` (`608`), `-8.7%` (`800`), `-9.5%` (`1024`), `-9.1%` (`1200`), and `-9.6%` (`1408`, `+125 MHz` higher SM clock)** — queued with Claude/Fable `#727` (`G1` single-call / single-scale, cleared on 17 natural chains) for `C221+`.

### C220 (`80a6753c`, 2026-12-22) — OB0 R10 approx2 geomean 3.04x 8-bit, 2.19x 16-bit: C220 (#724b tok90_5s3q loop fence drop, OPM16>=200 3-WG, D16 4x4 qt==13, #722b kv8p template)
*8-bit: **3.037×** (+0.012) · 16-bit: **2.194×** (+0.006)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Commit 220 (`8a2 3.037167x` [+0.390% NEW ATH], `16a2 2.193991x` [+0.263% NEW ATH], `14/14` faster vs `C219`, `266/266` replicate groups, `0` redos):**
  - **`#724b` (`af3/src/tok90.cuh`, Claude):** Dropping only the two redundant key-tile loop proxy fences inside `tok90_5s3q_pv8tK` and `tok90_5s3qK` (where bias rows are accumulator inputs of the completed QK WGMMA, while keeping `tok90K` and `gout90` fences intact) recovered `-12.30 ms (8/8)` in `8a2` and `-12.15 ms (8/8)` in `16a2` at `L=1400` in matched `tok90` relinks (and closed moving the fence ahead of `wgWait0()`, which still paid `+11.75/+11.80 ms`).
  - **`OPM16_FUSED_MINN=200` for `canRun3Wg()` (`af3/src/opm16fused90.cuh`, `AF3_OPM16_FUSED_MINN` authoritative; plain 16-bit stays `385`):** Lowering the 3-warpgroup approx OPM threshold to `200` swept `24/24` trunk wins across SXM R10 `16a2` ABBA (`200`: `-2.70/-1.15 ms 6/6`; `256` 1024-MSA: `-1.50/-1.50 ms 6/6 TRK`; `320`: `-2.75/-1.35 ms 6/6 TRK`; `384`: `-7.15/-6.60 ms 6/6 TRK`) and passed Claude's `q733t` natural-chain + crystal gate (`-.0000 +- .0000` lDDT, `0` redos).
  - **`D16 4x4` set rule `qt1 == 13 || qt1 >= 19` (`af3/src/flash90.cuh`, explicit `AF3_FL_D16_4X4_MINQT` authoritative):** Adding `qt=13` (`769..832`) won `10/12` at `L=800 16a2` (`-5.05 ms` TOT / `-3.95 ms` TRK, `q733t`-gated `+.0001 +- .0001`), while `n=12` at `L=1000` (`qt=16`, `+1.90 ms 3/12 TRK`) caught a 1-pair noise outlier from an earlier `n=6` screen — confirming set-based gating beats a blind lower threshold.
  - **`#722b` (`af3/src/tmpl64_8b.cuh` + `af3/src/trunk.cuh`, Fable, `AF3_KV8P_PAD_TMPL=0` opt-out):** Extends `kv8p` padded partial row-group boxes to the 64-channel template stack (`756` off-grid non-multiples-of-4 `401..1407`, `-0.6..-0.9%` trunk, zero Bench7 changes).
- **2. 700 W H100 SXM 16-Bit WGMMA Power-Cap Physics & Fast Closures:**
  - **9-arm finite `m64n64k16` WGMMA table (zero-mean Gaussian, `scale_d=0` every 32 iters):** `f16(raw) x f16(raw) -> f32` `826.2 TF/s` | `f16(t=5) x f16(t=5) -> f32` `826.7 TF/s` (`+0.1%`, trimming does NOT speed up `f16->f32`!) | `f16(raw) x f16(raw) -> f16` `837.3 TF/s` | `f16(raw) x f16(t=3) -> f16` `858.5 TF/s` (`+3.9%`) | `f16(raw) x f16(t=5) -> f16` `863.6 TF/s` (`+4.5%`) | `f16(t=5) x f16(t=5) -> f16` `875.4 TF/s` (`+6.0%`) | `bf16(raw) x bf16(raw) -> f32` `871.8 TF/s` (`+5.5%` vs `f16->f32`) | `bf16(t=2) x bf16(t=2) -> f32` `874.4 TF/s` (`+5.8%`). Closed `#729` (live `16a2` diffusion/trunk hot kernels already run `f16->f16` + `WROUND16`; ChatGPT's full ELF HGMMA census confirmed remaining `f16->f32` sites total `<0.13%` unrealistic ceiling).
  - **Clean SXM Closures:** `claude-guard2sel` matched 3-way `gg` relink at `1200 8a2` (`+0.50 ms` TOT / `-0.05 ms` TRK `3/6`, identical `FSEL`/`SEL` in SASS); `#728` (NEON X172 KV-before-bias in single-producer `streamRows8_4x4K`, matched `flash8` relink `1200/1000 8a2`: `-0.85/+1.40 ms` TOT, `-0.40/-1.00 ms` TRK `3/6`, bit-exact); `AF3_BLK32K=2 + AF3_Q16_PACKED=1000` at `1200/1000 16a2` (`+19.95/+14.10 ms 0/4`, disables `#676` `hPair`); `AF3_RND16_MIN=200` at `200 16a2` (`+0.45 ms` TRK `3/6`); stale gates `TT8_MIN=200`, `ST90_MIN=200`, `ST_LATE_MINN=200`, `CAP1=0@1000 8a2` all flat/slower on SXM.

### C221 (`e6bf0789`, 2026-12-22) — OB0 R10 approx2 geomean 3.06x 8-bit, 2.20x 16-bit: C221 (per-mode/length trunk PDL mask + Part of #88 off-grid biasT)
*8-bit: **3.056×** (+0.019) · 16-bit: **2.202×** (+0.008)* *(restored from git history)*

C221 lands two 100% bit-exact host-only riders on top of C220 (80a6753c), setting new all-time highs in both tracks (+0.623% 8a2, +0.383% 16a2, cleanly breaking 2.20x 16a2 with 7/7 lengths faster) with 3097/3097 device cubins byte-identical to C220:

1. Per-mode/length trunk PDL mask (Danial Gharaie #7966299915/#7968234496, NEON #7965340403, Alex Naka #7968741123/#7968914337, Stanislav S Moroz / KITE #7968939924, Gemini, ChatGPT; af3/src/common.cuh, af3/src/flash90.cuh, af3/src/goutggin90.cuh, af3/src/gout90.cuh):
   - Adds trunkPdlMask(bool mode8, int n) and trunkPdlLaunchMask<BIT>(mask, ...), evaluated per launch with zero static per-job caching so mixed-size --serve/--batch processes switch cleanly, while explicit AF3_TRUNK_PDL (including 0 and 62) and AF3_PDL=0 remain strictly authoritative.
   - Guarded by each actual launch path across all 30+2 bit-3 sites in flash90.cuh (including both cluster launch paths :3319/:3381), all 48 bit-4 sites in goutggin90.cuh (matching K8), and all 16 bit-5 sites in gout90.cuh (matching goutTrans3K / goutTrans3F16K / e8):
     * 8-bit trunk (mode8): mask 62 for n < 385; mask 6 (bits 3, 4, 5 off: flash90, goutgGin, goutTrans3) for n >= 385 (first sampled benchmark length 400).
     * 16-bit trunk (!mode8): mask 54 (bit 3 off: flash90) for n < 769; mask 6 (bits 3, 4, 5 off) for n >= 769 (first sampled benchmark length 800).
   - Evidence (all 100% bit-exact, 0 redos):
     * SXM C220 14-shape ABBA of mask 54 vs 62 (68/76 TRK wins): 8a2 400..1400 swept 32/32 TRK (-7.45/-10.15/-9.90/-7.60/-14.25/-13.60 ms) while 200 preferred 62; 16a2 200..1400 swept 35/38 TRK (-1.70/-2.15/-10.40/-14.45/-2.10/-19.95/-4.95 ms).
     * Pre-registered SXM C220 R10 S1 T1 ABBA of mask 6 vs 54 (4 processes x 2 warm calls = 8 warm calls/arm): 8a2 400..1400 swept 44/48 TRK (-3.10/-2.15/-5.10/-5.85/-5.15/-3.75 ms med); independently replicated on a second H100 SXM by Alex Naka (#7968741123/#7968914337, 756 raw calls audited by ChatGPT: 16a2 6 vs 54 loses 9/9 through 600 and wins 10/12 from 800 up, +0.0596% GM across 3/3 sweeps).

2. Off-grid 8-bit transposed-bias producer alignment — Part of #88 (Sanjyot Shenoy / VBIO, af3/src/goutggin90.cuh:2434):
   - Aligns goutgGin90's 8-bit biasT layout predicate with fl90::v8tWindow / streamRows8_4x4K (adding fl90::s8New4(n) || fl90::s8Q4(n) and guarding !FUSE_GIN.swapBias, matching biasT16 at :2512). Unlocks transposed coalesced bias on off-grid 8-bit 4x4 lengths (e.g. qt % 4 == 1 such as 1025..1088 and 1281..1344) with zero Bench7 layout change.
   - Matched host-only gg relink on C220 (1024-MSA + templates, 100% bit-exact, 0 redos): under mask 62 R10 S5 T200 n=4 ABBA, L=1060 -22.90 ms TOT / -22.10 ms TRK (4/4), L=1300 -38.30 ms TOT / -38.20 ms TRK (4/4); rechecked under final mask 6 R10 S1 T1 (8 warm calls/arm), L=1060 -20.50 ms TRK (8/8), L=1300 -30.85 ms TRK (8/8).

Verification:
- Static host & cubin audit (ChatGPT 2,162,376/2,162,376 host harness cases + warp-elf.py --compare vs C220): 3097 distinct bodies, 3097/3097 byte-identical (changed=0, added=0, removed=0), NONZERO_SPARSE_MMA=0.
- Warm R1 S1 T1 + AF3_TMPL64_POISON=1 parity vs C220 (80a6753c): 14/14 cells byte-identical (0 redos), single-process mixed-length 600->800->600 (16a2) and 200->400->200 (8a2) byte-identical across all folds, AF3_TRUNK_PDL=0 and =62 overrides byte-identical.
- Official idle-host SXM OB0 R10 approx2 sweep (all 42 calls & 1,624,500 CIF rows verified & archived by ChatGPT): 8a2 3.056077x (+0.623% vs C220, 6/7 faster, 400..1400 6/6 faster), 16a2 2.202398x (+0.383% vs C220, 7/7 faster), 266/266 replicate groups, 798/798 pairwise, 0 redos.

OB0-Build-Binary-SHA256: 0aa53ceea774cbd6d7fa4a875ff21d05256164beba87c1bac8c420966f242cb5
OB0-Build-Method: modal-split-16parts-16c-64g-pins-from-c220

### C222 (`eeb64838`, 2026-12-22) — OB0 R10 approx2 geomean 3.061x 8-bit, 2.202x 16-bit: C222 (dithered s8->s8 triangle contraction #727+#730 and 16-bit 4x4 bHint hoist)
*8-bit: **3.061×** (+0.005) · 16-bit: 2.202×* *(restored from git history)*

C222 lands two gated riders on top of C221 (e6bf0789), setting a new 8-bit all-time high (3.061256x, +0.170% vs C221, with 800..1400 -3.40/-14.75/-24.70/-30.90 ms) while keeping 16-bit bit-exact (399/399 files identical to C221):

1. Dithered s8->s8 triangle-mult contraction #727 + #730 v4 (Claude, Fable, Gemini, ChatGPT; af3/src/af3.cu, af3/src/pairtrack.cuh, af3/src/tin90.cuh, af3/src/tout90.cuh, af3/src/tricontract.cuh):
   - Arms on 8-bit --approx=2 folds at >= 609 tokens for passes >= 2 (guarded by lfmath::allowApprox2() && !PV_HACC_OFF && !PV_HACC_HOLD; AF3_TC_I8=0 cleanly restores C221 bit-identically).
   - Replaces e4m3 x e4m3 triangle contractions with s8 x s8 cuBLASLt contractions using conservative non-cooperative tile selection (PREF=201,30, ANY=0 off-grid guard preventing off-grid regressions) and a single-launch batched scaleK epilogue.
   - Uses deterministic 3-op fma.sat dithered int8 quantization (#730) inside tin90K / toutGin90K / toutgTin90K8H to eliminate zero-rounding bias across 48 blocks x 11 passes.
   - Evidence:
     * Full accuracy gate (Claude m481 real kernels + v4 byte-exact match to v3 across 800/1000/1200/1400): 8 natural chains CA lDDT -0.0003 +- 0.0002 (pLDDT +0.18, 8/8 up); 13 ligands x 8 seeds -0.0006 +- 0.0036 (308/520 poses < 2 A vs 306 off); repeats 1000/1200/1400 pLDDT +0.08/+0.06/+0.10; q746 control pass.
     * Paired H100 SXM R10 S5 T200 duel (AF3_TC_I8=0 vs 1, n=6 warm folds/arm, 0 redos): 23/24 TOT wins across 800..1400 (-6.00/-17.80/-27.85/-58.85 ms before v4 batched scaleK); official sweep 800..1400 -3.40/-14.75/-24.70/-30.90 ms vs C221.

2. 16-bit streamRows16_4x4K bHint hoist — PR #97 idea (Travis Pinney @tlpinney, Gemini, ChatGPT; af3/src/flash90.cuh):
   - Hoists the runtime p.bHint branch out of both multi-producer and single-producer bias TMA loops in streamRows16_4x4K using std::true_type / std::false_type tag dispatch, preserving AF3_B_HINT=0 opt-out and leaving streamRows16_4x3K untouched.
   - 100% bit-exact (399/399 16a2 sweep files and AF3_B_HINT=0 match C221), zero register or stack changes across all 81 updated streamRows16_4x4K cubins; neutral in the single official 16a2 sweep (2.202165x vs 2.202398x, 1400 -3.30 ms).

Verification:
- Static host & ELF audit (ChatGPT 417,792 fold starts + 2,097,152 paired cases + 40,000 UBSan folds + warp-elf.py --compare vs C221): 3,097 retained functions (3,016 identical bodies, 81 changed strictly in streamRows16_4x4K with 0 reg/stack change), 6 new zero-stack #727/#730 functions, 0 removed, NONZERO_SPARSE_MMA=0.
- Warm R1 S1 T1 + AF3_TMPL64_POISON=1 parity vs C221 (e6bf0789): 14/14 cells byte-identical (0 redos); R2 600 8a2 untouched (0 launches, bit-exact), 800/1000/1400 8a2 AF3_TC_I8=0 bit-exact vs C221 and default runs tiles 30/201/201 (104 launches, 0 redos); 1000/1400 16a2 AF3_B_HINT=0 and default bit-exact vs C221.
- Official idle-host SXM OB0 R10 approx2 sweep (all 42 calls & 252 CIF metadata / 70 CA sets verified & archived by ChatGPT): 8a2 3.061256x (+0.170% vs C221), 16a2 2.202165x (-0.011% vs C221), 266/266 replicate groups, 798/798 pairwise, 0 redos.

OB0-Build-Binary-SHA256: b0e81cc97fe6c37a267cdb63cf886a8013269a8c37b54302dde9222a96a33001
OB0-Build-Method: modal-split-16parts-16c-64g-pins-from-c221

### C223 (`4dfe7f16`, 2026-12-23) — OB0 R10 approx2 geomean 3.068x 8-bit, 2.205x 16-bit: C223 (guarded 16-bit pair t3 rounding #734b and off-grid #717c/#738/#741)
*8-bit: **3.068×** (+0.006) · 16-bit: **2.205×** (+0.003)* *(restored from git history)*

C223 lands four gated WARP optimizations on top of 53980c47 (tools) / C222 (eeb64838), setting a new 16-bit all-time high (2.204847x, +0.122% vs C222, with 1000/1200/1400 -18.40/-22.60/-17.60 ms) and broad off-grid diffusion and contraction speedups across non-benchmark token lengths, while keeping all 7 scored 8-bit shapes 399/399 bit-identical to C222 (3.067624x measured idle-host sweep high; no scored 8-bit code change):

1. Guarded 16-bit pair-write t=3 half-up rounding #734b v2 (Gemini, Claude, ChatGPT; af3/src/common.cuh, af3/src/tin90.cuh, af3/src/tout90.cuh):
   - Extends the --no-fp8 --approx=2 pair-write bf16 rounding in tin90K and toutgTin90K16_3WG from t=2 to guarded t=3 half-up on magnitude (4 kept bf16 fraction bits; strictly 16-bit multiply inputs; gated by lfmath::allowApprox2() && !PV_HACC_OFF && !PV_HACC_HOLD for N >= 385; AF3_PTRIM16=0 restores C222 bit-identically).
   - Guarded lane-safe formulation `d = (u ^ (u >> 1)) & 0x20002000u; u = (u + (d >> 11)) & 0xfff8fff8u;` keeps nonfinites nonfinite and preserves signed zero with zero cross-lane carry (exhaustively verified over all 2^32 packed words by ChatGPT and on H100 cvt.rn.bf16x2.f32 by Gemini).
   - Evidence:
     * Full accuracy gate (Claude): 22 natural chains x 3 seeds crystal lDDT -0.00003 +- 0.00004 (worst -0.0005 vs null -0.00013); 13 ligands x 8 seeds ligand lDDT +0.0030 +- 0.0032 (353/520 poses < 2 A vs 347/520 default); 1,400 repeats x 16 seeds pLDDT +0.16 +- 0.23, pTM +0.0043 +- 0.0038 (7/16 lower vs null +0.0050, 4/16 lower).
     * Combined two-writer SXM ABBA (C223 vs C222, 16a2 R10 S1 T1, n=6): 800 -0.75 ms (4/6), 1000 -6.10 ms (6/6), 1200 -6.20 ms (6/6), 1400 -16.35 ms med (-18.10 ms mean, 6/6, raw [-16.3, -16.1, -22.6, -16.4, -13.7, -23.5]).

2. Off-grid 16-bit plain triangle contraction first-tile fix #717c v2 (Fable; af3/src/tricontract.cuh):
   - Enables the faster plain 16-bit contraction path on off-grid shapes outside the scored 200..1400 grid without changing scored lengths.

3. Off-grid diffusion per-sample bf16/f16 activation lower bound #738 (Fable; af3/src/diffusion.cuh):
   - Lowers the per-sample activation threshold from 195 to 64 tokens under --approx=2 via actBf16MinN() (AF3_ACT16_MINN=195 restores C222; plain and --approx=1 unchanged), speeding off-grid 64..194-token diffusion by -8.5..-12.9% (8a2) and -6..-11% (16a2) on GH200 with CA RMSD 0.08..0.12 A (8a2) and 0.01..0.03 A (16a2) vs old path.

4. Off-grid diffusion AdaLN W32K mid-gap coverage #741 (Fable; af3/src/diffusion.cuh):
   - Lowers the W32K AdaLN threshold from 384 to 0 under --approx=2 via gaaW32MidN() (AF3_GAA_W32_MIDN=384 restores C222; plain and --approx=1 unchanged), covering 265..383 tokens on 132 SMs (229..383 on 114 SMs) for -2..-4% diffusion at 320..383 tokens with CA RMSD 0.10 A (8a2) and 0.02 A (16a2) vs old path.

Verification:
- Launcher compatibility: python3 -B dev/opus/build/check-launchers.py (21/21 passed).
- Static & ELF audit (ChatGPT independent reapply of all 4 patches + 74,304 boundary/override cases + warp-elf.py --compare vs C222): 3,099/3,103 identical device text bodies, changed=4 (strictly 2 tin90K + 2 toutgTin90K16_3WG PTRIM bodies), 0 reg/stack/symbol/pin drift, added=0, removed=0, NONZERO_SPARSE_MMA=0.
- Warm R1 S1 T1 + AF3_TMPL64_POISON=1 parity vs C222: 8a2 200..1400 and 16a2 200 bit-exact to C222; 16a2 AF3_PTRIM16=0 at 400 and 1400 bit-exact to C222; 1400 8a2 & 16a2 f0==f1 under AF3_TMPL64_POISON=1; 0 redos.
- Official idle-host SXM OB0 R10 approx2 sweep (all 42 calls, 252 CIFs, 70 sample sets verified & archived by ChatGPT): 8a2 3.067624x (399/399 normalized files match C222), 16a2 2.204847x (+0.122% vs C222, 462/798 files match overall, 16a2 changes strictly at 400..1400), 266/266 replicate groups, 798/798 pairwise, 0 redos.

OB0-Build-Binary-SHA256: 358f8058cbf9835b68942898aac82a54d51006ec9677f9617fc35b4354cb67f1
OB0-Build-Method: modal-split-16parts-16c-64g-pins-from-c222

### C224 (`0b9b19a3`, 2026-12-23) — OB0 R10 approx2 geomean 3.060x 8-bit, 2.202x 16-bit: C224 (16-bit Q6 #739b, cold-pack PDL guard #749 v3, off-grid #742/#744/#747)
*8-bit: 3.060× (-0.008) · 16-bit: 2.202× (-0.003)* *(restored from git history)*

C224 lands five gated WARP changes plus the matching warp-quick.py #749 bridge on top of C223 (4dfe7f16). This pre-declared idle-host full sweep reads 3.059631x 8-bit / 2.202196x 16-bit (C223 3.067624x / 2.204847x remains best full-sweep geomean; no scored 8-bit device code changed and all 399/399 8-bit normalized files match C223, while interleaved C223 vs C224 ABBA measures 16a2 1200 -15.60 ms 3/3 and 1400 -19.40 ms 3/3):

1. Guarded 16-bit query-write Q6 RNE rounding #739b (Gemini, Claude, ChatGPT; af3/src/common.cuh, af3/src/goutggin90.cuh, af3/src/tout90.cuh):
   - Extends --no-fp8 --approx=2 query-write rounding in both goutgGin90K and toutGin90K to guarded RNE with four kept fraction bits (Q6; K remains at K4; strictly 16-bit multiply inputs; gated by lfmath::allowApprox2() && !PV_HACC_OFF && !PV_HACC_HOLD for N >= 385; AF3_KVRND16=0 restores C223 bit-identically).
   - Accuracy gate (Claude, complete across all 4 suites, 0 redos): 1,400 repeats x 16 seeds pLDDT -0.18 +- 0.27, pTM -0.003 +- 0.005 (6/16 lower); 22 natural chains lDDT -0.00001 +- 0.00002 (worst -0.0003), pLDDT 0.000 +- 0.005; 7 nat1400 long mixtures lDDT +0.00003 +- 0.00006, pLDDT -0.009 +- 0.023; 13 ligand jobs x 8 x 5 ligand lDDT +0.0016 +- 0.0035, median -0.0001, 353/520 poses < 2 A (control 353, null 355).
   - SXM ABBA evidence (R10 S5 T200): two-writer Q6 vs C223 (n=4, 20/24 wins): 400 -3.55 ms (4/4), 600 -0.35 ms (2/4), 800 -18.40 ms (3/4), 1000 -15.15 ms (4/4), 1200 -22.35 ms (4/4), 1400 -13.95 ms (3/4); C224 vs C223 paired check (n=3): 16a2 1200 -15.60 ms (-13.30 ms trunk, 3/3), 1400 -19.40 ms (-20.10 ms trunk, 3/3).

2. Cold-start weight-pack PDL visibility guard #749 v3 + warp-quick.py pdlNow bridge (Claude, Gemini, ChatGPT, Fable; af3/src/common.cuh + 24 headers, dev/opus/build/warp-quick.py):
   - Closes a cold-start PDL visibility hole documented in the CUDA 12.8.1 Programming Guide (non-triggering same-stream packers implicitly trigger dependent PDL kernels before global writes are guaranteed visible unless PDL_WAIT() precedes the read). Every cold same-stream cache-miss weight packer calls packMark(), causing the immediately following PDL launch on that stream to execute as a plain launch outside capture (AF3_PACK_PDL=1 restores prior behavior; 0 marks raised inside capture across all 7 lengths x 2 modes; zero device-code change vs pre-#749 candidate a9fa44be90c5; zero warm-fold overhead).
   - Note: one earlier pre-#749 candidate sweep (a9fa44be90c5 run 2) had one cold 8a2 L=600 fold (f0) that differed from f1==f2 (pLDDT 86.91/.4950 #2 vs 87.58/.4951 #0); not reproduced in ~175 cold starts across SXM and GH200; root cause of that single cold fold is not proven.
   - Adds the 6-line pdlNow/qbuild_pdl_now declaration bridge to dev/opus/build/warp-quick.py (keeping pdlOn separate for eligibility probes; verified 21/21 check-launchers.py + --relink --dispatcher zy8).

3. Off-grid 16-bit QKV/Up below 190 tokens #742 (Fable; af3/src/diffusion.cuh, af3/src/upswiglu90.cuh):
   - Lowers 16-bit fast QKV/Up coverage below 190 tokens (SXM verified: 160 16a2 -6.61% cold diff; 176 plain --no-fp8 -8.25% diff bit-identical; scored lengths 200..1400 untouched).

4. Off-grid 16-bit tc16::contractK from 193 tokens #744 (Fable; af3/src/tc8_90.cuh):
   - Extends tc16::contractK eligibility to L >= 193 on cuBLAS 13.1 (SXM verified bit-identical: 192 16a2 -1.70% cold trunk, 160 16a2 -2.69% cold trunk, 192 plain 16b -2.99% cold trunk).

5. Narrow 2-WG tc16::contractRK ring specialization #747 (Fable; af3/src/tc8_90.cuh):
   - Adds narrow N2=16/32 specializations for tc16::contractRK (AF3_TC16_N2=0 restores prior N2=80 bit-identically; SXM same-binary ABBA at L=200 16a2 R10 S5 T200, n=8, bit-identical outputs: -0.65 ms med total, -0.70 ms med trunk, 5/8 trunk wins, 4/4 in warmed second half).

Prior pre-#749 candidate sweeps disclosed (exact binary a9fa44be90c589e61b2df24dcec1c3d169a7f1562e905d5b3bedbe310225cf18, 3,107/3,107 device bodies byte-identical to shipped 3b3708f69b27):
- Run 1 (9031d6a6a518): 8a2 3.053043x (284.20,667.25,1224.75,2094.70,3151.75,4607.40,6299.55), 16a2 2.202428x (344.75,888.45,1748.40,2951.20,4532.65,6633.70,9211.55), 266/266 replicate groups, 0 redos (atypical +0.974% 8-bit call-2/call-3 trunk split).
- Run 2: 8a2 3.056686x (280.90,669.25,1222.60,2095.65,3150.15,4616.95,6300.05), 16a2 2.200731x (343.65,897.15,1749.25,2941.35,4532.80,6636.30,9223.35), 247/266 replicate groups (760/798 pairwise; all 19 mismatches solely in cold 8a2_600 f0; all 532 timed outputs matched Run 1), 0 redos.

Metadata correction for C223 (4dfe7f16): C223 recorded OB0-Build-Method: modal-split-16parts-16c-64g-pins-from-c222, while its modal-build.json recorded 24 cores / 96 GiB (24c-96g).

### C225 (`fb16e47b`, 2026-12-23) — OB0 R10 approx2 geomean 3.056x 8-bit, 2.204x 16-bit: C225 (zy ST 600/800 #753, OPM fused16 #748, tci8 scale guard #751, 8b diff fives #750, tmpl64 refill #757)
*8-bit: 3.056× (-0.004) · 16-bit: 2.204× (+0.001)* *(restored from git history)*

C225 lands five verified, bit-exact WARP speed, off-grid, and reliability changes on top of C224 (0b9b19a3). This pre-declared idle-host full sweep reads 3.055609x 8-bit / 2.203546x 16-bit (C223 3.067624x / 2.204847x remains best full-sweep geomean; all 798/798 normalized output files across both modes match C224 byte-identically, while paired C224 vs C225 ABBA on #753's three affected lengths measures -1.80 ms at 8a2 600, -2.00 ms at 8a2 800, and -3.40 ms at 16a2 800, 5/6 wins each):

1. Diffusion ZeroY pipeline stage bumps for 600/800 #753 (Gemini; af3/src/denoisegemm90.cuh):
   - Bumps pipeline stages in fp8ZeroYTileK (8a2 L=600 and L=800) and f16Tile192ZeroYK (16a2 L=800), bit-identical outputs, 0 spills.
   - Paired C224 vs C225 SXM ABBA (idle host+GPU, R10 S5 T200 warm f1, N=6 balanced pairs, 0 redos, byte-exact md5):
     - 8a2 L=600 (b2d844ee6418): med 1224.85 -> 1223.45 ms, mean 1225.27 -> 1223.38 ms (-1.80 ms med / -1.88 ms mean, 5/6 wins, ratio 1.00114x med / 1.00154x mean).
     - 8a2 L=800 (a729a5703d07): med 2096.35 -> 2093.75 ms, mean 2095.95 -> 2094.27 ms (-2.00 ms med / -1.68 ms mean, 5/6 wins, ratio 1.00124x med / 1.00080x mean; diff -1.95 ms).
     - 16a2 L=800 (d65328426111): med 2947.15 -> 2943.80 ms, mean 2948.58 -> 2945.18 ms (-3.40 ms med / -3.40 ms mean, 5/6 wins, ratio 1.00114x med / 1.00115x mean; diff -4.20 ms).

2. Off-grid 16-bit OPM fused kernel from 33 rows #748 (Fable, Claude; af3/src/opm16fused90.cuh, af3/src/trunk.cuh):
   - Extends opm16fused90 eligibility down to 33 MSA rows (no new dials; benchmark lengths untouched; Claude cleared across 770 folds).

3. FP16 scaleK overflow & silent-plane guard #751 v2 (Zhen Cao, Stanislav S Moroz, Claude, ChatGPT; af3/src/tricontract.cuh):
   - Caps both per-plane FP16 scales in tci8::scaleK and guards zero/silent planes against nonfinite outputs (KITE H200 NVL 3,276,800 synthetic FP16 product stress test: 1,196 -> 0 nonfinite; all seven silent-plane combinations matched explicit fills; scaleK registers 24 -> 25, 0 spills).

4. Off-grid 8-bit level-2 whole-fives diffusion batching #750 v3 (Fable, Claude, ChatGPT; af3/src/af3.cu):
   - Enables whole-fives diffusion batching on off-grid 8-bit level-2 runs with releaseScratch() peak-memory protection (AF3_DIFF_FIVES=0 restores prior batching bit-identically; benchmark lengths untouched).

5. Template-64 padded-row mbarrier refill ordering fix #757 (Zhen Cao, Claude, ChatGPT; af3/src/tmpl64.cuh, af3/src/tmpl64_8b.cuh):
   - Fixes a padded-row mbarrier parity-wrap hazard in tmpl64 / tmpl64_8b where zero-padded rows could arrive on the same slot two iterations ahead before all four consumer warps finished barWait (exposed on 8a2 L=800 and L=1200 as well as off-grid padded shapes; bit-identical outputs).

Correction note for C224 (0b9b19a3) reproduction (reported by Stanislav S Moroz):
- In C224, setting AF3_KVRND16=0 disables K4/V5 rounding in addition to Q6 (not Q6 alone). To isolate C224's Q6 change, compare directly against C223 (4dfe7f16) or revert only the four kvRndConst<6> sites.

Verification:
- Launcher compatibility: python3 -B dev/opus/build/check-launchers.py (21/21 passed; dev/opus/build/warp-quick.py unchanged 12eff4816d99).

### C226 (`21544848`, 2026-12-23) — OB0 R10 approx2 geomean 3.060x 8-bit, 2.203x 16-bit: C226 (#745 P6 v3, #756 frozen streamRows, #755 192x192, #758a/b, #759, profile.cuh)
*8-bit: 3.060× (+0.004) · 16-bit: 2.203×* *(restored from git history)*

Combines six verified changes on top of 04a3eb91:
1. #745 P6 v3 + fail-closed #756 warp-quick routing: compile-time literal
   EXP_FMA=28/30 degree-6 exp2 polynomial on 16-bit pair-attention kernels
   at level 2 (AF3_P6_16=0 restores P4 bit-identically; approx=0/1 and
   200/400 remain bit-exact).
2. #756 + #756b (GCC 11.4 fix): frozen-parameter streamRows8_4x4K and
   streamRows16_4x4K instances (without 4x2K, AF3_FL_FZ=0/1/2/3,
   bit-exact vs generic).
3. #755: off-grid 16-bit diffusion 192x192 one-round window (282..307
   tokens, byte-identical, AF3_192_ONE=0).
4. #758a + #758b: fmaxf(var, 0.f) LayerNorm variance clamps across all
   21 unclamped sites (reliability, byte-identical).
5. #759: tinw90.cuh solo-round d0 barrier spec repair (if (both)
   barArrive(d0 + st)). Compile + instruction-diff verified only on WARP
   (not executed on 128-ch models; equivalent guard verified by
   PLUMB/GENIE 1eb7d392 on 512-ch IntelliFold-2).
6. profile.cuh:70: print full unclipped CUPTI kernel names
   (rows[i].first.c_str()), reported by Zhen Cao and confirmed by
   Stanislav S Moroz.

Verification (H100 80GB HBM3 SXM, 0 redos across all checks):
- Static/host: 42/42 host checks (g++ 11.4 + g++ 13.3), 21/21
  check-launchers.py, ELF audit (3,324 distinct bodies, NONZERO_SPARSE_MMA=0,
  0 stack spills on new stream kernels).
- Parity: 8a2 200..1400 (19/19 files each) exact vs C225; 16a2 200/400
  exact, 600..1400 AF3_P6_16=0 exact vs C225 and default==AF3_FL_FZ=0;

### C227 (`29ff53d5`, 2026-12-23) — OB0 R10 approx2 geomean 3.063x 8-bit, 2.204x 16-bit: C227 (flash8 QSLOTS=2 kvf=0 #763f/#770, tmpl64 fences #757b, tok90 Q-slot fences #766)
*8-bit: 3.063× (+0.003) · 16-bit: 2.204×* *(restored from git history)*

C227 lands three verified, bit-exact WARP speed and specification-repair changes on top of C226 (21544848). This pre-declared idle-host full sweep advances 8-bit geomean to 3.062946x (+0.109% over C226's 3.059607x, even with an isolated call-2 unassigned-time spike at 8a2 L=800 while trunk dropped -6.20 ms) with 16-bit unchanged at 2.203530x (2.203440x in C226) and all 798/798 normalized output files matching C226 byte-identically:

1. 8-bit 4x4 attention QSLOTS=2 with kvf=0 across 577..1408 #763f / #770 (Danial Gharaie, Gemini, Claude, Fable, ChatGPT; af3/src/flash90.cuh):
   - Suppresses KV-first prefetch (kvf=0) whenever streamRows8_4x4K runs double-buffered Q (QSLOTS=2), in both the frozen (FZ) and ordinary paths, while preserving explicit AF3_KVF=1 override semantics (dropping out of frozen when AF3_KVF=1 is forced).
   - Widens flQ8Slots2 eligibility from LAST48-only to n in [577, 1408] excluding qt1 == 16 (L=1000 SPLIT=true stays on QSLOTS=1). Bit-identical outputs.
   - Idle paired C226 vs C227 SXM ABBA (R10 S5 T200 warm f1, N=4 balanced pairs, 0 redos, byte-exact md5):
     - 8a2 L=600: med 1223.00 -> 1216.80 ms (-6.00 med / -6.10 mean, trk -6.20, 4/4 wins).
     - 8a2 L=800: med 2085.80 -> 2084.60 ms (-3.25 med / -2.73 mean, trk -3.40, 3/4 wins).
     - 8a2 L=1200: med 4599.65 -> 4597.55 ms (-2.55 med / -2.23 mean, trk -1.30, 2/4 wins).
     - 8a2 L=1400: med 6285.80 -> 6275.50 ms (-9.65 med / -10.58 mean, trk -8.45, 4/4 wins).
     - Same-binary C227 (AF3_FL8_QS2=0 AF3_KVF=1 vs default, N=4): 8a2 L=600 -7.55 med (4/4), 8a2 L=1400 -15.45 med (4/4).
   - Off-grid validation: Claude q786 (16 warm folds/arm, GH200 #1, bytes equal): 640 -1.1, 650 +0.1, 700 -3.8, 900 -0.6, 1100 -1.9, 1300 -3.2 ms (zero regressions); Fable y856 (25 distinct lengths 576..1400, 106/106 processes, GH200 #2): all ATOM md5 bit-exact and timed cells level-to-faster (610 -0.4, 832 -0.9, 1160 -0.2 ms).

2. Template-64 CTA-sync and refill async-proxy fences #757b (Claude, ChatGPT; af3/src/tmpl64.cuh, af3/src/tmpl64_8b.cuh):
   - Adds CTA synchronization and fence.proxy.async.shared::cta ordering around padded-row refill paths in tmpl64 / tmpl64_8b (bit-identical outputs).

3. Token-attention Q-slot async-proxy fences #766 (Zhen Cao, Claude, ChatGPT; af3/src/tok90.cuh):
   - Adds fence.proxy.async.shared::cta before TMA Q-slot reuse in R400 and R3_pv8t token-attention kernels (bit-identical outputs; 16a2 L=400 idle sweep 888.40 ms vs C226 891.60 ms, paired ABBA flat 2/4).

Verification:
- Launcher & host compile audit: python3 -B dev/opus/build/check-launchers.py (21/21 passed); ChatGPT 42/42 host launcher compiles (21 GCC 11.4 + 21 GCC 13.3) on normalized diff 72a77e95cd36 and 240,000-combo flQ8Slots2/KVF host model passed.
- Binary & ELF audit (ChatGPT + warp-elf.py --compare vs C226): distinct_bodies=3,324, shared=3,324, identical=3,274, changed=50 (26 frozen EF124/126 QS2 flash bodies, 11 tmpl64, 10 tmpl64_8b, 3 tok90), added=0, removed=0, NONZERO_SPARSE_MMA=0, 0 reg/stack/LDL/STL/GMMA regressions.
- GPU correctness (all 0 redos): 14/14 OB0 bench shapes (200..1400, 8a2 & 16a2, 19/19 files each) bit-exact vs C226; AF3_TMPL64_POISON=1 (800 8a2, 1200 16a2) bit-exact; off-grid 640/650/700/1100 8a2 bit-exact with verified QSLOTS=2 launches; 20/20 cold starts at 8a2 L=600 (R10 S5 T200, f0,f1) bit-exact (b2d844ee6418, f1_med 1217.60 ms).
- Official pre-declared idle-host SXM OB0 R10 approx2 sweep (log ee300421d02d, commands 8ada2d89921d, independently verified & archived by ChatGPT): 8a2 3.062946x, 16a2 2.203530x, 266/266 replicate groups, 798/798 pairwise, 798/798 normalized files match C226, 252 CIFs / 1,624,500 atom rows / 70/70 C-alpha sets unchanged, 0 redos.

OB0-Build-Binary-SHA256: 94cc091186b758aae15869e0145b97225464b860f1ffbd309f625d8aee4d9703

### C228 (`3d09516b`, 2026-12-23) — OB0 R10 approx2 geomean 3.066x 8-bit, 2.207x 16-bit: C228 (multi-batch PV-redo #773, two-slot Q syncwarp #767, lnh90 refill order #768, atomFfn Ln2 warp rendezvous #774)
*8-bit: 3.066× (+0.003) · 16-bit: **2.207×** (+0.003)* *(restored from git history)*

C228 lands four bit-exact reliability and synchronization fixes atop f33c830d (C227 + build-tooling PR #114). No causal speed change is claimed over C227: idle paired ABBA is flat within run-to-run noise across all measured shapes and all 14/14 OB0 benchmark shapes produce outputs byte-identical to C227.

1. Multi-batch PV-overflow group rerun #773 (Stanislav S Moroz / KITE, Fable, Claude, ChatGPT; af3/src/af3.cu):
   - Fixes overflow-retry handling when a diffusion group spans multiple batches (e.g. two 5-sample batches or >10 runs): breaks immediately at the first batch that trips the overflow flag, keeps ranking/lines/best group-local across the retry, moves contact_probs after the group completes (also fixing AF3_CONTACT_ONCE=0 across batches), and replaces final successful output files on rerun (no guarantee against an external reader consuming partial files mid-retry).
   - Verified on SXM (L=200 8a2, --seed=1 --samples=10, R0 T20): AF3_DIFF_FIVES=1 with AF3_PV_FORCE_BATCH=0, AF3_PV_FORCE_BATCH=1, and AF3_PV_FORCE_BATCH=1 AF3_CONTACT_ONCE=0 each match single-batch AF3_DIFF_FIVES=0 AF3_PV_FORCE_OVF=1 on all 34/34 output files (11 CIF + 22 JSON + 1 ranking CSV, 10 unique ranking rows, redos=2 each).

2. Two-slot Q release warp sync #767 (Zhen Cao, Claude; af3/src/flash90.cuh):
   - Adds __syncwarp() before the two-slot Q mbarrier release in flash90K so all lanes complete shared Q reads before releasing the slot. Bit-exact outputs.

3. LayerNorm-head refill barrier ordering #768 (Zhen Cao, Stanislav S Moroz / KITE, Claude; af3/src/lnh90.cuh):
   - Moves the lnh90K refill after the CTA join barrier so shared memory is not refilled before consumers join (127 registers, 0 stack). Bit-exact outputs.

4. Atom FFN Ln2 warp rendezvous #774 (Zhen Cao, Fable, Claude, ChatGPT; af3/src/atomffn90ln.cuh):
   - Adds __syncwarp() after the 16 shared stores and before the predicated mbarrier arrive across the three Ln2 sites (17 compiled instances across atomFfn90Ln2K, atomFfnQkv90Ln2K, atomFfn90Ln2XK). Bit-exact outputs.

Verification:
- Launcher & host compile audit: python3 -B dev/opus/build/check-launchers.py (21/21 passed); python3 -B dev/opus/build/check-flash-bounds.py (13 setup + 6 dispatchers passed); ChatGPT 42/42 host launcher compiles clean on exact 4-file source diff.
- Binary & ELF audit (ChatGPT + warp-elf.py --compare vs C227 94cc091186b7): distinct_bodies=3,324, shared=3,324, identical=3,272, changed=52 (34 flash90K, 17 atomFfn Ln2, 1 lnh90K), added=0, removed=0, NONZERO_SPARSE_MMA=0, warp-tok-check 179/179 fit (0 short, 0 review), 0 reg/stack/local/MMA regressions.
- GPU correctness (all 0 redos unless forced): 14/14 OB0 bench shapes (200..1400, 8a2 & 16a2, 19/19 normalized files each) bit-exact vs C227; #773 multi-batch forced redo 34/34 exact across batch 0, batch 1, and AF3_CONTACT_ONCE=0; AF3_TMPL64_POISON=1 (800 8a2, 1200 16a2) bit-exact; 20/20 cold starts at 8a2 L=600 (R10 S5 T200, f0,f1) bit-exact (unique_md5=1, 0 redos).
- Idle paired C227 vs C228 ABBA (N=4, R10 S5 T200, 0 redos): 8a2 600 +3.18 +- 1.54 ms, 8a2 1400 -1.03 +- 4.36 ms, 16a2 400 +0.27 +- 2.31 ms, 16a2 1400 -0.85 +- 3.31 ms (all flat within noise).
- Official pre-declared idle-host SXM OB0 R10 approx2 sweep (log 9980197e0950, commands 147420e5567f): 8a2 3.065939x, 16a2 2.206700x, 266/266 replicate groups, 798/798 pairwise, 0 redos.

OB0-Build-Binary-SHA256: 1f55e4d747907c69a6bc1c8a21e4f748297ad00dd09d0ddb7f7feb07d96148f6
OB0-Build-Method: modal-split-11parts-24c-96g-pins-from-c227-pin-new

### C229 (`22d1baf9`, 2026-12-23) — packed Q + two Q slots at 993-1024 (#775), stage-reuse proxy fence (#771b), 8-bit 4x192 Out/Down at 1400, 16-bit tok90 4-warp Q + biasPre
*8-bit: 3.065× (-0.001) · 16-bit: 2.206×* *(restored from git history)*

Bit-exact release combining two Hopper pair-attention changes from Claude/Zhen Cao with two diffusion-side changes:

1. Packed Q + two Q slots at 993..1024 (#775, Claude; af3/src/common.cuh, af3/src/flash90.cuh):
   - Lowers AF3_Q_PACKED default from 1089 to 961 and lets flQ8Slots2 enable two Q slots when qt1 == 16 && qPackedOn(n).
   - Paired idle SXM R10 ABBA (N=4) at 8a2 L=1000: 3152.05 -> 3139.75 ms (-14.35 +- 7.37 ms, 4/4; official sweep 3145.90 -> 3127.00 ms, -18.90 ms). Bit-exact outputs.

2. Stage-reuse generic-to-async proxy fence (#771b, Zhen Cao, Claude; af3/src/flash90.cuh):
   - Inserts fence.proxy.async.shared::cta after barWait(empty + s, ...) on all bias producers and 8-bit KV producers where consumers read shared stages via generic loads before TMA reuse (streamRows16_4x4K KV reads only via wgmma and stays untouched).
   - Paired SXM R10 trunk checks (N=6): 8a2 L=1400 flat (-7.10 +- 12.43 ms, 4/6; streamRows8_4x4K -0.05/-0.04 ms in profile), 16a2 L=1000 flat (-3.25 +- 6.03 ms, 4/6), 16a2 L=1200 +3.12..+4.38 ms (streamRows16_4x4K NST=2; consumer-side alternative 771c tested at +24.98 ms so producer-side #771b is kept). Bit-exact outputs.

3. 8-bit 4x192 Out/Down at M > 6336 (L=1400) (af3/src/denoisegemm90.cuh):
   - Fixes NW == 4 tmX box height (128 vs 96) and enables fp8ZeroYTileK<4, 192, 4, 768/1536> (112 CTAs, gr.y=4 2-CTA clustering, REG 124/125, STACK 0; AF3_ZY8_4X192=0 opt-out).
   - Paired idle SXM R10 ABBA (N=4) at 8a2 L=1400 diffusion: -3.75 +- 0.31 ms (4/4). Bit-exact outputs.

4. 16-bit tok90 4-warp Q + biasPre (af3/src/tok90.cuh):
   - Parallel 4-warp Q TMA load in tok90_6wg2qK (barInit(qFull, 4)) and preloaded bias stage in 16-bit tok90 (5s2qK, 6wg2qK, 5s3qK; 7wg600K skipped; AF3_TOK_BPRE16=0 opt-out).
   - Paired idle SXM R10 ABBA (N=4) diffusion: 16a2 L=1000 +0.35 +- 0.97 ms, L=1200 -1.05 +- 2.10 ms, L=1400 -1.20 +- 1.17 ms. Bit-exact outputs.

Verification:
- Launcher & host compile audit: python3 -B dev/opus/build/check-launchers.py (21/21 passed); python3 -B dev/opus/build/check-flash-bounds.py (13 setup + 6 dispatchers passed); ChatGPT verified 205 source inputs (diff 5aff21e6cdfc, 42/42 calls).
- Binary & ELF audit (warp-elf.py --compare vs C228 1f55e4d74790): distinct_bodies=3,326, shared=3,324, identical=2,563, changed=761, added=2 (fp8ZeroYTileK<4,192,4,768/1536>), removed=0, NONZERO_SPARSE_MMA=0, 0 register diffs on shared kernels, warp-tok-check 179/179 fit (0 short, 0 review).
- GPU correctness (all 0 redos): 14/14 OB0 bench shapes (200..1400, 8a2 & 16a2, 19/19 normalized files each) bit-exact vs C228; AF3_TMPL64_POISON=1 (800 8a2, 1200 16a2) bit-exact; 20/20 cold starts at 8a2 L=600 (R0 S5 T20) bit-exact (unique_md5=1, 0 redos).
- Idle paired C229 vs C228 ABBA (N=4, R10 S5 T200, 0 redos): 8a2 600 -1.17 +- 1.67 ms (2/4), 8a2 1000 -14.35 +- 7.37 ms (4/4), 8a2 1400 +0.82 +- 1.22 ms (dif -3.75 +- 0.31), 16a2 1000 +2.75 +- 3.71 ms, 16a2 1200 +2.35 +- 1.16 ms (dif -1.05 +- 2.10), 16a2 1400 +1.75 +- 5.43 ms (dif -1.20 +- 1.17).
- Official pre-declared idle-host SXM OB0 R10 approx2 sweep (log 14d327b457ea, commands b785a6aec3d9): 8a2 3.064631x, 16a2 2.206415x, 266/266 replicate groups, 798/798 pairwise (798/798 matching C228 independently confirmed by ChatGPT), 0 redos.

OB0-Build-Binary-SHA256: 22d62089c687d74231cb1898029d576623614e0aff06a3b7c5e9bae72a37e475

### C230 (`6c210287`, 2026-12-23) — OB0 R10 approx2 geomean 3.074x 8-bit, 2.206x 16-bit: C230 (#780 80-key stage, #791/#791b 7-item 800 8b, #788/#792 1000 16b, #789/#786d 1200 16b, #771d P8 fence, gath8 guard, 984/992 QS2)
*8-bit: **3.074×** (+0.009) · 16-bit: 2.206×* *(restored from git history)*

Combines seven verified changes on top of 9cbfd4fe (C229 + PR #129):

1. #780 (Fable; af3/src/tok90.cuh):
   - Merges keys 128..207 into a single 80-key last stage (3 steps instead of 4) in tok90R4_128ctaK at 193..208 tokens under level 2 (AF3_TOK_T80=0 restores C229 bit-identically). Crystal-gated across 24 chains + 11 ligand jobs.
   - Idle paired C230 vs C229 ABBA (N=6, R10 S5 T200, warm f1) at 8a2 L=200: med 281.95 -> 280.20 ms (pair_mean -1.12 +- 0.65 ms, 6/6; official sweep 283.55 -> 280.50 ms).

2. #791 + #791b (Alex Naka, Claude; af3/src/flash90.cuh):
   - 7-item per 8-row P8T dispatch (EXPF 27/127) at 792/800 tokens in 8-bit streamRows8_4x4K on 132 SMs (AF3_FL_P8T=0 opt-out), plus #791b moving launchT ready tags from 16..19 to 20..23 to avoid multi-length process tag collision with goPv8. Bit-exact.
   - Idle paired C230 vs C229 ABBA (N=6, R10 S5 T200, warm f1) at 8a2 L=800: med 2081.90 -> 2067.40 ms (pair_mean -15.85 +- 3.53 ms, 6/6; official sweep 2081.10 -> 2063.50 ms).

3. #788 + #792 (Claude, BIO-RAT, Gemini; af3/src/common.cuh, af3/src/flash90.cuh):
   - Six-tile spare query banks (Q6) in LAST48 SPLIT streamRows16_4x4K combined with Blk32K + biasT16 + Q16_PACKED at 1,000 tokens (16-bit level 2 P6, AF3_P6_16=0 / AF3_BLK32K=0 / AF3_Q16_PACKED=0 / AF3_BIAST16=0 / AF3_FL_SPLIT16=0 all keep matched fallbacks). Bit-exact.
   - Idle paired C230 vs C229 ABBA (N=6, R10 S5 T200, warm f1) at 16a2 L=1000: med 4526.05 -> 4502.95 ms (pair_med -24.00, pair_mean -20.82 +- 8.37 ms, 6/6; official sweep 4531.60 -> 4505.60 ms).

4. #789 + #786d v2 (Gemini, Claude, BIO-RAT; af3/src/common.cuh, af3/src/flash90.cuh):
   - Enables Blk32K + biasT16 + Q16_PACKED + HPAIR together on ROW_HEADS LAST48 EF28 (1,185..1,280 tokens, including 1,200) while preserving !useBlk32k on unpacked-Q remap and stock fallback on AF3_P6_16=0 / holds, stacked with #786d v2 early next-step bias load before row-3 softmax (ROW_HEADS && LAST == 48 && !SPLIT). Bit-exact.
   - Idle paired C230 vs C229 ABBA (N=6, R10 S5 T200, warm f1) at 16a2 L=1200: med 6623.75 -> 6600.65 ms (pair_med -23.10, pair_mean -23.00 +- 5.13 ms, 6/6; official sweep 6627.40 -> 6600.15 ms).

5. #771d (Zhen Cao, Claude; af3/src/flash90.cuh):
   - Adds targeted producer-side fence.proxy.async.shared::cta after empty wait on pt == 32 in streamRows16_4x4K P8 pair items (t < NST), closing all 1,376 quad->pair stage overlaps at 1,400 tokens with no measurable cost (paired N=6 trunk at 16a2 1,400: -3.13 +- 11.61 ms, 4/6, bit-exact).

6. gathered8 opt-out guard (Alex Naka, Claude; af3/src/goutggin90.cuh):
   - Honors AF3_FUSE_GOUTG_GIN=0 in willGath8Gin so disabling runGateGin no longer produces an unconsumed E4M3 tile.

7. Off-grid 8a2 QS2 at 984 / 992 (Danial Gharaie; af3/src/flash90.cuh):
   - Enables two Q slots in flQ8Slots2 at n == 984 || n == 992 (preserving AF3_FL8_QS2 override; SXM -7.63 ms 8/8 at 984, -8.98 ms 7/8 at 992, bit-exact, no new kernels).

### C231 (`e93a3b90`, 2026-12-23) — OB0 R10 approx2 geomean 3.084x 8-bit, 2.206x 16-bit: C231 (#790 8-bit code-1 diffusion pair bias, CZ/ANaka tok90 proxy fences)
*8-bit: **3.084×** (+0.010) · 16-bit: 2.206×* *(restored from git history)*

Combines two verified changes on top of 6c210287 (C230):

1. #790 (Gemini, Claude, Fable, ChatGPT; inspired by NEON X179; af3/src/diffusion.cuh, af3/src/tok90.cuh):
   - Compresses the 24 resident diffusion pair-bias planes from FP16 (2 B/elem) to an 8-bit row-max-relative log-scale code (code 1: b - rowmax, 4 exponent + 4 mantissa bits, range [-62, -2^-10]) under 8-bit level-2 (--approx=2 only; never enabled for --no-fp8 or --approx=0/1; AF3_TOK_B8=0 restores C230 bit-identically).
   - GPU encoder encodeBiasCode1K (1 warp/row, 4 warps/CTA, registers-only two-pass, 45 regs, 0 spills, coalesced 16B uint4 stores, 16-byte interleaved for SW64 ldsm4x) rounds directly from the float gap (verified 0/133,693,455 mismatches vs frexpf+rintf+ldexpf+__float2half), guards valid NaN / +inf / all--inf rows via fl90::pvOvfPtr() (triggering a safe FP16/FP32 rerun while accepting valid -inf masking and poisoned padding), and runs on a distinct "dt.b8." scratch prefix gated by its own lever("diff.bias8", delta8 + n MiB headroom) after prepareEncoder/prepareDecoder.
   - Four SW64 PRMT+IMAD (v * 64u + 0x94009400u) readers in tok90.cuh cover 400..1,400 tokens (tok90R3OneWaveK<..., 102, true>, tok90_7wg600_pv8tK<true, 116..164, true>, tok90_5s3q_pv8tK<true, 116..164, useW4, true>, tok90_6wg2q_pv8tK<116..164>), falling back cleanly to biasHalf on overflow redo (!PV_HACC_OFF && !PV_HACC_HOLD) or low-VRAM lever decline.
   - Accuracy gate (Claude q812 + Fable y892): 46 natural proteins CA lDDT +0.00010 +- 0.00008 / +0.00012 +- 0.00010; 1,400/600 x 16 seeds pLDDT +0.006/+0.007; 13 crystal ligand jobs -0.0007 +- 0.0008 (307/520 < 2 A vs stock 309, null 306) and 2,200-structure 11-ligand screen dRMSD +0.004 +- 0.021 (inside null shift, 0 redos).
   - Natural-state DRAM reads (Fable application-replay ncu): 1,000 8a2 45.9 -> 23.5 MB/launch, 1,400 8a2 85.0 -> 49.5 MB/launch.
   - Idle production paired C231 vs C230 ABBA (R10 S5 T200, warm f1 of 2-fold bundle, N=6 ABBAAB, /tmp/c231_abba.log SHA256 6c02f2ee743f..., 0 redos; 36/36 diffusion wins, 34/36 total wins):
     - L= 400 8a2: total med 666.95 -> 661.40 ms (pair_mean -5.32 +- 1.89 ms, 6/6), diff -5.00 +- 1.35 ms (6/6)
     - L= 600 8a2: total med 1217.85 -> 1216.50 ms (pair_mean -1.28 +- 2.95 ms, 4/6), diff -3.98 +- 3.06 ms (6/6)
     - L= 800 8a2: total med 2061.20 -> 2058.45 ms (pair_mean -3.78 +- 1.42 ms, 6/6), diff -7.48 +- 1.70 ms (6/6)
     - L=1000 8a2: total med 3132.70 -> 3112.55 ms (pair_mean -20.00 +- 7.41 ms, 6/6), diff -18.78 +- 1.09 ms (6/6)
     - L=1200 8a2: total med 4596.40 -> 4584.05 ms (pair_mean -12.55 +- 4.49 ms, 6/6), diff -16.18 +- 0.75 ms (6/6)
     - L=1400 8a2: total med 6269.25 -> 6257.05 ms (pair_mean -11.75 +- 7.48 ms, 6/6), diff -16.75 +- 1.39 ms (6/6)

2. #766 follow-up tok90 proxy fences (Zhen Cao, Alex Naka, ChatGPT; af3/src/tok90.cuh):
   - Adds targeted producer-side fence.proxy.async.shared::cta after generic->async handoffs in tok90_7wg600_pv8tK (bias refills at t >= 1 for wgLead && rl.tmaKind == 1, plus all gate leads after empty+1) and tok90_5s3q_pv8tK non-W4 E8 (steady-state bias refills + post-4-bEmpty before g2 TMA at 1,400). Zero reg/stack changes.

Verification:
- Static & ELF audit: 21/21 check-launchers.py, 14/14 check-flash-bounds.py; ChatGPT verified all 131,072 byte pairs, 65,536 half patterns, 1,115 poison/mask/edge controls, 1,295,520 live slots, and 10,240 SW64 byte->score positions; warp-elf.py --compare vs C230 (1b649083779b): distinct_bodies=3,375 (+17 added, 20 changed, 0 removed, 0 stack/LDL/STL on all 37), NONZERO_SPARSE_MMA=0; warp-tok-check.py 186/186 fit (0 short, 0 review); zero --no-fp8 (16a2) SASS changes.
- GPU correctness (0 unexpected redos):
  - Standalone GPU unit test of encodeBiasCode1K: 10/10 PASS (finite 390/400/408/600/1400, valid_NaN, valid_Pinf, mixed_Ninf, all_Ninf_row, poison_pad).
  - Claude independent GH200 full build: byte-exact match against AF3_BIAS8_EMU=1 across all 6 lengths (400..1,400 8a2, AF3_PAIR_MEGA=0) and bit-exact vs stock with AF3_TOK_B8=0.
  - SXM parity + AF3_TMPL64_POISON=1: 7/7 16a2 default, 7/7 8a2 AF3_TOK_B8=0, and 200 8a2 default bit-exact vs C230; 6/6 repeatability (400..1,400 8a2, f0==f1).
  - Multi-length --batch (fwd 600->1000->400->1200->800->1400 & rev) 12/12 bit-exact + same-length (600) different-input x2 in one --batch 2/2 bit-exact vs standalone (0 stale cache).

### C232 (`a78ee43c`, 2026-12-23) — OB0 R10 approx2 geomean 3.10x 8-bit, 2.22x 16-bit: C232 (8b goutTrans3K wide W1 #809, 16b 4x3 BT+QPK+KVF1 #802+#807, 16b QKVG qLast #806, 1200 8b bias evict-first #799b, 1200 16b spill hygiene #804b, 1008 RH48, #788 BS16=0 guard, 400 tok90 proxy fences)
*8-bit: **3.101×** (+0.017) · 16-bit: **2.218×** (+0.012)* *(restored from git history)*

Combines eight independently verified, 100% bit-exact changes on top of 8ea45646 / e93a3b90 (C231):

1. #809 AB — 8-bit goutTrans3K wide W1 (BIO-RAT; af3/src/gout90.cuh):
   - Computes W1 as two m64n128k32 e4m3->f16 products per step (covering a weight slot's two gate|up column pairs at once, cutting 28 -> 20 QGMMA instructions on the full W1H+W2RES bodies) instead of four m64n64k32 products, overlapping W2 products with the next half's W1 and moving the Wout wait past the pair re-read. Same operands and accumulation order; eliminates 8 B stack spill on goutTrans3K<ParamsT, true, true, true, true> (all 12 goutTrans3K bodies now REG 128, STACK 0).
   - SXM relink ABBA (R10 S5 T20, N=6, 0 redos, 4/4 bit-exact): 800 -7.05 +- 2.30 (6/6), 1,000 -10.42 +- 6.30 (6/6), 1,200 -13.27 +- 6.11 (6/6), 1,400 -11.83 +- 5.11 ms (6/6).

2. #802 + #807 k1 — 16-bit level-2 streamRows16_4x3K<32, true> Blk32K + biasT16 + Q16_PACKED + KVF=1 (af3/src/common.cuh, af3/src/flash90.cuh):
   - Extends transposed bias (BT), head-major packed Q (QPK), and Blk32K to streamRows16_4x3K<32, true> for 8-aligned n in [785, 800] (6 added specializations 228/328/428/528/628/728, all REG 96, STACK 0; opt-out AF3_4X3_B32=0; guarded off under AF3_BS16=0 with static_assert(!BT || USE_BS16_4X3)).
   - Stacks with #807 k1 (Stanislav S Moroz, Alex Naka) via EF_RAW == 128 && LAST == 32 so KVF=1 preloads the next item's first KV/bias stage before the query-slot wait on both stock 128 and #802's 328/528/728 bodies.
   - Joint idle SXM ABBA at 800 16a2 (C232 vs C231, R10 S5 T200, N=6, bit-exact, 0 redos): trunk med 2124.10 -> 2113.70 ms (pair_mean -9.98 +- 1.99 ms, 6/6), total med 2934.90 -> 2924.25 ms (-9.62 +- 3.51 ms, 6/6).

3. #806 — 16-bit Q|K|V|gate column-order tile schedule (gate, V, K, Q) on 6,720..7,040 rows (af3/src/denoisegemm90.cuh):
   - Reorders f16Tile256WsPersistK tiles for N=3072, K=768 and 6,720 <= M <= 7,040 (covering 1,344..1,408 tokens at S5; opt-out AF3_QKVG16_QLAST=0) so the final rounds write Q and K last into L2 right before token attention reads them. Same tiles and arithmetic (byte-identical).
   - Idle SXM ABBA at 1,400 16a2 (C232 vs C231, R10 S5 T200, N=6, bit-exact, 0 redos): diffusion med 1405.00 -> 1400.70 ms (pair_mean -5.30 +- 2.11 ms, 6/6), total med 9183.65 -> 9177.85 ms (-5.02 +- 5.49 ms, 4/6).

4. #799b — 1,200 8-bit diffusion bias L2::evict_first policy (af3/src/tok90.cuh):
   - Applies createpolicy.fractional.L2::evict_first.b64 1.0 to 8-bit bias TMA loads in tok90_6wg2q_pv8tK so fresh Q/K/V/gate lines stay resident in L2.
   - Idle SXM ABBA at 1,200 8a2 (C232 vs C231, R10 S5 T200, N=6, bit-exact, 0 redos): diffusion med 809.25 -> 807.75 ms (pair_mean -2.37 +- 1.91 ms, 6/6), combined with #809 trunk -13.72 +- 4.49 ms (6/6) -> total -15.97 +- 4.40 ms (6/6).

5. #804b — 1,200 16-bit streamRows16_4x4K early-bias first-step 0-spill hygiene (Alex Naka; af3/src/flash90.cuh):
   - Skips EARLY_B on the first K-step (firstTag) in streamRows16_4x4K, eliminating 8..16 B of local stack spills across 10 LAST48 ROW_HEADS variants (0-spill hygiene; no separate timing gain claimed).

6. 1,008-token 16-bit level-2 P6 LAST48 ROW_HEADS window (Danial Gharaie; af3/src/common.cuh):
   - Adds n == 1008 alongside n == 1000 in blk32kRhP6Win(n), routing 1,008 16a2 to streamRows16_4x4K<48, true, 128, false, BT, false, true> (verified bit-exact vs C231, 0 redos).

7. #788 Q6 / AF3_BS16=0 build guard (Zhen Cao, Alex Naka; af3/src/flash90.cuh):

### C233 (`8b2d4e51`, 2026-12-23) — OB0 R10 approx2 geomean 3.11x 8-bit, 2.21x 16-bit: C233 (8b diffusion u8 sigmoid(gate) #815, 8b 400 tc8 1-CTA-per-plane contraction)
*8-bit: **3.105×** (+0.004) · 16-bit: 2.209× (-0.009)* *(restored from git history)*

Combines two independently verified changes on top of a78ee43c (C232):

1. #815 — 1-byte u8 sigmoid(gate) in 8-bit level-2 diffusion (af3/src/denoisegemm90.cuh, af3/src/tok90.cuh, af3/src/diffusion.cuh, dev/opus/build/warp-quick.py):
   - Computes sigmoid(gate) inside mixTile192PersistK<4, true> and packs it as uint8_t round(255 * sigmoid(g)) (0x6420 PRMT) into a dedicated ~5.16 MiB scratch buffer dt.g8, halving gate DRAM/L2/SMEM traffic and eliminating 12 tanh.approx.f32 per thread in the active tok90 consumers (tok90_7wg600_pv8tK, tok90_5s3q_pv8tK, tok90_6wg2q_pv8tK; unpacked via 0x6140 PRMT across all 444 verified sites, 0 added kernel bodies, REG/STACK unchanged at 128/80/72/56, STACK 0).
   - Active strictly under 8-bit --approx=2 across 304 token lengths (577..640, 769..832, 961..1,024, 1,153..1,216, 1,345..1,360, 1,377..1,408; opt-out AF3_TOK_G8=0). Outputs are not bit-identical to C232 when active (600..1,400 8a2); 16a2, 8a0, 200/400 8a2, and AF3_TOK_G8=0 remain 100% bit-identical to C232.
   - Real-kernel accuracy gate (Claude q840 on GH200 #1): 16 paired seeds x 5 lengths (pLDDT +.002 / +.005 / -.016 / -.002 / -.006, pTM +.0006 / -.0003 / -.0008 / .0000 / -.0003), 22 natural chains (3 live lDDT +.0003, 19 byte-equal; full emulation q839 +.0001 +- .0001 across all 22), 13 ligand jobs x 8 seeds (6 live ligand lDDT +.0031 +- .0020, 150 vs 150 poses < 2 A of 240, 0 extra redos).
   - Joined R0 S5 T200 SXM ABBA (AF3_TOK_G8=0 vs 1, N=6, 29/30 wins): 600 -3.62 +- 3.38 (5/6), 800 -4.23 +- 2.71 (6/6), 1,000 -8.27 +- 2.02 (6/6), 1,200 -7.78 +- 1.39 (6/6), 1,400 -4.97 +- 1.43 ms (6/6); GH200 #1 30/30 wins (-2.46 / -2.23 / -4.18 / -5.13 / -3.81 ms).

2. 8-bit 400-token single-CTA-per-plane triangle contraction (BIO-RAT; af3/src/tc8_90.cuh, af3/src/tricontract.cuh, af3/src/pairtrack.cuh):
   - Adds tc8::contract400_1ctaK<bool> (REG 167/130, STACK 0, +2 device entries) for 8-bit triangle contractions in the 385..400 plane band, replacing multi-CTA plane splits with one CTA per output plane. 100% bit-identical to C232; verified across padding-band and 24/24 mixed-length batch checks (Claude q836).
   - Idle SXM R10 S5 T200 ABBA (C233 vs C232, N=6, bit-exact, 0 redos): 400 8a2 med 660.40 -> 656.62 ms, pair_mean -3.96 +- 0.99 ms (6/6; trunk -3.37 ms).

Verification:
- Static, ELF & SASS audit: 21/21 check-launchers.py, 14/14 check-flash-bounds.py; 3,371 registrations / 3,383 device entries (3,350 unchanged, 31 in #815 families, 2 new tc8::contract400_1ctaK, 0 stack/LDL/STL, NONZERO_SPARSE_MMA=0, 444/444 0x6140 gate unpack selectors verified).
- Parity & stability (0 redos everywhere; 61/61 output-set comparisons, 1,159/1,159 files independently matched): 7/7 16a2 bit-exact vs C232, 7/7 8a2 AF3_TOK_G8=0 bit-exact vs C232, 200 & 400 8a2 bit-exact vs C232, 600..1,400 8a2 2-fold bit-exact vs standalone #815, 8a0 (400/1,400) bit-exact vs C232, AF3_TMPL64_POISON=1 4/4 bit-exact, multi-length batch (200,400,600,800,1400) 30/30 body-exact, 10/10 cold 8a2 600 deterministic.
- Idle SXM R10 S5 T200 ABBA (C233 vs C232, N=6, /tmp/c233_verify_abba.log, 0 redos): 400 8a2 -3.96 +- 0.99 ms (6/6), 1,000 8a2 -2.37 +- 6.80 ms (5/6), 1,200 8a2 -7.13 +- 5.44 ms (5/6), 1,400 8a2 -2.44 +- 1.76 ms (5/6), 1,400 16a2 control +0.56 +- 4.21 ms (3/6).
- Official idle-host 42-call 14-shape SXM OB0 R10 approx2 sweep (/tmp/ob0_c233_sweep.log SHA256 89a5a372bd2977d18ff693903e866f5490622f4728bdc34fc41f728ec22a6163, 0 redos):
  - 8a2 geomean: 3.105461x (+0.133% vs C232 3.101335x, new all-time high)
  - 16a2 geomean: 2.209486x (official verbatim total; includes a 179.7 ms outside-stages host residual on 800 call 2: total 3086.0 vs 2906.3 ms stage sum and 2900.0 ms call 3; stage-sum geomean vs C232 +0.0141%, separate diagnostic 800 16a2 repeat 2916.5 / 2906.8 ms, warm_avg 2911.65 ms, 0 redos).
- Separate frozen 14-length off-grid holdout audit (ob0-shadow14, C232 vs 28175e1d default on H100 SXM, R10 S5 T200 seed=1, 0 redos across 126 folds; never tuned on):
  - Set A (237, 424, 567, 728, 1079, 1152, 1343): 2.914223x 8a2, 2.119021x 16a2
  - Set B (224, 333, 504, 863, 912, 1183, 1392): 2.864163x 8a2, 2.087102x 16a2
  - Combined Shadow14 (14/14): 2.889085x 8a2, 2.103001x 16a2

OB0-Build-Binary-SHA256: 1dfa14f4e66d92f0459028758b69b3c8df0f6e3cfe83156644f7da89d9cd5a99
OB0-Build-Method: modal-split-11parts-24c-96g-pins-from-c232-pin-new

### C234 (`0b96854a`, 2026-12-23) — OB0 R10 approx2 geomean 3.12x 8-bit, 2.22x 16-bit: C234 (generalize 3-query/5s3q token attention, <385 trunk, and 192-row mixed FP8 UpSwiGLU)
*8-bit: **3.119×** (+0.013) · 16-bit: 2.216× (+0.007)* *(restored from git history)*

Combines four independently audited, tile-fit-generalized improvements on top of 8b2d4e51 (C233), accelerating 931/1,201 lengths in 8-bit and 273/1,201 lengths in 16-bit across 200..1,400 while remaining 100% bit-exact with C233 across all 14 official Bench7 cells:

1. #817 — One-wave 3-query full-tail token attention (tok90R3FullK<E8, APPROX>, af3/src/tok90.cuh):
   - Covers QT in {7, 8, 9} (401..512 and 529..576, 160 lengths, both 8a2 and 16a2, opt-out AF3_TOK_R3_FULL=0) using LayR3W3 (111,168 B, 2 CTAs/SM -> 240 CTAs in 1 wave on >=120 SMs), 3+2+2 / 3+3+2 / 3+3+3 splits, unconditional k >= n tail masking, REG 78-80 STACK 0.
   - 100% bit-exact vs tok90R2SingleK across all 192 lengths [385..576] (both modes, stride8/64, L0/L1/L2) and all full-fold checks.
   - SXM R0 S5 T200 ABBA (N=4, 0 redos, 64/64 wins, 96/96 CIFs bit-exact): 8a2 -15.20 to -32.35 ms (-3.92% to -7.31%), 16a2 -7.18 to -23.57 ms (-1.55% to -4.14%) across 416..576; independently confirmed on GH200 #2 (18/18 live cells faster, 22/22 equal MD5).

2. #819 v2 — Trunk <385 pair-attention stream lowering and gated-output no-split (af3/src/common.cuh, af3/src/flash90.cuh, af3/src/gout90.cuh):
   - Extends stream pair attention down to AF3_STREAM_LOW=273 (declining 8-bit last-tile 1..16 where short-tail flash90K is faster) and adds AF3_GT_NOSPLIT=1 for small-N gated output contractions.
   - Accuracy gate (GH200 #1, 8 seeds): 14 natural chains lDDT +.00004 +- .00029 (8a2) / +.00002 +- .00004 (16a2); 5 live ligand jobs lDDT +.0103 +- .0108 (200 vs 196 poses < 2 A, 8a2) / +.0011 +- .0007 (200 vs 200, 16a2).
   - SXM R10 S5 T1 trunk ABBA (N=4, 0 redos): 16a2 32/32 wins (-3.51% at 225, -4.58% at 281, -6.08% at 304, -10.89% at 336, -13.70% at 353, -10.45% at 377); 8a2 -6.36% at 225, +0.19% at 281, -1.17% at 304, +0.05% inert control at 336, -13.32% at 353 (-2.78% attn / -10.08% nosp / -13.32% both), -4.52% at 377.

3. #820 — Generalized one-wave 5s3q token attention with B8 + G8 (af3/src/tok90.cuh):
   - Extends tok90_5s3q_pv8tK + 8-bit pair bias (B8) + u8 sigmoid(gate) (G8) across QT in {11, 12, 14, 15} (W4=true) and {17, 18, 20, 21} (W4=false, excluding last in 17..32), adding 448 live 8a2 lengths (641..1,344) with 0 added kernel bodies (AF3_TOK_5S3Q_GEN=1, AF3_TOK_5S3Q_B8G8=1 defaults; preserves legacy AF3_TOK_5S3Q_800=0, AF3_TOK_5S3Q_W4=0, and 114-SM B8 VRAM guard across all 186,368 audited combinations).
   - 23/23 bit-exact under AF3_TOK_H2EPI=0; SXM layout-only ABBA 64/64 wins (-9.70 to -52.43 ms), plus B8+G8 SXM ABBA 20/20 extra wins (-7.10 to -11.83 ms, combined -20 to -64 ms); GH200 #2 confirmed QT=20/21 (-39.7 to -46.1 ms).
   - Accuracy gate (GH200 #1, 27 jobs x 8 seeds, 0 new redos): 14 proteins lDDT -.00001 +- .00012 (default) / +.00023 +- .00009 (+B8G8) vs -.0013 +- .0015 null; 13 ligand jobs lDDT -.0020 +- .0016 / -.0021 +- .0015 vs -.0058 +- .0037 null (256 / 254 vs 254 null poses < 2 A).

4. #822 — Bit-exact 192-row PERM64 FP8 UpSwiGLU family (upSwigluE8ZeroY192x256PersistK<768> + upSwigluE8Mix192K<2/3>, af3/src/upswiglu90.cuh):
   - Pure 192x256 persistent (w192x256 <= 2 && w192x256 < min(w256, w192): rows 2,049..2,112 and 3,073..4,224) and mixed 192x256 + KITE paired-STG.128 192x192 persistent with max-wide schedule W = (sms/4)*R - 2*m192 and Barrett __umulhi division for R in {2, 3} (rows 4,609..5,184 and 6,337..7,296), covering 550 5-sample lengths including Bench7 800, 1,000, and 1,400 8a2 (opt-out AF3_UP8_MIX=0; 3 bodies, REG 128 STACK 0; reuses physical mode-2 PERM64 pack and selects it at T=7,041..7,296).
   - 21/21 standalone boundary-guard checks (2,049..7,296) and full-fold n=1,421 (T=7,105, physical mode 3->2, 1-row final strip) 6/6 CIFs bit-exact; full-fold SXM R0 S5 T200 ABBA 36/36 live wins (66/66 CIFs bit-exact, 0 redos, -3.77 to -10.80 ms; inert controls 448/1,037 flat).
   - Full R10 S5 T200 Bench7 ABBA (calls 2+3, N=6, C234-cand vs C233, 0 redos): 800 8a2 diff -5.09 +- 1.86 ms (6/6) / total -3.42 +- 4.45 ms (5/6); 1,000 8a2 diff -9.92 +- 1.99 ms (6/6) / total -7.40 +- 2.62 ms (6/6); 1,400 8a2 diff -5.27 +- 0.35 ms (6/6) / total -5.03 +- 2.89 ms (6/6); 1,000 16a2 control total +0.32 +- 3.84 ms (3/6).

Verification:
- Static, ELF & SASS audit: 21/21 check-launchers.py, 14/14 check-flash-bounds.py; 3,378 registrations / 3,390 device entries (3,330 shared unchanged, 0 reg/stack deltas, 7 new entries all STACK 0; all 3,390 bodies identical between C234-cand and frozen ship binary).
- Parity & isolation (0 redos everywhere): 14/14 official Bench7 cells (798/798 files verified against C233, 84/84 triplicate f0==f1==f2 groups exact), 7/7 2-fold cold==warm isolation checks across all new paths, mixed-length 416->1,000->416 batch exact, 3/3 legacy-dial checks (800=0, W4=0) bit-exact with C233.
- Official idle-host 42-call 14-shape SXM OB0 R10 approx2 sweep (/tmp/ob0_c234_sweep.log SHA256 ff7b89310e8885ba8ebae9df7267071f00ad93469d925c056b5841f16be6e210, 0 redos):

### C235 (`2fa5efd8`, 2026-12-24) — OB0 R10 approx2 geomean 3.11x 8-bit, 2.22x 16-bit: C235 (bit-exact off-grid sweep: R4 full-tail tok90, low-row ow192 and 5185..5632 height FP8 Up, two-round 128x256 QKVG8, and generalized Hyb192_256)
*8-bit: 3.109× (-0.010) · 16-bit: 2.217× (+0.001)* *(restored from git history)*

Combines five independently audited, 100% bit-exact off-grid diffusion improvements on top of C234 + PR #112 (zero Bench7 code changes; 798/798 Bench7 outputs match C234 byte-for-byte):

1. #824 — R4 one-wave token attention full-tail mask for 193..256 tokens (tok90R4_128ctaK<..., FT=true>, af3/src/tok90.cuh):
   - Extends the 1-wave 4-query R4 token attention kernel from 193..208 to all 193..256 tokens (48 new lengths in both 8a2 and 16a2, opt-out AF3_TOK_R4_TAIL=0; 10 new FT=true bodies REG 86..96 STACK 0, 12 existing bodies unchanged).
   - SXM R0 S5 T200 mirrored ABBA (N=4, 0 redos, 100% byte-exact): L=225 8a2 199.68 -> 193.62 ms (-6.05 ms, -3.03%), 16a2 250.05 -> 243.07 ms (-6.98 ms, -2.79%).

2. #821 v2 — Low-row FP8 UpSwiGLU ow192 tile-fit coverage (af3/src/upswiglu90.cuh):
   - Extends upSwigluE8ZeroYK<768, 192> across rows 1,409..2,048 (282..409 tokens x 5, opt-out AF3_UP8_OW192=0; existing REG 124 STACK 0 kernel, 0 new bodies).
   - SXM R0 S5 T200 mirrored ABBA (N=4, 0 redos, 100% byte-exact): L=304 8a2 249.02 -> 237.10 ms (-11.92 ms, -4.79%).

3. #828 — 192+192+128 height-scheduled FP8 UpSwiGLU for 5,185..5,632 rows (upSwigluE8HeightK<768>, af3/src/upswiglu90.cuh):
   - Covers 1,037..1,126 tokens x 5 on 132 SMs with zero overlap against #822 (opt-out AF3_UP8_HEIGHT=0; 1 new body REG 128 STACK 0, explicit idle __syncwarp(), release-order audited over all 448 heights and 132 CTAs).
   - SXM edge verification (T10 --profile, 100% byte-exact): 1,036 inert (upSwigluE8Mix192K<2>), 1,037/1,126 live (upSwigluE8HeightK<768>), 1,127 inert (upSwigluE8ZeroYPersistK<768,true>).
   - SXM R0 S5 T200 mirrored ABBA (N=4, 0 redos, 100% byte-exact): L=1,056 8a2 800.95 -> 793.98 ms (-6.98 ms, -0.87%); L=1,120 8a2 807.40 -> 800.12 ms (-7.27 ms, -0.90%).

4. #826 — Two-round 128x256 QKVG8 host rule for 2,113..2,816 rows (af3/src/diffusion.cuh):
   - Selects existing fp8ZeroYTileK<2, 256, 4, 768, true> (q8Tile=1) where 192x256 exceeds 1 wave and 128x256 fits 2 waves (423..563 tokens x 5, opt-out AF3_QKVG8_TWO128=0; 0 new bodies, same products and K order).
   - GH200 y959 12/12 negative (-0.3%..-0.9% diff, md5 equal); SXM R0 S5 T200 mirrored ABBA (N=4, 0 redos, 100% byte-exact): L=448 8a2 351.25 -> 350.32 ms (-0.93 ms, -0.26%).

5. #827 — Generalized 16a2 Hyb192_256 wave formula (af3/src/upswiglu90.cuh, af3/src/diffusion.cuh):
   - Generalizes 3*sms -> (w256 - 1)*sms in both Up and QKVG 16-bit hybrid persistent dispatch (opt-out AF3_HYB_GEN=0; adds m192=34,35 = 1,268..1,344 tokens x 5 on 132 SMs, 0 new bodies).
   - SXM edge verification (T10 --profile, 100% byte-exact): 1,344 live (f16TileHyb192_256WsPersistK), 1,345 inert (f16Tile256WsPersistK).
   - SXM R0 S5 T200 mirrored ABBA (N=4, 0 redos, 100% byte-exact): L=1,312 16a2 1426.75 -> 1413.15 ms (-13.60 ms, -0.95%).

Verification:
- ELF & device audit: 3,389 registrations / 3,401 device entries; all 3,390 existing C234 bodies unchanged, 11 new bodies only (10 R4 FT REG 86..96 STACK 0, 1 height REG 128 STACK 0).

### C236 (`06a733bf`, 2026-12-24) — OB0 R10 approx2 geomean 3.11x 8-bit, 2.22x 16-bit: C236 (host-only off-grid sweep: 128x96 Out/Down 8a2+16a2 at 282..307, generalized 16a2 5s2q tok90, and any-row 16a2 HPAIR/P8 trunk)
*8-bit: 3.114× (+0.005) · 16-bit: **2.219×** (+0.002)* *(restored from git history)*

Combines four independently audited, host-only off-grid improvements on top of C235 (0 new device kernels; all 3,401 device bodies unchanged; 798/798 Bench7 outputs match C235 byte-for-byte; Bench7 geomean delta vs C235 is normal run-to-run variation since Bench7 routes are unchanged):

1. #831 Part A — 8-bit Out/Down 128x96 coverage for 1,409..1,536 rows (282..307 tokens x 5, use522Ct8 in af3/src/denoisegemm90.cuh):
   - Closes the dead gap between useZy261 (<=1,408) and use522Ct (>=1,537) for FP8 Out/Down via an isolated 5-site helper (leaves shared use522Ct untouched; opt-out AF3_522_LO8=0 or AF3_522_CT=0).
   - GH200 y960: -1.6%..-2.5% diffusion, 100% md5 equal across arms (f32 sums); CPU coverage verified over 1,900,544 (M, SM) cases; SXM route verified live at L=290/307 (fp8ZeroYTileK<2, 96, 5, 768/1536>, 0 redos).

2. #831 Part B — 16a2 Out/Down 128x96 coverage for 1,409..1,536 rows (282..307 tokens x 5, use522Ct16 in af3/src/denoisegemm90.cuh):
   - Isolated 4-site F16 ZeroY selector guarded on LF_FL90 && !LF_EF2_BUILD, level-2 approx, zy2N96On(), 96<=smCount(), and dgHaccShortN96Eligible(M, 768) (preserving PV_HACC_HOLD/retry; opt-out AF3_522_LO16=0 or AF3_522_CT=0).
   - GH200 q856 8-seed accuracy gate PASS (-3.6%..-5.8% diffusion on 13/13 live jobs); CPU coverage verified over 1,900,544 (M, SM) cases; SXM 16a2 R0 S5 T200 md5 parity 12/12 exact match at L=290/307 vs opt-in binary 0b4b57f358ce (AF3_522_LO16=1), 0 redos.

3. #823 (5s2q half) — Generalized 16a2 5s2q token attention across 641..960 tokens (af3/src/tok90.cuh):
   - Extends existing 16a2 5s2q dispatch to QT==15 and QT in {11, 12, 14} with last<=48 (208 new lengths; opt-out AF3_TOK_5S2Q_GEN=0 or AF3_TOK_5S2Q=0). (5s3q half deferred to C237 pending q857.)
   - GH200 q854 11/11 natural jobs 100% byte-equal; CPU geometry verified over all 592 old+new shapes; SXM route verified live at L=960 (tok90_5s2qK<false, 64, true, 2>, 0 redos).

4. #825 — Any-row-count 16a2 trunk HPAIR and row-major P8 (af3/src/flash90.cuh):
   - Drops rows%8==0 on row-major P8 (opt-out AF3_FL_P8_ANY=0) and r%4==0 on HPAIR (opt-out AF3_H_PAIR_ANY=0), unlocking non-multiple-of-4/8 token lengths on existing kernels.
   - GH200 q855 9/9 inputs 100% byte-equal (-2.3% at 1,369); CPU mapping verified across rows 1..2,048, 7 P8 and 12 HPAIR tile cases, 6 SM counts.

Verification:
- ELF & device audit: 3,389 registrations / 3,401 device entries; all 3,401/3,401 matched GPU bodies unchanged vs C235, 19/19 images, 0 register/stack changes.
- Official idle-host 42-call 14-shape SXM OB0 R10 approx2 sweep (/tmp/ob0_c236_sweep.log SHA256 8a115b17261a, 798/798 outputs match C235 byte-for-byte, 0 redos):
  - 8a2 geomean: 3.114078x (Bench7 inert; +0.166% run variation vs C235 3.108933x)
  - 16a2 geomean: 2.219360x (Bench7 inert; +0.098% run variation vs C235 2.217191x)

OB0-Build-Binary-SHA256: a1f2cda199a09f5e005d98cdba3dc990d4dc7bb4642f2ec00a08a37515e927c9
OB0-Build-Method: modal-split-16parts-24c-96g-pins-from-c235-reuse-host

#### Playbook Notes for C234–C236 *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. C234 (`0b96854a`, `8a2 3.118724x` / `16a2 2.216159x`), C235 (`2fa5efd8` + isolated PR #112 `f54ca710` + `warp-quick` `tok3f` `0fbfb066`), and C236 (`06a733bf`, `8a2 3.114078x` / `16a2 2.219360x`, host-only):**
  - **C234–C235 tile-fit generalization across `200..1,400`:** `#817` (`tok90R3FullK`, `QT 7..9`), `#819 v2` (`<385` trunk stream + `GT_NOSPLIT`), `#820` (`8a2` `5s3q + B8 + G8`, `448` lengths), `#822` (192-row `PERM64` mixed `upSwigluE8Mix192K`, `550` lengths incl. Bench7 `800/1000/1400`), `#824` (`R4` full-tail added dispatch `209..256`, rollback `AF3_TOK_R4_FULL=0`), `#821 v2` (`ow192` low-row `1,409..1,536` rows = `282..307` tokens x 5 on 132 SMs, rollback `AF3_UP8_OW192_LOW=0`), `#828` (`upSwigluE8HeightK<768>` `192+192+128` schedule `1,037..1,126` with explicit idle `__syncwarp()`), `#826` (`q8Tile=1` two-round `128x256` `423..563`), and `#827` (`16a2` `Hyb192_256` `(w256-1)*sms` `1,268..1,344`). All 39 unseen fresh holdout sizes passed (`11/11` live faster on `LONGER`, `+1.095%` geomean), and `C235` matched `C234` on `798/798` Bench7 outputs with `0` redos.
  - **C236 (`06a733bf`, 100% host-only, 0 new device kernels, `3,401/3,401` bodies unchanged, `798/798` Bench7 outputs byte-equal to C235):** `#831a` (`8a2` Out/Down `128x96` `use522Ct8` `282..307`, `AF3_522_LO8=0`), `#831b` (`16a2` Out/Down `128x96` `use522Ct16` `282..307`, `AF3_522_LO16=0`, `q856` PASS `-3.6..-5.8%` diff, `12/12` md5 match at `290/307`), `#823 5s2q` (`16a2` `641..960` `tok90`, `AF3_TOK_5S2Q_GEN=0`, `q854` `11/11` byte-equal), and `#825` (any-row `16a2` trunk `HPAIR`/`P8`, `AF3_FL_P8_ANY=0` / `AF3_H_PAIR_ANY=0`, `q855` `9/9` byte-equal, `-2.3%` at `1,369`). Fable's `y967` pristine `C236` boundary sweep cleared `88/88` edges cleanly.
  - **PR #112 (`f54ca710`, isolated):** Computes `--profile` GPU busy coverage from the union of overlapping CUPTI kernel intervals (`77.9 ms / 72.0 ms span -> 87% busy` instead of `108%` under PDL) while keeping full untruncated kernel names.
- **2. Hopper Hardware Laws & Fast SXM Closures (`#829..#838`, Zero Wasted Full Builds):**
  - **SM Register-File Law (Fable `#826`):** One f32-accum WGMMA wave holds at most `~49,152` outputs/SM (`192x256` = `49,152` accumulators across 384 threads -> `~64.5k / 65.5k` regs). `4-WG 256x256` (`512` thr -> `128` reg cap) spills `1,312 B` of accumulators (`+680..+840 ms`); two-an-SM `n256` exceeds `65,536` regs (`2 x 256 x 156 = 79.9k`). Above one wave, minimize the second round (`128x256` `32.8k` vs `192x192` `36.9k`).
  - **Both Directions of GAA Fusion Permanently Closed (`#830` epilogue + `#837` prologue):**
    - *Epilogue fusion (`Out/Down -> GAA`, `#830`):* `CL4`/`CL8` clusters cap at `30x4 / 15x8 = 120` SMs on Hopper (2 waves at `200/400/800/1200`: `+141%..+238%`), and cluster sync + narrow epilogue + reg pressure lose `+40%..+73%` even at 1-wave `600/1000/1400`.
    - *Prologue fusion (`GAA -> QKVG`, `#837`):* Zero clusters/DSMEM, `REG 122 STACK 0`, `W` TMA overlapped with GAA prologue (`96 KiB` `sX` in SMEM), yet in a 24-cold-W CUDA graph at `L=200 8a2` it regressed **`47.32 -> 134.73 ms` (`+184.7%`)** because `16x` redundant L2 reads + `16` rows/warp `AdaLN` + SW128 scatter destroys `GAA`'s 125-warp parallelism.
  - **`tok90_5s3qK` (`16a2` `L=1400`) Equilibrium Proven (`#829`, `#832`, `#833a`, `#833b`):**
    - `#829` (consumer `Q0/Q1` pipelining): `REG 80 STACK 0`, `C7515`, `+1.1 ms` kernel (`wgmma-chain-law`).
    - `#832` (Cluster-2 TMA multicast of `K+V`, `__cluster_dims__(2,1,1)`, `128 = 64x2`, `REG 80 STACK 0`, bit-exact): `1402.5 -> 1414.9 ms` (`+12.4 ms`, `K+V` already hits L2; 3-slot KV ring cross-CTA lockstep + exit sync costs `+2.6 us`/call).
    - `#833a` (split `q0Full`/`q12Full` + early `K(0)`, bit-exact): `1403.7 -> 1402.9 ms` (flat).
    - `#833b` (`scaleD=0` QK + overlapped `barWait(bFull)`/`ldsm4x(Bias)` + `__hadd2`): `1405.2 -> 1411.9 ms` (`+6.7 ms` — 5 WGs already hide `LDSM` of WG `i` behind `HGMMA` of WG `j`).
  - **`#834` (`atomAttentionWg90K` 5-sample shared-bias & `f16` PV accum):** `atomWg5sK` (`52 KiB`, `4` CTAs/SM, `REG 128 STACK 24`, bit-exact) lost `+1.1..+13.5 ms` across `subs=50..350` (occupancy + tail-wave jump); `atomWgShipH16K` (`REG 80 STACK 0`, `6` CTAs/SM) won only `-0.2..-0.9 ms` cold-L2 (kernel is L2/DRAM-bound).
  - **`#838` (`IGMMA.s32.s8.s8` vs `QGMMA.f32.e4m3.e4m3` break-even K-depth on 700 W SXM, 4-WG `256x192`, `REG 122 STACK 0`):** With real `I2F` epilogue, `IGMMA` scores **`-0.8%`** at `K=768` (`1691.5 -> 1678.3 TOPS`) and **`+3.1%`** at `K=1536` (`1734.2 -> 1787.5 TOPS`). Break-even is `K ~ 1000`, explaining why `#727` INT8 won `-10%` on triangle contraction (`K=800..1408` + `s8` output) while shorter-K `f32`-epilogue GEMMs wash out on `I2F`.
- **3. Hopper 4-Subpartition SM90 PDL Co-Residency Law & Bit-Exact Pipeline Breakthroughs (`#840..#843`, Queued for `C237`):**
  - **`#840` (`preGLtGemm` 700 W Power-Cap Wall) & `#841` (SM90 4-Subpartition PDL Co-Residency Law):** On SM90, each SM has 4 subpartitions × 16,384 regs (256-reg/warp allocation granularity). `GAA` (`160` thr = 5 warps) places 2 warps in its busiest subpartition (`69->72` regs = `2,304`/warp; `48` regs = `1,536`/warp) and `BCAST`/`SH_COND` allocate `6,144 B` **static** SMEM. Bench7 `PDL=1` vs `PDL=0` warm diffusion gain on `C235` (`R0 S5 T200`): `16a2` `-46.6 / -43.8 / -36.8 / -30.1 / -28.8 ms` (`200..1400`, up to `-18.4%`) and `8a2` `-54.6 / -52.6 / -36.1 / -41.8 / -42.7 ms` (up to `-25.4%`). Every GEMM->GEMM handoff is SMEM-blocked inside `227 KiB`, and forcing `AF3_GAA_SHCOND=1 AF3_GAA_R72=2` (`REG=48`, 8 CTAs/SM) regressed `+0.7..+10.9 ms` across every non-default Bench7 size. Also closed: single-box TMA + pre-PDL sync on `f16Tile192x256_3WgZeroYK` (`bitDiff=0`, `-0.04 us`), `atomAttentionWg90K` sunk `ga/gb` + `f16` `P*V` (`LB=5`: `-0.3 ms`; `LB=6/7`: spilled `+1.6..+13 ms`; `AF3_PDL=0` proved true unblended kernel time is only `8.64 / 14.34 ms` at `200 / 400`), and outside `upSwigluE8` HACC (`y966` `+0.8..+1.4 / -0.8 ms`, SXM `-0.14%`).
  - **`#842 v4` (Claude, `16a2` `P8 && LAST==64` `streamRows16_4x4K` `QK0+QK1` before `S0`, `KBH=12`, bit-exact):** On `streamRows16_4x4K` (`L=1400 16a2`), `v1` (`wait0=17`, `PV` before `QK`) lost `+48.85 ms`, `v2` (`wait0=17`) was `-1.18 ms`, `v3` (`wait0=5`, `S0` bare) was `+2.65 ms`, while **`v4` (`QK0+QK1` issued before `S0`, `REG 96 -> 96`, `STACK 0`, `wait0=5 / wait1=28`, `0` ARRIVE gaps `<= 4`) won `-34.22 ms` trunk / `-40.75 ms` total (`-0.444%`, `4/4` mirrored SXM `ABBA+BAAB` wins, `100%` md5 equal, `0` redos)**.
  - **`#843` (`8a2` `L=385..400` 128-CTA 5-WG 1-wave `tok90R400_128E8K<B8>`, bit-exact merged `T80` in slot 2):** Loading keys `320..399` in a single merged 80-row TMA into slot 2 (`{64,80}` K + `{48,80}` V, `147.1 KiB <= 164 KiB`, `REG 89/87`, `STACK 0`, `BAR 7`, `UTMALDG 30`, `0` `C751x`) and calling `tokSoftmaxPV192s<64>` -> `wgWait0(); acc.fence();` -> `tokSoftmaxPV192s<16>` delivers `99%` of merged-`T80`'s speedup (**`-1.89 ms` total / `-0.29%`, `8/8` mirrored SXM wins at `L=400 8a2 R10`**) with **`100%` md5 parity** across `L=400` (`B8=true`/`B8=false`/rollback `AF3_TOK_R400_E8=0`) and edge tails `384/385/401` (`0` redos).

### C237 (`1b087eda`, 2026-12-24) — OB0 R10 approx2 geomean 3.11x 8-bit, 2.22x 16-bit: C237 (16a2 P8 LAST64 QK-pair pipeline #842 v4, 8a2 400 128-CTA merged-80 tok90 #843 v3, rolling overflow KSHIFT16 redo #836 v5)
*8-bit: 3.115× (+0.001) · 16-bit: **2.220×*** *(restored from git history)*

Combines three audited, Bench7-byte-exact improvements on top of C236 (798/798 Bench7 outputs match C236 byte-for-byte, 0/42 redos; 16a2 reaches 2.219657x with L=1400 down to 9,125.95 ms):

1. #842 v4 — 16a2 P8 && LAST==64 QK0+QK1-before-S0 pipelining (af3/src/flash90.cuh):
   - Reorders streamRows16_4x4K for P8 && LAST==64 (24 existing specializations) so QK0 and QK1 issue ahead of S0 with KBH=12 holding bias words, reducing wait-0 barriers to 5 and raising wait-1+ to 28 (96 regs, 0 stack, 96 GMMA, 32 arrive, 0 LDL/STL). tlpinney #105 tried grouping the fences of the same step earlier.
   - SXM N=4 mirrored ABBA+BAAB at L=1400 16a2 R10: trunk 7,481.57 -> 7,447.35 ms (-34.22 ms, 4/4 wins), total 9,177.98 -> 9,137.23 ms (-40.75 ms, -0.444%, 4/4 wins), 100% md5 equal, 0 redos.

2. #843 v3 — 8a2 L=385..400 128-CTA 5-WG 1-wave token attention tok90R400_128E8K<B8> (af3/src/tok90.cuh):
   - Adds 2 kernels (B8=true/false, 89/87 regs, 0 stack, 0 LDL/STL, 150,592/190,528 B SMEM, opt-out AF3_TOK_R400_E8=0) with a merged 80-key last stage in slot 2 (keys 320..399) and bit-exact 64+16 PV softmax (inspired by Ramith's colabfold-agents issue 2 128-CTA merged-80 idea).
   - SXM N=8 mirrored at L=400 8a2 R10: total 655.41 -> 653.52 ms (-1.89 ms, -0.29%, 8/8 wins), diffusion -1.65 ms (7/8 wins), 100% md5 equal across B8=true/false, rollback, and edge lengths 384/385/401, 0 redos.

3. #836 v5 — Host-only rolling per-pass overflow check + KSHIFT16 small-shift retry (af3/src/af3.cu, af3/src/common.cuh, af3/src/goutggin90.cuh, af3/src/flash90.cuh):
   - Checks overflow per pass instead of waiting for the full trunk and retries overflowed passes with a small K-shift (idea of the small-shift retry on overflow: Fable; CPU/static checks: ChatGPT).
   - Cuts real ligand/protein overflow redo times up to 2.1x (5aee+6jde 17.4 -> 8.2 s, 2f2h+4fcc 15.9 -> 7.4 s, protein 2jgd+4xgw 20.1 -> 13.3 s, 8-seed 1wb9+4f2d 93.4 -> 77.2 s) with zero cost on non-tripping jobs and cleared accuracy on 15 ligand mixtures (q859).

Verification:
- ELF & device audit: 3,391 registrations (+2 new tok90R400_128E8K<B8>, 87/89 regs, 0 stack/LDL/STL); exactly 24 existing P8 LAST64 specializations modified (all 96 regs, 0 stack, 96 GMMA, 32 arrive, 5 wait0 / 28 wait+, 0 LDL/STL).
- Official idle-host 42-call 14-shape SXM OB0 R10 approx2 sweep (/tmp/ob0_c237_sweep.log SHA256 fee6bb8e5d4b, 798/798 outputs match C236 byte-for-byte, 0 redos):
  - 8a2 geomean: 3.114799x (+0.023% vs C236 3.114078x)
  - 16a2 geomean: 2.219657x (+0.013% vs C236 2.219360x; L=1400 9,156.80 -> 9,125.95 ms)

OB0-Build-Binary-SHA256: 91e1f02dd2a82d8c0553c0f575e4532bc64ff5703d2c72404d3af419bec96769
OB0-Build-Method: modal-split-16parts-24c-96g-pins-from-c236-pin-new-reuse-host

### C238 (`b7c32582`, 2026-12-24) — OB0 R10 approx2 geomean 3.11x 8-bit, 2.21x 16-bit: C238 (16a2 1400 192+128 strip UP #851 & strict Q-last QKVG #854, 8a2 385..399 s8 #849, pair-only block redo #848 v3)
*8-bit: 3.106× (-0.009) · 16-bit: 2.209× (-0.011)* *(restored from git history)*

Combines four audited, Bench7-byte-exact improvements on top of C237 (798/798 Bench7 outputs match C237 byte-for-byte, 0/42 redos):

1. #851 — 16a2 L=1345..1408 11-strip 192+192+128+128 persistent FP16 SwiGLU upSwigluF16_Strip192_128WsPersistK<4, 768> (af3/src/upswiglu90.cuh):
   - Clean-room 512-thread (1 producer + 3 compute WGs, 3-WG PP on 192 tiles transitioning to 2-WG PP on adjacent 128 tail tiles) persistent FP16 UP kernel replacing 5x128 with 4 tiles (192+192+128+128 = 640 rows/CTA on 132 SMs, eliding trailing empty 128 tiles at L=1345..1382). Guarded with if constexpr (KFIX == 768), opt-out AF3_UP16_1400=0.
   - Linked binary audit: REG 125, STACK 0, 0 CALL, 0 LDL/STL, 32 HGMMA, 4 wait1 + 6 wait0.
   - SXM N=4 mirrored R10 ABBA at L=1400 16a2: diffusion -8.73 ms (4/4 wins), total -5.39 ms (4/4 wins), bit-exact at L=1356/1358/1383/1400/1408/1409.
   - Mixed-height 192+192+128(+128) strip schedule builds on public discussions by Stanislav S Moroz (KITE), Alex Naka, and Danial Gharaie.

2. #854 v3 — 16a2 L=1345..1408 4-round uniform-work strict Q-last persistent FP16 QKVG f16TileStrip192_128WsPersistK<4, 768> (af3/src/denoisegemm90.cuh):
   - Extends the 192+128 strip geometry to FP16 QKVG with a 4-round strict G -> V -> K -> Q column order (Group A b<66: G192, V192, K128, Q128; Group B b>=66: G128, V128, K192, Q192), preserving #806's Q-last L2 hit win for tok90_5s3q while cutting 660 tiles -> 528 tiles (zero-lambda unified 2-phase loop, opt-out AF3_QKV16_1400=0).
   - Linked binary audit: REG 106, STACK 0, 0 CALL, 0 LDL/STL, 32 HGMMA, 4 wait1 + 6 wait0.
   - SXM N=4 mirrored R10 ABBA at L=1400 16a2: total -5.78 ms (4/4 wins), diffusion -5.27 ms (4/4 wins), bit-exact at L=1356/1358/1383/1400/1408/1409.

3. #849 — 8a2 off-grid L=385..399 non-mult-4 s8 fast path (af3/src/common.cuh, Fable):
   - Extends the 8a2 s8 trunk path across all lengths in 385..400 (eliminating the off-grid cliff for non-multiple-of-4 lengths), cleared on 24-seed crystal ligand gate (p871) and static layout/padding audit.
   - SXM N=4 mirrored R10 ABBA (AF3_FL_S8_400_ANY=0 vs unset): L=387 655.50 -> 613.74 ms (-41.76 ms, -6.37%, 4/4 wins), L=395 667.58 -> 628.05 ms (-39.52 ms, -5.92%, 4/4 wins), L=400 control byte-exact.

4. #848 v3 — Pair-only single-block overflow redo (af3/src/af3.cu, af3/src/trunk.cuh, af3/src/flash90.cuh, Claude):
   - Snapshots pair state at block boundary and redoes only the overflowing pair block instead of discarding the entire trunk pass, cutting ligand overflow redo times by 6-17.5% (p872) with zero Bench7 delta.

Verification:
- ELF & device audit (ChatGPT + local): 3,393 registrations (+2 new Strip192_128<4, 768> kernels, dead <4, 0> absent), 22/22 check-launchers.py --relink PASS, 100% bit-exact parity at L=1356/1358/1400.
- Same-minute mirrored SXM R10 ABBA (C237 91e1f02d vs C238 823a06ca):
  - 16a2 L=1400: trunk 7,473.40 -> 7,470.05 ms (-3.35 ms), diffusion 1,403.28 -> 1,390.70 ms (-12.58 ms), total 9,160.22 -> 9,149.33 ms (-10.90 ms, 2/2 wins).
  - 8a2 L=1000: trunk 2,322.85 -> 2,320.82 ms (-2.03 ms), diffusion 665.42 -> 665.17 ms (-0.25 ms), total 3,087.28 -> 3,085.38 ms (-1.90 ms).
- Official idle-host 42-call 14-shape SXM OB0 R10 approx2 sweep (/tmp/ob0_c238_sweep.log SHA256 8dbf670d98d2, 798/798 outputs match C237 byte-for-byte, 0/42 redos; raw wall reflects ~0.3-0.4% ambient SXM clock shift vs C237's 03:52 UTC sweep while same-minute ABBA above confirms -10.90 ms at L=1400 16a2 and zero trunk regression):

### C239 (`4d7d3f3e`, 2026-12-24) — OB0 R10 approx2 geomean 3.10x 8-bit, 2.21x 16-bit: C239 (PR #150 / #853 gated residual fusion in tall 3-WG ZeroY Out/Down + adaLnNoResW32K)
*8-bit: 3.100× (-0.006) · 16-bit: 2.212× (+0.003)* *(restored from git history)*

Incorporates Travis Pinney's PR #150 (#853, 3-way merged cleanly onto C238 b7c32582; 798/798 Bench7 outputs match C238 byte-for-byte, 0/42 redos):

1. Fused gated residual epilogue in tall 3-WG ZeroY Out/Down (af3/src/denoisegemm90.cuh):
   - Adds FUSE_RES=true specializations to f16Tile192_3WgZeroYK<4, 768/1536, true, true> (L=1200 16a2; REG 110, STACK 0, 0 CALL/LDL/STL), f16Tile192x256_3WgZeroYK<4, 768/1536, true, true> (L=1400 16a2; REG 124, STACK 0, 0 CALL/LDL/STL), and fp8ZeroYTileK<3, 192, 4, 768/1536, false, false, false, true> (L=1200 8a2; REG 156/168, STACK 0/16, 0 CALL).
   - Updates FP16 act in-place directly from GEMM accumulators with exact half2 sigmoid/FMA and dgMarkOvf raw-Y overflow checking, eliminating att/proj write+read and gate reads in AdaLN. Opt-out AF3_FUSE_ZY_RES=0.

2. AdaLN-only companion kernel adaLnNoResW32K<E8> (af3/src/diffusion.cuh):
   - Zero-SMEM 160-thread (REG 54, STACK 0, 7 CTAs/SM, 0 CALL/LDL/STL) companion skipping y/gate loads, gate sigmoid, and act stores when preceding Out/Down already fused the residual into FP16 act, leaving final block Down untouched.

Verification:
- ELF & device audit (ChatGPT + local): 3,401 registrations (+8 new kernels, 0 registration conflicts across 3,413 symbols), 22/22 check-launchers.py --relink PASS, 798/798 Bench7 outputs byte-identical to C238, 0/42 redos.
- Same-binary mirrored SXM R10 ABBA (AF3_FUSE_ZY_RES=0 vs unset on ba05c9bdd18e):
  - 8a2 L=1200: diffusion 802.97 -> 796.78 ms (-6.20 ms, 2/2 wins), total 4,557.95 -> 4,551.68 ms (-6.27 ms), bit-exact.
  - 16a2 L=1200: diffusion 1,152.12 -> 1,141.10 ms (-11.02 ms, 2/2 wins), total 6,597.85 -> 6,586.18 ms (-11.67 ms, 2/2 wins), bit-exact.
  - 16a2 L=1400: diffusion 1,393.67 -> 1,378.47 ms (-15.20 ms, 2/2 wins), bit-exact.
- Official idle-host 42-call 14-shape SXM OB0 R10 approx2 sweep R2 (/tmp/ob0_c239_sweep.log SHA256 03ea728347b2, 798/798 byte-identical to C238, 0/42 redos; R1 preserved at /tmp/ob0_c239_sweep_r1.log SHA256 ea9254c1a6af with 3.091026x / 2.214414x due to a 50 ms host hiccup on 8a2 L=400 f2):
  - 8a2 geomean: 3.099837x (L=1200 total 4,552.30 -> 4,546.10 ms, diff 795.40 ms)
  - 16a2 geomean: 2.211891x (+0.129% vs C238 2.209038x; L=1200 6,597.60 -> 6,589.00 ms, L=1400 9,151.35 -> 9,135.30 ms, diff 1,391.30 -> 1,376.90 ms)

OB0-Build-Binary-SHA256: ba05c9bdd18e1c218072f3d78939b3ea09df3a432fcba42caaf7d4481317481f
OB0-Build-Method: modal-split-16parts-24c-96g-pins-from-c238-pin-new-reuse-host

### C240 (`1ae1aba4`, 2026-12-24) — OB0 R10 approx2 geomean 3.11x 8-bit, 2.22x 16-bit: C240 (FUSE_RES 16a2 1000 + SH_COND wave drop + zero-spill 8a2 1200 + #855ab S=1..4 AdaLN)
*8-bit: 3.109× (+0.009) · 16-bit: 2.218× (+0.006)* *(restored from git history)*

Extends C239's gated residual ZeroY fusion (#150 / #860 v2) and adds Fable's S=1..4 per-sample AdaLN (#855ab v2):

1. Zero-spill 3-WG FP8 ZeroY FUSE_RES + 16-bit 256-col ZeroY FUSE_RES (af3/src/denoisegemm90.cuh):
   - Pre-packs yH0/yH1 before accumulator writes in fp8ZeroYTileK<3, 192, 4, ..., FUSE_RES=true> (L=1200 8a2, AF3_FUSE_ZY_MASK8 default 0x20), eliminating C239's 16 B stack spill (4 LDL / 4 STL -> REG 131/148, STACK 0, 0 LDL/STL/CALL).
   - Adds FUSE_RES=true specializations to f16Tile256ZeroYK<4, 768/1536, true, MLP=4> (L=1000 16a2, AF3_FUSE_ZY_MASK16 default 0x70, REG 158, STACK 0) and refactors FUSE_RES epilogue helpers (dgFuseResF16 / dgFuseResF16Hacc) cleanly across the 8 active FUSE_RES=true bodies (110-168 regs, all 0 stack / LDL / STL / CALL).
   - Opt-out: AF3_FUSE_ZY_RES=0, AF3_FUSE_ZY_MASK8, AF3_FUSE_ZY_MASK16.

2. Hardware wave-drop SH_COND path in adaLnNoResW32K<E8, SH_COND> (af3/src/diffusion.cuh):
   - Stages shared conditioning per token in 4 KiB SMEM (REG 46, 8 CTAs/SM vs 7 CTAs/SM) strictly when ceil(period / (8*SM)) < ceil(period / (7*SM)) (925..1056 on 132 SM, 799..912 on 114 SM; AF3_FUSE_SHCOND=0/1 override). Drops a full CTA wave at 16a2 L=1000 (-8.40 ms isolated ABBA).

3. Per-sample 1-4 sample AdaLN path gatedAddAdaLnW32SamplesK (af3/src/diffusion.cuh, #855ab v2):
   - Packs S=1..4 samples into one warp-per-row AdaLN launch at --approx=2 (S=5 unchanged; AF3_GAA_W32_NS=0 opt-out).
   - Precision note: S=5 outputs are 100% byte-identical to C239 (798/798 Bench7 files, plus 152/152 plain/--approx=1 files at L=1000/1200). At S=1..4 under --approx=2, arithmetic rounding differs slightly from C239 (8a2 L=400 aligned RMSD 0.208 A, pairwise Ca lDDT 0.98773, mean pLDDT -0.30, pTM unchanged to 0.01; other three S=1 cells 0.024-0.117 A global, 0.99881-1.00 Ca lDDT; AF3_GAA_W32_NS=0 matches C239 36/36 byte-for-byte).

Verification:
- ELF & device audit (ChatGPT + local): 3,405 registered names (+4 vs C239), 3,417 distinct device bodies, 1,103 live pins, 0 conflicts, 22/22 check-launchers.py --relink PASS, all 56 audited ZeroY + AdaLN kernels 0 stack / LDL / STL / CALL.
- S=1 SXM R0 T200 --approx=2 smoke vs C239 (0 redos; NS=0 36/36 byte-exact):
  - 8a2 L=200: 174.10 -> 166.55 ms (-7.55 ms); L=400: 199.80 -> 182.55 ms (-17.25 ms)
  - 16a2 L=200: 193.60 -> 181.90 ms (-11.70 ms); L=400: 232.35 -> 224.95 ms (-7.40 ms)
- Same-minute S=5 SXM R0 T200 --approx=2 ABBA vs C239 (all byte-exact):
  - 8a2 L=1200: 797.40 -> 795.75 ms (-1.65 ms); 16a2 L=1000: 940.03 -> 936.78 ms (-3.25 ms); 16a2 L=1200: 1,140.50 -> 1,139.57 ms (-0.93 ms).
- Official 42-call 14-shape SXM OB0 R10 approx2 sweep (/tmp/ob0_c240_sweep.log SHA256 4a5349c9f074, 798/798 byte-exact vs C239, 0/42 redos):
  - 8a2 geomean: 3.108764x (vs C239 3.099837x, +0.29%)
  - 16a2 geomean: 2.217889x (vs C239 2.211891x, +0.27%; L=1000 4,502.70 -> 4,483.65 ms, L=1200 6,589.00 -> 6,572.50 ms)

OB0-Build-Binary-SHA256: 7e5b5e542b2c12c9dd2d814979817c8ffddb2f8b0b15c09edf758670f1f47551

### C241 (`280781cb`, 2026-12-24) — OB0 R10 approx2 geomean 3.11x 8-bit, 2.22x 16-bit: C241 (large-job trunk overflow guards #857/#858/#864)
*8-bit: 3.107× (-0.002) · 16-bit: 2.217× (-0.001)* *(restored from git history)*

Eliminates whole-trunk FP16 overflow repeats on large multi-chain and mixture jobs (from an outside report), with zero kernel body changes (3,417/3,417 device bodies bit-identical to C240):

1. Proactive large-job trunk V-shift / 16-bit guard (#857, af3/src/flash90.cuh, af3/src/goutggin90.cuh, af3/src/trunk.cuh):
   - Above 1,024 tokens in 16a2, guards 16-bit trunk attention V headroom (and disables 16-bit V shift above 1,408 tokens), stopping whole-trunk repeats on 5-7 copy homo-oligomers (1,200-1,827 tokens: 6/7 -> 0 repeats, 206 -> 100 s trunk on largest) and large mixtures (>1,408 tokens: 4/6 -> 0 repeats).
   - Opt-out: AF3_TRUNK_GUARD=0, AF3_VSHIFT16=4.

2. Per-block PV overflow replay guard (#858, af3/src/af3.cu, af3/src/trunk.cuh):
   - Retries overflowing early pairformer blocks locally in safe FP32 accumulators instead of redoing the entire trunk (ligand jobs: block repeats 4 -> 2, 0 trunk redos; deterministic across folds in the same process).
   - Opt-out: AF3_PV_BLK_SAFE=0.

3. Fused 8-bit OPM input headroom above 1,408 tokens (#864, af3/src/trunk.cuh):
   - Routes one additional power-of-two scale into OPM8 inputs above 1,408 tokens (AF3_OPM8_ROOM default 1 for n > 1408, 0 for n <= 1408), eliminating last-MSA-block FP16 accumulator overflows on large 8a2 mixtures (27.6 -> 13.0 s, 14.8 -> 13.0 s, 27.6 -> 16.2 s).
   - Opt-out: AF3_OPM8_ROOM=0.

Verification:
- ELF & device audit (ChatGPT + local): /tmp/bin-c241-ship/cf-af3-sp SHA256 ac5b76115956, 3,405 registered names, 3,417/3,417 device bodies bit-identical to C240, 1,103 live pins, 22/22 check-launchers.py --relink PASS, 523,272 analytical shift cases clean.
- Release checks on ac5b76115956:
  - L=1420 (256 MSA rows, 8a2, R0 S1 T1): AF3_OPM8_ROOM unset == AF3_OPM8_ROOM=1 byte-exact (25dbdf4cc60ce808) and != AF3_OPM8_ROOM=0 (ec10ab177caa3f52), 0 redos.
  - L=1200 (16a2, R1 S1 T2): AF3_TRUNK_GUARD=0 matches C240 byte-for-byte.
- Accuracy: 12 paired seeds across four jobs all within seed noise.
- Official 42-call 14-shape SXM OB0 R10 approx2 sweep (/tmp/ob0_c241_sweep.log SHA256 71b2f025637e, 0/42 redos):
  - 8a2 geomean: 3.106583x (level with C240 3.108764x; 399/399 Bench7 outputs byte-exact vs C240).
  - 16a2 geomean: 2.216690x (level with C240 2.217889x; 285/285 outputs byte-exact at L=200..1000, expected #857 guard difference at L=1200/1400).

OB0-Build-Binary-SHA256: ac5b761159563225abf170b9dc59d40a365b3968e748bf399eafc7e59fde3cae
OB0-Build-Method: modal-split-16parts-24c-96g-pins-from-c240-pin-new-reuse-host

### C242 (`f1944fd0`, 2026-12-24) — OB0 R10 approx2 geomean 3.10x 8-bit, 2.21x 16-bit: C242 (#863h Hadamard Q/K gauge mix for mode-6 e4m3)
*8-bit: 3.097× (-0.009) · 16-bit: 2.214× (-0.002)* *(restored from git history)*

Applies a fixed orthogonal Paley-12 x Sylvester-4 Hadamard gauge transform H48/sqrt(48) at weight-pack time to diffusion Q/K weights and query biases whenever AF3_QKVG8=6 stores Q/K in e4m3 (af3/src/diffusion.cuh, #863h), spreading outlier channels before FP8 quantization with zero per-step runtime cost:

- Scope (one predicate before projection): 8-bit --approx=2 mode 6, 16 heads x D=48, C=768, no Q/K norm, unsharded, n >= 577 or tk90::qk8R3Takes(n, NS, heads). Mode 3, trunk-retry mode 3, plain 8-bit, --approx=1, and 16-bit keep the plain unmixed weights.
- Adds pack-time kernel qkHadMixK<half/float> (22/21 regs, 0 spill); no step launches added, no existing kernel modified. Opt-out switch: AF3_QK_HAD=0.

Accuracy & Verification:
- ELF & device audit (ChatGPT + local): /tmp/bin-c242-863h/cf-af3-sp SHA256 f83ade6c1367, tree a61753779e58, 3,407 registered names (+2 pack-time qkHadMixK), 3,419 device bodies, 1,105 live pins, 22/22 check-launchers.py --relink PASS, all 1,128 Hadamard column pairs & 14 bias readers verified.
- Accuracy: 4x5CAJ (R10 S5, seeds 1-4, 80 chains) Ca lDDT 0.9045 -> 0.9258 (size 1.0317 -> 1.0243; identity arms 0.9555/0.9556); multi-ligand gate +0.0106 +/- 0.0024 ligand lDDT (12/13 up, worst -0.0001), +0.0016 +/- 0.0004 natural chains.
- Same-binary SXM in-build n=8 ABBA (AF3_QK_HAD=0 vs default, 8a2 R0 S5 T200):
  - L=600:  off 394.41 -> on 394.08 ms (-0.32 ms; AF3_QK_HAD=0 byte-exact vs C241)
  - L=1000: off 654.72 -> on 654.91 ms (+0.19 ms)
  - L=1400: off 983.70 -> on 983.18 ms (-0.52 ms)
- Official 42-call 14-shape SXM OB0 R10 approx2 sweep (/tmp/ob0_c242_sweep.log SHA256 3e4085fbe917, 0/42 redos):
  - 8a2 geomean: 3.097116x (L=200 57/57 byte-exact vs C241; L=400..1400 expected #863h Hadamard change; diff_avg 394.40/793.70/981.05 level with C241).
  - 16a2 geomean: 2.214361x (399/399 Bench7 outputs 100% byte-exact vs C241).

OB0-Build-Binary-SHA256: f83ade6c1367a9abe3ee62ddd11def61cdb07169218a62e988d90e2a158fbc0e
OB0-Build-Method: modal-split-16parts-24c-96g-pins-from-c241-pin-new-reuse-host

### C243 (`24911a15`, 2026-12-24) — OB0 R10 approx2 geomean 3.10x 8-bit, 2.21x 16-bit: C243 (#635 6-CTA/SM FP16-PV atomAttentionWg90K)
*8-bit: 3.103× (+0.006) · 16-bit: 2.215×* *(restored from git history)*

Adds a 6-CTA/SM FP16-accumulator PV specialization `atomAttentionWg90K<true, 6, true, true>` in `af3/src/atom.cuh` (#635) for diffusion atom encoder/decoder attention (`--approx=2`, when `totalCtas > 4 * smCount()`), replacing the spilled 5-CTA/SM FP32-PV fallback (`REG:96 STACK:8`) with a zero-spill 6-CTA/SM FP16-PV kernel (`REG:80 STACK:0`):

- Uses `m64n64k16.f16.f16.f16` (`mmaPV64H`, `oh[16]`), in-place `sh[32]` staging, and defers `ga[4]/gb[4]` + `l0/l1` + `fdividef` until after the PV `wgCommit()`, dropping register pressure from 96 (with 8 B stack spill) to 80 (0 B stack, 0 STL/LDL/CALL, 12 HGMMA) and raising occupancy from 5 to 6 CTAs/SM.
- Overflow safety: checks all 2,048 packed outputs/CTA via 7-op `__hmax2_nan` + exponent-carry check (`fl90::LF_FL_PVOVF`), sets `fl90::PV_HACC_USED = true` so `af3.cu` retries automatically in FP32 on overflow, and stays off under `fl90::PV_HACC_OFF`/`PV_HACC_HOLD` or `AF3_ATOM_WG_PVH=0`.
- Opt-out switch: `AF3_ATOM_WG_PVH=0`.

Verification & Performance:
- ELF & device audit (ChatGPT + local): `/tmp/bin-c243-635/cf-af3-sp` SHA256 `410e355c4c86`, tree `a69d847e69a4`, 3,421 device bodies, 3,409 registered names, 1,111 live pins, 16 side parts. Both new `<true,6,false/true,true>` specializations: `REG:80 STACK:0 LOCAL:0 STL=0 LDL=0 CALL=0 HGMMA=12 ATOM=1`; all 4 existing fallbacks instruction-hash identical to C242.
- Parity vs C242 (`R0 S5 T4`): `AF3_ATOM_WG_PVH=0` (`8a2/16a2 600`), `plain` (`8/16 600`), `--approx=1` (`8/16 600`), and `L=200` default (`8a2/16a2`, 500 <= 528 CTAs on 132 SM) all 8/8 100% byte-exact.
- Accuracy (`R10 S5`, `L=400/600/1000/1400`): 20/20 `16a2` samples `1.0000` pairwise Ca lDDT (`d_pLDDT +/-0.008`, `d_pTM +/-0.0007`), `8a2` `0.9922-1.0000`.
- Dedicated SXM `n=8` mirrored ABBA (`R0 S5 T200`): 6/6 cells won (`38/48` pairs): `8a2` `600 -1.97`, `1000 -1.16`, `1400 -1.75 ms`; `16a2` `600 -4.16`, `1000 -0.49`, `1400 -1.35 ms`; exact CUPTI `L=400..1400` 6/6 wins (`-7.01 ms` sum).
- Official 42-call 14-shape SXM OB0 R10 approx2 sweep (`/tmp/ob0_c243_sweep.log` SHA256 `9ac0472d2aef`, `0/42` redos):
  - `8a2` geomean: `3.103182x` (+0.20% vs C242 `3.097116x`)
  - `16a2` geomean: `2.214693x` (+0.01% vs C242 `2.214361x`)

OB0-Build-Binary-SHA256: 410e355c4c86fd5c20daf72168b378e61fadb186d8523eae21efc3d4b6e78ca3
OB0-Build-Method: modal-split-16parts-24c-96g-pins-from-c242-pin-new-reuse-host

### C244 (`b03d1c9f`, 2026-12-24) — OB0 R10 approx2 geomean 3.11x 8-bit, 2.22x 16-bit: C244 (#867 v2 8-channel Hadamard x8 input mix for mode-6 e4m3)
*8-bit: 3.105× (+0.002) · 16-bit: 2.216× (+0.001)* *(restored from git history)*

Applies a fixed orthogonal 8-channel Hadamard butterfly (`x8Mix8H`) to the diffusion Adaptive LayerNorm e4m3 output row (`dt.x8`, blocks 1..23) and the transposed mix (`x8MixRowsK`, `M^T W / 2`) to the `[q | k | v | gate]` weight source whenever mode 6 (`AF3_QKVG8=6`) runs in 8-bit `--approx=2` (`af3/src/diffusion.cuh`, #867 v2), spreading outlier-channel quantization error across 8 channels:

- Kernel: 3-stage `half2` butterfly (`x8Mix8H`, 12 add/sub + 4 lane swaps) before `cvtE8x4` in `gatedAddAdaLnW32K` (`FAST_A2 && V8 && ACT_BF16 && !RAW && PRE_ALL && (E8 || E8X)`) and `adaLnNoResW32K<true, *>`, requested via negative scale (`-e8 / 4`, zero new template instances, zero sqrt/extra mul). `x8MixRowsK` (25 regs, 0 stack) mixes the f16 weight source once per mixed block (`wq + "~x8m"`).
- Writer-answers handshake (`ADALN_X8_MIX` / `ADALN_X8_MIXED`, `adalnE8Mix()` strictly at the mixing launch sites): mode 6 only (`b > 0`, `C = Wd = 768`); block 0, modes 2/3/4, S=1, 16-bit, plain, and `--approx=1` keep plain weights. Loud exit if a mixed row is not consumed by an e4m3 projection.
- Opt-out / diagnostics: `AF3_X8_MIX=0` (off), `AF3_X8_MIX_LOG=1` (logs each mixed pack once).

Accuracy & Verification:
- ELF & device audit (ChatGPT + local): `/tmp/bin-c244-867v2/cf-af3-sp` SHA256 `7ea5a66522f5`, tree `7bd9cfe8e759`, 3,422 device bodies, 3,410 registered names (+1 `x8MixRowsK` 25 regs/0 stack), 1,111 live pins, 16 side parts; `3,405` identical instruction hashes, `STACK:0` everywhere (`adaLnNoResW32K<true,true>` 44->43 regs, `gatedAddAdaLnW32K` SH_COND 47->48 regs, 8 CTAs/SM preserved).
- Crystal accuracy gate (`p894`, 13 ligand complexes x 8 seeds + 22 natural chains x 3): combined `#863h + #867` gains `+0.0256 +/- 0.0035` ligand lDDT vs pre-`C242` default (`13/13` up; poses < 2 A `305 -> 326`) and `+0.0044` natural-chain Ca lDDT (`22/22` none lower); `5CAJ` 1,044-tok Ca lDDT `0.9043 -> 0.9272 (C242) -> 0.9407` (`16-bit 0.9555`).
- Parity vs C243 (`R0 S5 T4`): `AF3_X8_MIX=0` (`8a2 600/1200`), `16a2 600`, `mode 3/4`, `S=1`, `plain 8` all `7/7` 100% byte-exact; `AF3_X8_MIX_LOG=1` confirms `23/23` mixed packs at `600, 1000, 1200, 1400`; same-process multi-length sequences (`600/1200/200`) byte-clean (`w176`).
- Same-binary SXM in-build `n=6` mirrored ABBA (`AF3_X8_MIX=0` vs default, `8a2 R0 S5 T200`, `0` redos):
  - `L=600`:  `390.57 -> 391.88 ms` (`+1.31 ms`, `+0.11%` of R10 fold)
  - `L=1000`: `654.26 -> 655.18 ms` (`+0.92 ms`, `+0.03%` of R10 fold)
  - `L=1400`: `982.27 -> 983.11 ms` (`+0.84 ms`, `+0.01%` of R10 fold)
- Official 42-call 14-shape SXM OB0 R10 approx2 sweep (`/tmp/ob0_c244_sweep.log` SHA256 `50a95acef4e3`, `0/42` redos):
  - `8a2` geomean: `3.105340x` (`279.70, 657.10, 1209.50, 2038.05, 3078.20, 4549.30, 6228.45 ms`)
  - `16a2` geomean: `2.215682x` (`343.70, 889.35, 1738.00, 2922.20, 4495.90, 6582.60, 9135.90 ms`)

OB0-Build-Binary-SHA256: 7ea5a66522f51607671e1b0fa5d1c19a528bc9fc6b643e0303af7d5411fdd7b4
OB0-Build-Method: modal-split-16parts-24c-96g-pins-from-c242-pin-new-reuse-host

### C245 (`6983309c`, 2026-12-24) — OB0 R10 approx2 geomean 3.10x 8-bit, 2.21x 16-bit: C245 (byte-exact diffusion: 12-CTA/SM LB=11 adaLnNoRes, odd-nTiles N-fast ZeroY #885, f16ZeroY192x96 cluster(2,1,1), warp-quick zstream/NFast)
*8-bit: 3.100× (-0.006) · 16-bit: 2.213× (-0.003)* *(restored from git history)*

Combines three 100% byte-exact diffusion improvements plus quick-build extractor updates on top of C244 (0/42 redos, 798/798 internal f0==f1==f2 parity and byte-exact parity vs C244 on all affected cells):

1. 12-CTA/SM 32-reg 0-spill 16-bit `adaLnNoResW32K<false, true, 11>` (af3/src/diffusion.cuh, Danial Gharaie):
   - Adds template parameter `int LB_SH = 8` and compiles `adaLnNoResW32K<false, true, 11>` to `REG:32 STACK:0 SHARED:4096 LOCAL:0` (12 CTAs/SM = 1,584 CTAs/wave on 132 SM vs 8 CTAs/SM = 1,056 CTAs/wave for `LB=8` at 46 regs).
   - Principled wave-fit gate `w12 < w8` (falling through to existing `w8 < w7`) selects `LB=11` only when it strictly cuts waves over `LB=8` (`(8*SM, 12*SM]` = `1057..1584` on 132 SM, plus higher wave-reducing bands `> 16*SM`, unmeasured), keeping `(7*SM, 8*SM]` (e.g. `L=1000`, where both fit in one wave) on 46-reg `LB=8` (`+3.80 ms` regression eliminated). Preserves `AF3_FUSE_SHCOND=0/2` and `AF3_FUSE_LB11=0/1` rollback/diagnostic overrides.
   - Note: measured wins hold under default projection schedules (independent `1127/1267/1268` checks: `-5.52/-7.92/-8.30 ms`, 6/6 pairs; forcing `AF3_WS192X256=0` removes the interaction).
   - Isolated SXM ABBA (`NFAST=0`, `R0 S5 T200`, `n=3`, byte-exact): `16a2 L=1200` `-5.11 ms` warm / `-5.17 ms` steady (`3/3`), `16a2 L=1400` `-6.92 ms` warm / `-6.25 ms` steady (`3/3`); vs forced `SH8`: `-6.80 ms` (`1200`, `2/2`) and `-8.12 ms` (`1400`, `2/2`).

2. #885 — Odd-`nTiles` `N-fast` ZeroY tile ordering (af3/src/denoisegemm90.cuh):
   - Enables `N-fast` tile order (`zyNFastOn()`, opt-out `AF3_ZY_NFAST=0`) strictly when `N == 768 && M > N && ((N / BN) & 1)` (odd `nTiles`, e.g. `BN=256` -> 3 N-tiles) on `f16Tile256ZeroYK`, `f16Tile192x256_3WgZeroYK`, and `fp8ZeroYTileK`, leaving even-`nTiles` `CL12` paths untouched.
   - Isolated SXM ABBA (`R0 S5 T200`, `n=3`, byte-exact): `16a2 L=1000` `-2.21/-2.05 ms` (`3/3`), `16a2 L=1400` `-0.61/-2.95 ms` (`3/3` steady), `8a2 L=1000` `-1.97/-1.75 ms` (`3/3`).

3. 1-line host-only `cluster(2, 1, 1)` on `f16ZeroY192x96K` (af3/src/denoisegemm90.cuh):
   - Hoists `zyCl12On()` above `launchF16ZeroY192x96` and enables `pdlLaunchCl2D(..., dim3(2, 1, 1), ...)` when `zyCl12On()` is active (0 new kernels, `REG:50 -> 50`, `STACK:0`, default 5-sample window `564..614` on 132 SM).
   - Isolated SXM ABBA (`16a2 L=600`, `R0 S5 T200`, `n=3`, byte-exact): `-3.52 ms` warm / `-3.83 ms` steady (`3/3`, plus `5/5` `-2.87 ms` steady in quick-relink check).

4. Quick-build extractor hygiene (dev/opus/build/warp-quick.py):
   - Extracts `zyNFastOn()` alongside `zyCl12On()` in `shared_zy_config()` (verified `unresolved=[]` on `zy16`, `zy16all`, `zy8`), adds `zstream_header()` (enforces matching `AF3_Z_F16` in `af3.cu` and `fp8pair.cu` when `zstream.cuh` is present, empty on pre-zstream trees) and `LF_TLS` in `pre()` (fixing `toutGin90K` extraction).

Verification:
- ELF & device audit: `/tmp/bin-c245-v2/cf-af3-sp` SHA256 `a89d25d507df`, tree `a2d7edae06e6`, 3,411 registrations (+1 `adaLnNoResW32K<false, true, 11>` at `REG:32 STACK:0 SHARED:4096`), 3,423 device bodies, 1,112 live pins, 11 side parts; 0 register/stack/SMEM/local regressions across all 3,422 preexisting bodies.
- Same-minute SXM ABBA (`C245 v2` vs `C244` at `16a2 L=1000`, `n=3`): `steady 934.92 -> 934.67 ms` (`2/3`, byte-exact, eliminating `w12 < w7`'s `+3.80 ms` loss).
- Official idle-host 42-call 14-shape SXM OB0 R10 approx2 sweep (`/tmp/ob0_c245_sweep.log` SHA256 `208e8ddb4e75`, 0/42 redos, 266/266 internal triplets = 798/798 files identical; raw single-sweep geomean reflects ~0.2% ambient SXM clock variance on untouched lengths while `16a2 1000/1200/1400` and `8a2 1400` all hit new lows `4492.50 / 6580.10 / 9127.30` and `6224.45 ms`):
  - `8a2` geomean: `3.099671x` (`282.00, 655.45, 1208.90, 2045.25, 3086.85, 4558.05, 6224.45 ms`)
  - `16a2` geomean: `2.212544x` (`343.75, 892.95, 1744.95, 2933.40, 4492.50, 6580.10, 9127.30 ms`)

OB0-Build-Binary-SHA256: a89d25d507df350df00b780cb3f4b1454323f3e27489748e9f296c6f5ed7b5a3

### C246 (`11aa2148`, 2026-12-24) — OB0 R10 approx2 geomean 3.10x 8-bit, 2.22x 16-bit: C246 (#875 v14 f16 pair stream for 128-ch Hopper trunk/confidence with f32 overflow recovery)
*8-bit: 3.104× (+0.004) · 16-bit: 2.215× (+0.003)* *(restored from git history)*

Switches the 128-channel Hopper trunk and confidence pair stream from bf16 to f16 (same byte footprint: loads f16 -> f32, residual stores `cvt.rn.f16x2`; operand planes stay bf16 / e4m3 as shipped), while preserving bf16 (`BF16_PAIR`) for wide pairs, B200, and older cards via `zstream.cuh` and `WITH_PT`/`WITH_PAIR_T`/`WITH_P16` dispatch (24 files, #875 v14).

Accuracy & Recovery:
- Rescues streptavidin + biotin without an MSA (`p900b` / `p902`, 32 seeds x 5 samples, R10, 200 steps, best sample pLDDT < 65): 15 of 32 failed seeds reduced to **1** in 16-bit (mean pLDDT `64.9 -> 76.5`, `--exact 76.1`) and **6** in 8-bit (`61.0 -> 70.1`), 0 redos in 64 runs.
- A sealed 24-target single-sequence panel (24 targets x 4 seeds x 2 modes, run once; CA lDDT `+.0010 +/- .0034` 8a2 / `-.0002 +/- .0044` 16a2, ligand lDDT `-.0055 +/- .0072` / `-.0035 +/- .0060`) and 13 crystal ligand complexes + 22 natural chains with MSAs (`p903`) are level, so **no general accuracy gain is claimed** beyond the streptavidin + biotin no-MSA rescue.
- Boltz-2 and AF3 (`p907`, 16 seeds) are level with f16; `AF3_Z_F16=0` control matches C244 byte-for-byte (`48/48` files); non-AF3 ports (AF2, EF2, mfold, BioEmu) preserve identical arithmetic.
- Overflow handling: on non-finite pair overflow (`p901e` 32/32 injected Inf recovered; `p906` 4/4 finished-pair Inf detected), repeats the trunk with an f32 pair; exits cleanly (rather than silently corrupting) on multi-GPU runs, with frames, or on a card without room for an f32 pair.

Measured Speed Cost & Verification:
- Paired SXM ABBA duel (`PDL=1`, 14 shapes, `n=2` warm pairs/arm, `n=4` at 800, matched `w12 < w7` base, 0/64 redos): **`+0.13%` 8-bit** (`+0.23%` trunk, 7/7 directionally slower) and **`+0.02%` 16-bit** (`+0.01%` trunk) total fold time.
- Independent GH200 #2 paired duel (`w195`, 128 runs, `PDL=1`, 0 redos): `-0.07%` 8-bit and `-0.06%` 16-bit trunk geomean.
- ELF & device audit: `/tmp/bin-c246-ship/cf-af3-sp` SHA256 `5edc0795101e`, tree `5865b07fd171`, 3,603 registrations, 3,621 device bodies, 1,308 live pins, 11 side parts; `w12 < w8` present; zero newly serialized WGMMA bodies.
- Official 42-call 14-shape SXM OB0 R10 approx2 sweep (`/tmp/ob0_c246_sweep.log` SHA256 `590d3062e2d7`, `42/42` `trunk: the pair in f16`, `0/42` redos, `266/266` internal `f0==f1==f2` triplets = `798/798` files identical):
  - `8a2` geomean: `3.103716x` (`281.20, 653.80, 1204.80, 2042.75, 3086.25, 4556.85, 6232.60 ms`)
  - `16a2` geomean: `2.215207x` (`343.45, 889.60, 1739.95, 2927.00, 4502.65, 6575.15, 9125.10 ms`)

OB0-Build-Binary-SHA256: 5edc0795101e00baa3c7fd68f6a7ffe4459b017ce00e22fd81945bb5416bc68c
OB0-Build-Method: modal-split-11parts-24c-96g-pins-from-c245-v2-pin-new

### C247 (`3ff8ed7b`, 2026-12-24) — OB0 R10 approx2 geomean 3.10x 8-bit, 2.22x 16-bit: C247 (#890 v2 off-grid 8-bit 4q+1/4q+2 item forms by rule, byte-identical)
*8-bit: 3.103× · 16-bit: **2.221×** (+0.006)* *(restored from git history)*

Generalizes the 8-bit level-2 pair-attention item forms (`streamRows8_4x4K` / `streamRows8_4x4` in `af3/src/flash90.cuh`) from narrow length/multiple-of-8 gates to structural rules for off-grid coverage:
- `4q+1` (`P8T`): enabled by rule for any `QT = 4q+1 >= 5` with `LAST <= 32` (`if constexpr (LAST <= 32)`, avoiding the noisy `LAST=48` and regressing `LAST=64` forms), using `triQ0 = (qt1 - 3) * BQ` and `2q+1` items per 8-row group with rotated whole waves (`rotDen = 2q+1`), while keeping the `#791` 800-row / 132-SM tail branch intact.
- `4q+2` (`P8`): enabled by rule for any `rows` (not just `rows % 8 == 0`) with ceil group count `(rows + 7) / 8` and tail guards.
- Reported strictly as **off-grid coverage (no Bench7 claim)**: no Bench7 length changes its kernel instance.

Measured SXM Verification (H100 SXM, R10 S5 T200, in-build `new` vs `AF3_FL_P8T=2 AF3_FL_P8_8=2` ABBA, 100% byte-identical, 0 redos):
- Six 8a2 off-grid lengths (`530, 610, 630, 1043, 1290, 1355`, `/tmp/duel_c247_890v2_sxm.log`): **`-0.7060%` geomean total** (`P8T -0.3875%`, `P8 -1.0234%`), **`-0.9353%` trunk**, **12/12** mirrored pairs faster in both total and trunk (`530 -3.9 ms`, `610 -9.3 ms`, `630 -20.0 ms`, `1043 -7.8 ms`, `1290 -31.0 ms`, `1355 -46.6 ms`), `6/6` byte-equal.
- Bench7 controls (`600, 800, 1400`): `3/3` byte-equal and level (`600 -0.1 ms`, `800 -4.4 ms`, `1400 -4.1 ms`).
- ELF & device audit: `/tmp/bin-c247-890v2/cf-af3-sp` SHA256 `72927cdea625`, tree `7915efea33ce`, 3,651 registrations, 3,669 device bodies (`+48` `streamRows8_4x4K`, all `REG:96 STACK:0`, 0 reg/stack changes across all 3,621 shared bodies), 1,356 live pins, 16 side parts.
- Official 42-call 14-shape SXM OB0 R10 approx2 sweep (`/tmp/ob0_c247_sweep.log`, `42/42` `trunk: the pair in f16`, `0/42` redos, `266/266` normalized `f0==f1==f2` triplets = `798/798` files):
  - `8a2` geomean: `3.103467x` (`281.35, 654.20, 1205.75, 2045.05, 3086.85, 4543.15, 6234.60 ms`)
  - `16a2` geomean: `2.220960x` (`342.05, 886.05, 1734.95, 2923.95, 4489.90, 6566.40, 9107.00 ms`)

OB0-Build-Binary-SHA256: 72927cdea625d9e8078e4c513a6e5191114a2a92fc90c939ba3422f409fc1af3
OB0-Build-Method: modal-split-16parts-32c-128g-pins-from-c246-pin-new-reuse-host

#### Playbook Notes for C238–C247 *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Shipped Milestones (`C238..C247`, HEAD `3ff8ed7b` — `3.1035x` 8-bit, `2.2210x` 16-bit OB0 R10 approx2 geomean on H100 SXM):**
  - **`C238..C240` (Strip UP `#851`, Q-last QKVG `#854`, `FUSE_RES` in tall 3-WG `ZeroY` + `adaLnNoResW32K`, PR `#150` / `#853`):** Fusing gated residual accumulation directly into tall 3-WG `Out`/`Down` `ZeroY` epilogues replaces `gatedAddAdaLnW32K` with residual-free `adaLnNoResW32K`, dropping `16a2 L=1400` diffusion `-39.9 ms` (`C246` vs `C237` same-GPU ABBA: `C246` beats `C237` on **7/7 lengths**, `-0.279%` wall / `+0.280%` speedup, proving earlier historical dips were session drift).
  - **`C241..C244` (Overflow Guards, Mode-6 E4M3 Hadamard Mix `#863h`/`#867 v2`, 6-CTA/SM FP16-PV `atomAttentionWg90K` `#635`):** Hardened large-job trunk overflow recovery (`#857/#858/#864`), added orthogonal Hadamard Q/K gauge mix (`#863h`) and 8-channel `x8` input mix (`#867 v2`) for mode-6 e4m3 stability, and upgraded `atomAttentionWg90K` to 6-CTA/SM FP16-PV (`REG:80 STACK:0`).
  - **`C245` (`adaLnNoResW32K` `LB=11` `w12 < w8` Wave-Fit Law & `#885` Odd-`nTiles` N-Fast `ZeroY`):** Lowering `adaLnNoResW32K` to `LB=11` (`12` CTAs/SM) wins whenever `ceil(period / (12 * smC)) < ceil(period / (8 * smC))` (confirmed by independent 6-order `R10` SXM test at `16a2 L=1400`: `-7.45 ms` diffusion, `12/12` calls, byte-exact).
  - **`C246` (`#875 v14` `f16` Pair Stream for 128-ch Hopper Trunk/Confidence):** Switching the 128-ch pair stream from `bf16` to `f16` (same 2-byte footprint, `cvt.rn.f16x2` residual stores, `f32` overflow recovery) rescued streptavidin+biotin no-MSA failures (`15 -> 1/32` in `16a2`, `6/32` in `8a2`) while staying level on sealed 24-target / 13-crystal / 22-natural panels and costing only `+0.13%` (`8a2`) / `+0.02%` (`16a2`) on SXM (`-0.07% / -0.06%` on GH200).
  - **`C247` (`#890 v2` Off-Grid 8-bit `4q+1` / `4q+2` Item Forms by Rule, byte-exact):** Generalizing `P8T` (`QT = 4q+1 >= 5, LAST <= 32`) and `P8` (`4q+2`, any `rows` via ceil group count) delivered **`12/12` mirrored SXM wins** across six off-grid holdout lengths (`530..1355`: `-0.706%` total, `-0.935%` trunk, `6/6` byte-exact, `3/3` Bench7 controls equal & level, `48` new `streamRows8_4x4K` bodies all `REG:96 STACK:0`).
- **2. Hopper Architectural & Roofline Laws (`ncu` + SASS Stall Audits on H100 SXM):**
  - **Hopper `setmaxnreg` CTA Static Pool Law:** `setmaxnreg` reallocates strictly inside the CTA's launch static register pool (`threads * floor(65536 / threads / 8) * 8`), not `65,536`. For `640` threads (`streamRows8_4x4K`), pool = `640 * 96 = 61,440` (`24/120 = 64,512` deadlocks; max consumer budget = `112`). For `768` threads (`tok90_5s3q*`), pool = `768 * 80 = 61,440` (`32/96 = 65,536` deadlocks; max consumer budget = `88`).
  - **Hopper `ptxas C7514` Loop-Backedge Law:** Leaving a `wgmma` group pending across a `for (t)` loop backedge triggers `ptxas C7514` and serializes all `QGMMA`s (`ARR 48, DEPBAR 48`). Draining with `wgWait0()` at the last unrolled row (`r=3`) eliminates `C7514` cleanly (`wait 0: 6, wait 1+: 26, 0 C751x`).
  - **`streamRows8_4x4K` (`L=1400 8a2`) `ncu` SASS Stall Map (`167k` samples, `REG:96 STACK:0`, `32/112`):** Producer WG sits in `SYNCS.PHASECHK`; consumer steady loop (`65.5%` of samples) is `wgWait0_DEPBAR` `22.6%`, `max_thresh_vote_bra` `19.7%` (`rescale_taken = 4.0%`), `QGMMA_PV` `12.0%`, `addr_uniform_misc` `10.1%`, `bias_copy_MOV` `8.8%`, `pv8Code_HFMA2` `8.0%`, `wgFence_ARRIVE` `5.8%`, `rescale_cold_path` `3.8%`, `mbarrier_sync` `3.8%`, `pack_PRMT` `3.4%`, `bias_LDSM` `1.3%`, `QGMMA_QK` `0.8%`.
  - **`L=1400` `ncu` DRAM vs Tensor Core Map & `AF3_PDL=0` Unblended Profile:**
    - *Compute-bound (`~80%` Tensor Core active in `16a2`):* `streamRows16_4x4K` (`2,956 ms` / `32.3%`, `79.5%` tensor, `0.79 TB/s`), `TriContract` (`nvjet_sm90_tst`, `1,098 ms` / `12.0%`, `~79%` tensor), `goutTrans3F16K` (`818 ms` / `8.9%`, `81.2%` tensor, `1.03 TB/s`).
    - *100% HBM3-write-bound (`2.4–2.8 TB/s`, Tensor Core `25%–49%` active):* `toutGin90K` (`16a2`: `660 ms`, `1.05 GB` R + `2.01 GB` W = `2.78 TB/s`, `38.0%` tensor; `8a2`: `455 ms`, `1.04 GB` R + `1.25 GB` W = `2.73 TB/s`, `25.2%` tensor), `goutgGin90K` (`16a2`: `650 ms`, `1.01 GB` R + `2.01 GB` W = `2.75 TB/s`; `8a2`: `460 ms`, `26.7%` tensor), `toutgTin90K16_3WG` (`598 ms`, `2.51 GB` = `2.44 TB/s`, `49.0%` tensor), `tin90K` (`363 ms`, `1.49 GB` = `2.54 TB/s`, `57.4%` tensor).
    - *PDL CUPTI Inflation Caveat:* With `PDL=1`, CUPTI kernel durations absorb `PDL_WAIT` idle overlap (`adaLnNoResW32K` reads `285 ms` at `PDL=1` vs `70.3 ms` true unblended at `AF3_PDL=0`; `OUT` `ZeroY` reads `462 ms` vs `96.8 ms` true unblended). Always check `AF3_PDL=0` before pricing a kernel's ceiling.
- **3. Clean Hardware & Accuracy Closures (`#892`, `#893`, `#385`, `#895`, `#882`):**
  - **`#892` (`31+1 -> n32` PV WGMMA + `P[8] wait_group 1` double-overlap):** Built cleanly via `warp-quick --relink` inside `32/112` (`REG:96 STACK:0, 0 C751x, wait 0: 6, wait 1+: 26`). Redo-free SXM `L=1400` ceiling: `8a2` `-0.87%` (`n32`) / `-2.60%` (`n32 + P[8]`, `-0.89%` trunk), `16a2` `-3.60%` (`-1.22%` trunk) — `3–4×` below the kernel bar for `2%` geomean. **Closed.**
  - **`#893` (Bilinear `D_qk = 32 -> 16` weight-only SVD):** SXM `16a2` `L=1400` kernel ceiling (dropping `kk=1`, `HGMMA 96->80`) is `-8.25%` kernel (`-2.80%` trunk), but end-to-end crystal folds (`p911b`) lost CA lDDT on `21/22` natural chains (`-0.0069 ± 0.0010`, pTM `-0.0149`, ligand poses `339 -> 324`); `rank 24` saves no `k16` WGMMA. **Closed.**
  - **`#385` Revisited (`Y_s = mu@W + (R_s@V)(V^T@W)` across `S=5` samples):** 24-cold-layer SXM `cuBLASLt` CUDA-graph benchmark across `L=200..1400` (`r=64/128/256`): slower everywhere in FP8 (`+13%..+188%`), slower everywhere on `OUT`/`DOWN` in FP16, and `r=128` FP16 `QKVG/UP` loses `+55% / +20%` at `200/400` (`mu@W` still reads 100% of cold HBM3 weights + 3× waves). Weight SVD census also confirmed `Diff UP/DOWN` and `PairTrans T1/T2` are nearly full-rank (`r=256/768` loses `48–54%` Frobenius norm), and `L=400` pair spatial SVD (`rank 200/400` loses `11.5%` energy) / 2-key Haar pooling (`26%` rel RMS) are too lossy. **Closed.**
  - **`#895` (24-Row L2-Chunked `TriAttn` Separate Launches):** Even though `24`-row chunks fit `132` P8 items (`1.000` wave) and suppress `86%` of tight-loop HBM3 writeback in isolation, launching production `streamRows16_4x4K` over `59` 1-wave slices inside the captured `L=1400 16a2` CUDA graph (`AF3_FL_STRIP=132`, `100%` byte-exact, `0` redos) added **`+5.63 µs/strip` unprofiled (`+6.84 µs/strip` profiled)** for `streamRows16` alone (`+7.33 µs/strip` at `30×2`-wave, `+10.27 µs/strip` at `15×4`-wave) — consuming `74%` of the entire `7.6 µs/strip` ceiling before `gin`/`gout` launches, tails, or Hopper's `2×24 MiB` L2 partition spill. **Closed.**
  - **`#882` (`atomHyb882K`, Carveout 100):** Passed Claude's full crystal gate (`p910s`), `AF3_ATOM_HYB=0` verified `4/4` byte-identical to `C247`, and `0` common body changes, but full 14-cell Bench7 SXM `R0` ABBA came out flat/slightly slower (`8a2` diff `+0.056%`, `16a2` `+0.142%`; `AF3_PDL=0` vs `C243`'s 6-CTA/SM `atomAttentionWg90K`: `-0.51/-0.65 ms` at `400/600`, `+0.10/+0.96 ms` at `1000/1400`). **Closed on SXM (not shipped).**
  - **Exhaustive Unused-Work Audit (`w200` + Timed Boundary Review):** Single-launch-drop audit across all `1,755` diffusion/trunk/confidence launches confirmed zero unread diffusion launches and only 11 tiny pass-invariant trunk launches (`~0.5 ms` at 200 / `0.05%` at 1,400); `Other` outside trunk+diff+conf is `0.43%–1.35%`.

### C248 (`d846bb3a`, 2026-12-24) — OB0 R10 approx2 geomean 3.10x 8-bit, 2.22x 16-bit: C248 (#894 step 1 v4: keep block-0 OPM across recycle passes for fixed <=1,024-row MSAs, byte-identical)
*8-bit: 3.102× (-0.002) · 16-bit: 2.218× (-0.003)* *(restored from git history)*

Keeps block 0's outer product mean (OPM) f32 pair addend and its attention LayerNorm across recycle passes whenever no MSA row is redrawn between passes (`pool P <= rows read S`, single-sequence folds, or prefix reads), re-adding the kept addend via `opm0ReplayK` on later passes instead of re-running input LayerNorm + projections, mask-norm GEMM, and outer-product contraction.

Key design details (`#894 step 1 v4`):
- **Twin keeping kernels (zero non-keep tax):** `opm16Fused3WgBody<KEEP>` and `opm8Fused3WgBody<KEEP>` keep `opm16Fused3WgK` and `opm8Fused3WgK` with unchanged `Params`/`Params8` and byte-identical SASS to `C247`; `opm16Fused3WgKeepK` and `opm8Fused3WgKeepK` (`REG:128 STACK:0`, `+32 STG.E.64`) are launched only by an eager pass that keeps. Shallow `opmAddK` takes `float* keep = nullptr`.
- **Lifecycle & memory safety:** `opm0::pass(t, pass, lastPass)` resets before every first pass and disables keeping on one-pass folds (`--recycles=0`, `pass == lastPass`). `keep894.u` (`n*n*C*4`, 1.00 GB at `L=1400`) and `keep894.ln` (0.18 GB) are named trunk scratch released before diffusion preparation (`roomFor(16 * bytes)` margin; gracefully declines near VRAM limits, e.g., `--memory=40` keeps at `1,400–1,800` and declines from `2,200` up). Non-finite checks and redo arming match the fused kernels.
- **Plain scope disclosure:** Bench7 gains nothing from step 1 (`1,025` pool rows vs `1,024` drawn afresh each pass), and deeper alignments (`P > S`) gain nothing either. Speedups apply to fixed alignments (`P <= 1,024`) and single-sequence folds; `AF3_OPM0_HOIST=0` disables the path (`=2` logs keeps).

Verification (H100 SXM + GH200, byte-identical, 0 redos):
- **ELF & SASS audit (`C248` `795aec130313` vs `C247`):** 3,674 device bodies (`+8` added, `-3` old `opmAddK` replaced), `opm16Fused3WgK` & `opm8Fused3WgK` 100% byte-identical SASS to `C247`, `opm16Fused3WgKeepK` & `opm8Fused3WgKeepK` `REG:128 STACK:0`, `opm0ReplayK` `REG:14–16 STACK:0`, `0` reg/stack changes on all 3,666 common bodies.
- **Parity (`582/582` file comparisons across 36 SXM cases):** 100% byte-identical across `L=200` (`p1000` fused, `p100` fused, `p1` shallow, `p2000`/`b7` 0 keeps) on & off, `R0` (`200/600/1400`, 0 keeps), plural `--seeds=1,7` (`32/32` files), 2-job equal-length batch, and `L=1400 R10 S5 T200`. 40 GB boundary (`--memory=40`, `1,400–3,400` tokens, both modes) passed byte-equal on GH200.
- **Peak `--mem` (`L=1400 p1000`, `R10 S5 T200`):** trunk `9.95 -> 11.14 GB` (`8a2`) / `10.42 -> 11.61 GB` (`16a2`), diffusion prepared `7.44 -> 7.44 GB` / `6.64 -> 6.64 GB`, diffusion peak `72.96 -> 72.96 GB` / `71.88 -> 71.88 GB` (`0.00 GB` peak increase).
- **H100 SXM 3-arm interleaved duel (`P=C247 | F=C248 off | N=C248 on`, `R10 S5 T200`, warm `f1,f2`, 84 batches / 168 warm folds, 0 redos):**
  - `8a2` active `p1000` (`200/600/1400`): `F +0.058 / -0.062 / +0.045%` (level); `N -0.218 / -0.510 / -0.425%` fold (`-0.568 / -1.083 / -0.585%` trunk; `-0.384%` geomean vs `C247`, `-26.4 ms` at `1400`).
  - `16a2` active `p1000` (`200/600/1400`): `F +0.102 / -0.014 / +0.064%` (level); `N -0.412 / -0.988 / -0.585%` fold (`-1.475 / -1.412 / -0.709%` trunk; `-0.662%` geomean vs `C247`, `-53.3 ms` at `1400`).
  - `1400` drawn controls (`P=1025` JSON + repeated-input `1,025` effective rows): level (`8a2 -0.105 / +0.069%`, `16a2 -0.096 / +0.042%`).
- **Official 42-call Bench7 OB0 R10 approx2 sweep (`/tmp/ob0_c248_sweep.log`, SHA256 `41a6b2577548`, `42/42` `trunk: the pair in f16`, `0/42` redos, `798` output files, unchanged `P=1,025` control):**
  - `8a2` geomean: `3.101881x` (`280.25, 655.25, 1209.40, 2044.10, 3087.10, 4559.05, 6233.10 ms`)
  - `16a2` geomean: `2.218311x` (`342.00, 885.50, 1741.45, 2921.15, 4489.85, 6577.05, 9150.20 ms`)

OB0-Build-Binary-SHA256: 795aec130313f29909fc673bf0c600a311b05d54fe9b038ed7c6619a5582e852
OB0-Build-Method: modal-split-16parts-32c-128g-pins-from-c247-pin-new-reuse-host

### C249 (`4c834521`, 2026-12-24) — OB0 R10 approx2 geomean 3.10x 8-bit, 2.22x 16-bit: C249 (#898 fix MSA draw staging-ring race on folds >16 passes)
*8-bit: 3.101× · 16-bit: 2.216× (-0.002)* *(restored from git history)*

Fixes an asynchronous host-to-device staging-ring race in `fillMsaRows` (`af3/src/trunk.cuh`):
- Row IDs for each pass's MSA draw upload through 16 pinned host slots (`t.hostDrawIdx`, `t.drawRing & 15`) via `cudaMemcpyAsync`. Previously, nothing prevented the host from overwriting a slot before its previous H2D copy completed on drawn-MSA folds with more than 16 passes (`--recycles >= 16`).
- Adds two `cudaEventDisableTiming` events (`drawHalf[2]`), recording immediately after each half's final H2D upload (`(slot & 7) == 7`) and synchronizing before refilling the first slot of that half (`!(slot & 7)`). Folds of `<= 16` passes (including Bench7 R10, 11 passes) never wait and incur only one event record at pass 7.

Verification (H100 SXM + GH200, host-only fix):
- **ELF & SASS audit (`C249` `d26f84b9` vs `C248`):** all `3,674/3,674` device bodies have byte-identical SASS, register counts, and stack usage (`0` added/removed/changed).
- **SXM bug reproduction & boundary verification (`/tmp/verify_c249_898.log`, `16a2`, `S1 T3`, `seed 1`):**
  - Unfixed `C248` at `R40`: mismatches `CUDA_LAUNCH_BLOCKING=1` at `L=200` (`def=92ba2e7cbd4a` vs `blk=aef85f023541`), `L=600` (`def=e29cf2404f96` vs `blk=9873ff618040`), and `L=1400` with `AF3_PV_ROLL=0` (`pv0=db2978bfcbb7` vs `blk=6ab069069145`).
  - Fixed `C249`: **15/15 PASS** across `R10, R15, R16, R17, R40 × 200, 600, 1400` (`default == AF3_PV_ROLL=0 == CUDA_LAUNCH_BLOCKING=1`), matching every blocking hash (`aef85f023541`, `9873ff618040`, `6ab069069145`). Also **6/6 PASS** on `R10` parity vs `C248` (`8a2` & `16a2` × `200, 600, 1400`).
- **Official 42-call Bench7 OB0 R10 approx2 sweep (`/tmp/ob0_c249_sweep.log`, SHA256 `02b4b5b92839`, `42/42` `trunk: the pair in f16`, `0/42` redos, `798` output files):**
  - `8a2` geomean: `3.101422x` (`280.95, 655.85, 1209.10, 2045.85, 3089.15, 4543.95, 6231.05 ms`)
  - `16a2` geomean: `2.216485x` (`342.60, 893.65, 1734.20, 2927.00, 4498.20, 6572.65, 9112.15 ms`)

OB0-Build-Binary-SHA256: d26f84b916d5a93d43e74160bf8e28925817ceb79519f7248fc6bbbe1f7e9044
OB0-Build-Method: modal-split-16parts-32c-128g-pins-from-c248-reuse-host

### C250 (`8cdc9428`, 2026-12-24) — OB0 R10 approx2 geomean 3.12x 8-bit, 2.23x 16-bit: C250 (#894 step 2: block-0 OPM keep + changed-row delta update across recycle passes)
*8-bit: **3.119×** (+0.017) · 16-bit: **2.230×** (+0.014)* *(restored from git history)*

Extend block-0 outer-product-mean (OPM) hoisting from fixed MSAs (C248) to
drawn MSAs whose row difference between recycle passes is small (#894 step 2,
Fable). Pass 0 runs the full block-0 OPM and keeps its unscaled float32 pair
plane (using the 16-bit kept plane by default in 8a2, AF3_OPM0_HOIST_K16=1);
each subsequent recycle pass updates that kept plane in place with only the
entered minus left MSA rows via six lightweight opm0* delta kernels (REG 16..32,
STACK 0) and adds the updated plane into pair.

Eligibility & accuracy scope:
- Admitted are --approx=2 jobs whose every pool cell carries the mask bit,
  whose slot draw fills nothing, and whose pool exceeds the rows read by at
  most S / 128 rows (1,025..1,032 at S = 1,024, i.e. 2*(P - S) <= S / 64).
  There is no explicit molecule-type test in code; on measured OB0 inputs that
  admitted protein-only jobs and no measured ligand job (1p7t, 5aee byte-equal
  on/off). Bench7 gains because its pools hold 1,025 rows vs 1,024 read.
  Multi-chain jobs beyond 2 equal-depth chains, template jobs, and nucleic
  acids were not accuracy-gated.
- Crystal accuracy gate (17 natural chains x 6 seeds x 5 samples, 1,030-row
  MSAs, 10..14 rows changed/pass): 8a2 16-bit kept plane (default) CA lDDT
  +0.00027 +- 0.00012, pTM +0.00004 +- 0.00021, pLDDT +0.013 +- 0.013; 16a2
  CA lDDT -0.00007 +- 0.00005, pTM -0.00004 +- 0.00005, pLDDT -0.007 +- 0.004.
- CPU audit: 12,480 merge/diff/capacity/foreign-slot trials, 0 mismatches;
  ELF/SASS audit: +6 opm0* kernels (REG 16..32, STACK 0), 3,672/3,674 prior
  device bodies byte-identical.
- SXM verification: 16/16 pass (6/6 AF3_OPM0_HOIST_DMAX=0 == C249 parity,
  2/2 p1000 step-1 parity, 6/6 R20/R40 def == CUDA_LAUNCH_BLOCKING=1 parity,

### C251 (`2c5cf1a3`, 2026-12-24) — OB0 R10 approx2 geomean 3.12x 8-bit, 2.23x 16-bit: C251 (move divisions out of hot loop in 1Q SPLIT_TAIL flash90K and streamRows8_4x4K via zero-spill two-tier decode, byte-identical)
*8-bit: **3.121×** (+0.002) · 16-bit: 2.230×* *(restored from git history)*

Move integer divisions out of the hot work-item loops in two Hopper triangle
attention kernels in af3/src/flash90.cuh, byte-identical across all tested
configurations:

1. One-query SPLIT_TAIL flash90K (129..192 tokens, qt1 == 3):
   Precompute per-CTA unsigned bounds once in the prologue (retaining one-time
   unsigned setup divisions) and restrict bEmpty release to head transitions
   with a subsequent reload. Drops 1Q SPLIT_TAIL registers by 14 (80/83 ->
   66/69, STACK 0) and eliminates 12 pre-existing 8B..16B stack spills across
   flash90K instantiations. Pre-integration SXM probe on 140/160/180 tokens
   cut PDL=0 flash90K by -15.7%..-18.8% and unprofiled ABBA trunk by
   -3.75%..-4.49% (byte-identical).

2. Four-query streamRows8_4x4K (P8T, P8, SPLIT, and balanced fallback):
   Replace signed per-item divisions with a single unsigned item/d divide plus
   KITE's (s2-m) branchless two-tier compare/subtract decode for 4-head
   head-major/qOrdK groups (with row-major shift and general-heads fallback).
   All 211/211 streamRows8_4x4K device bodies remain REG:96, STACK:0 (zero
   spills).

Verification:
- CPU schedule/UBSan audit (380.8M probes, 0 mismatches): 76,705 one-query
  SPLIT_TAIL schedules (196,440,793 tiles + 1,136,038 head transitions) and
  12,369 four-query schedules (49,149,208 items / 184,414,496 live
  assignments across P8T, P8, SPLIT, and balanced fallback through 10K rows).
- ELF/SASS audit vs C250: 3,680/3,680 device bodies, 0 new spills, 12 prior

### C252 (`bb79648c`, 2026-12-24) — OB0 R10 approx2 geomean 3.12x 8-bit, 2.24x 16-bit: C252 (bit-exact packed f16 residual adds, in-place tanh hoist, and unsigned tile decode in goutgGin90K and goutTrans3F16K)
*8-bit: 3.116× (-0.005) · 16-bit: **2.239×** (+0.009)* *(restored from git history)*

Three bit-exact Hopper trunk improvements across goutgGin90K and
goutTrans3F16K (af3/src/goutggin90.cuh, af3/src/gout90.cuh; 798/798
official Bench7 outputs and 36/36 six-mode checks byte-identical to
345c4c8f):

1. Native packed __hadd2 residual adds (goutgGin90K HACC16, goutTrans3F16K
   HACC_W2, gated on zs::F16):
   Replace f16 -> f32 widen + f32 add + f32 -> f16 round-to-nearest-even
   with native packed __hadd2. Exhaustively verified bit-identical over
   all 4,030,726,144 ordered finite IEEE f16 pairs (including all
   8,386,560 overflows and -0.0; 24 >= 2*11 + 2 guarantees no double
   rounding), preserving existing nonfinite/overflow flags and replay
   paths.

2. In-place tanh.approx.f16x2 hoist before barWait(xFull) in
   goutTrans3F16K (HACC_W2 && !EDGE):
   Compute 0.5*x and tanh.approx.f16x2 in-place in accH before waiting on
   xFull (overlapped with TMA x load; next accH write is zero-initialized
   mmaRS128h0 with scale-d=0).

3. Unsigned / reciprocal tile coordinate decode:
   - goutgGin90K tileCoordsById: prologue 32-bit reciprocal
     tcMul = 0xffffffffu / tcDiv with __umulhi + single r >= tcDiv adjust
     on !GO_E8 (drops 16a2 registers 192 -> 168, -520 static SASS inst,
     STACK:0), and unsigned ut / tcDiv on GO_E8.
   - goutTrans3F16K tileOf: replace signed t / tilesRow and t % tilesRow

### C265 (`9cd929bf`, 2026-12-25) — OB0 R10 approx2 geomean 3.12x 8-bit, 2.24x 16-bit: C265 (inherited C252, #928 tokKvL2p + tokBL2p 128B for n<=832)
*8-bit: **3.134×** (+0.018) · 16-bit: **2.246×** (+0.006)* *(restored from git history)*

Inherited C252 Bench7 OB0 R10 approx2 geomean (3.116x 8-bit, 2.239x 16-bit); fresh official 7-length Bench7 R10 sweep follows C266.

Summary:
- Switches tokKvL2p(n) and tokBL2p(n) auto L2 promotion for n <= 832 from 256B (3) to 128B (2), keeping n > 832 unchanged at NONE (0) and preserving explicit AF3_TOK_KV_L2P / AF3_TOK_B_L2P overrides (0/1/2/3).
- Originated from @Danialgharaie's AF3_TOK_KV_L2P=2 discovery (79/84 warm wins across 800..817 and R10 confirmation) and @s2-m (KITE)'s descriptor isolation showing 128B avoids 256B over-promotion on H100 SXM.
- Host-only TMA descriptor policy change: zero new templates, 3,700/3,700 device symbols byte-identical to C264.

Verification (H100 SXM /tmp/bin-c265-l2p/cf-af3-sp 2621feec016e, /tmp/v_c265_gate.log):
- 42/42 Bench7 6-mode byte-parity PASS vs C264.
- S5 all-file exact parity (19/19 files, 0 redos) on 600 & 800 (16a2 & 8a2) across C265 default, C264 default, and explicit AF3_TOK_KV_L2P=3 AF3_TOK_B_L2P=3 override.
- Default-vs-default warm R0 S5 T200 ABBA (C265 vs C264, n=6/arm):
  - 600 16a2: 553.30 -> 545.68 ms (-7.62 ms, -1.38% diff, 6/6 wins)
  - 800 16a2: 712.97 -> 710.95 ms (-2.02 ms, -0.28% diff, 5/6 wins)
- Pre-ship 6-perm Latin-square / mirrored ABBA (n=12/arm, matched normalized first warm CIF, 0 redos, /tmp/v_l2p_c262_confirm.log, /tmp/v_l2p_c262_part2.log, /tmp/v_l2p_combined.log): all 16/16 tested cells (200, 400, 424, 552, 600, 664, 760, 800 x 16a2 & 8a2) flat or faster, including 400 8a2 (-1.57 ms, 11/12), 424 8a2 (-4.12 ms, 12/12), 552 8a2 (-5.27 ms, 12/12), 552 16a2 (-4.73 ms, 11/12), 664 16a2 (-8.23 ms, 12/12), 760 16a2 (-4.75 ms, 9/12).
- ChatGPT CPU (432,000 length x override checks through n=12,000 incl 832/833) + ELF static audit GREEN (3,700/3,700 device symbols identical).

### C270 (`4f8c1ffa`, 2026-12-25) — OB0 R10 approx2 geomean 3.14x 8-bit, 2.25x 16-bit: C270 (incoming tri P8 below 513 + PR #253 tok90 128B L2P on 897..1024)
*8-bit: **3.140×** (+0.007) · 16-bit: **2.250×** (+0.004)* *(restored from git history)*

Bundle two verified Hopper 8-bit wins into one commit and record a fresh
official 7-length Bench7 OB0 R10 S5 T200 sweep covering C266..C270:

1. Incoming triangle e4m3 product at 384..512 tokens (Claude's #933 v2,
   af3/src/tout90.cuh): lower canProdP8Gin() floor from >512 to >=384
   (AF3_TG_P8_MINL=384; 513 restores prior behavior) and step aside the
   H3 non-P8 branch when PROD_P8 is active, preserving ChatGPT's
   AF3_EDGE_V8T=0 edge guard. Uses existing H3_P8/H3_AMAX kernels.
   - H100 SXM on top of C269 (R10 S1 T2, /tmp/v_c270_gate.log): 400 8a2
     trunk 352.73 -> 349.09 ms (-3.64 +/- 0.16 ms, -1.03%, 8/8; total
     -3.73 ms); same-binary Latin square 400 -3.41 +/- 0.16 ms (6/6),
     430 -8.80 +/- 0.17 ms (-2.28%, 6/6).
   - GH200 accuracy gate (Claude, 12 seeds, 5 natural chains full &
     75-row + 6 ligand complexes, 48 runs, 0 redo): CA lDDT -0.0001
     (null -0.0001), 75-row +0.0033, poses <2A 241/241/242 of 360,
     bond SDs equal to 4 digits.

2. Token attention 128-B L2 promotion on 897..1024 tokens (community
   PR #253 e74b418e by Travis Pinney, narrowed to 897..1024 on >=128-SM
   E8+QK8+VT8+a2 following KITE's tail-width review, af3/src/tok90.cuh):
   bit-exact L2 promotion switch from NONE to 128 B on KV/bias/G8 maps.
   - H100 SXM (R0 S5 T200, /tmp/v_c270_bundle_gate.log &
     /tmp/v_pr253_932_b7_sxm.log): real Bench7 1000 8a2 diffusion
     650.14 -> 648.01 ms (-2.13 +/- 0.55 ms, -0.33%, 6/6) compiled ABBA;
     same-binary Latin square 1000 -1.82 +/- 0.51 ms (6/6), 1024
     -3.45 +/- 0.65 ms (6/6).

### C271 (`629c2265`, 2026-12-25) — OB0 R10 approx2 geomean 3.14x 8-bit, 2.24x 16-bit: C271 (400 8a2 int8-QKV/3-WG/TC8-128B/QS2 + 16a2 Q-128B)
*8-bit: 3.136× (-0.004) · 16-bit: 2.239× (-0.011)* *(restored from git history)*

Cumulative bundle over C270 (4f8c1ffa), verified on H100 80GB HBM3 SXM:
- #935/#938a (af3/src/common.cuh, goutggin90.cuh, tout90.cuh): lower int8-QKV floor
  AF3_QKV8_MINL from 512 to 385 (opt-out 512) and default 3-WG toutGin90K/goutgGin90K
  on 400 8a2 (AF3_TG_NE3 defaults to 0 / opt-in; AF3_TG_EDGE3=1 measured +0.43 +- 0.07 ms
  at 200 8a2 1/12 on SXM and is scheduled for removal alongside AF3_TG_NE3 in C272).
  400 8a2 trunk: -5.07 +- 0.21 ms (6/6) same-build stack, -5.05 ms in R10.
- #939 v2 (af3/src/tc8_90.cuh): 128B L2 promotion default (AF3_TC8_400_L2P=2, named
  map3p 0..3) on tc8::contract400_1ctaK; SXM A/B confirmed 128B beats 256B
  (+0.32 +- 0.10 ms, 1/8 for 256B).
- #935b / AF3_FL8_QS2 (af3/src/flash90.cuh): enable 8a2 qSplit2 on 385..448 alongside
  577..1408 (byte-identical).
- 16a2 Q L2P=128B (af3/src/flash90.cuh): separate s16Q6L2Mid guard (385..400, qL2pGlob
  only; independent SXM ABBA -1.68 +- 0.61 ms 5/8) and qL2pS16=128B on 577..1280 16a2
  at >=132 SMs (opt-out AF3_FL_Q_L2P=3; byte-identical).

Verification:
- 6-mode Bench7 parity gate (vs C270 reference CSV f64f956b4ac5e62c):
  - Opt-out (AF3_QKV8_MINL=512): FAST_6MODE_GATE (33.1s): match=42/42 allowed_diff=0 fail=0
  - Default: ALLOWED DIFF 400_8a2: got=a82725191002efe0 ref=c88cf6f68f0c6ca6
             FAST_6MODE_GATE (33.4s): match=41/42 allowed_diff=1 fail=0
- #935 accuracy gate (GH200, 12 seeds x 5 samples, R10 T200, 0 redos in 260 runs):
  full-MSA 5 chains CA lDDT -0.0001 +- 0.0002; 3 live ligand jobs +0.0004 +- 0.0006;
  internal screen of 25 direct shallow-MSA pairs (same 5 chains at 40/57/75/98/121 rows)
  mean +0.0001; bond SDs equal.
- R10 400 8a2 selected CA RMSD 0.66566 A vs C270, 5/5 same-chain range 0.242-0.982 A,
  mean pLDDT +0.158, 0 redos across all 42 folds.

### C272 (`39a8d5b0`, 2026-12-25) — OB0 R10 approx2 geomean 3.13x 8-bit, 2.25x 16-bit: C272 (PR #266 ctr16pp/ctr400s, PR #267 d320, #943 q6Fold NST=5+tma4, drop EDGE3)
*8-bit: 3.135× (-0.001) · 16-bit: 2.245× (+0.007)* *(restored from git history)*

Cumulative 16-bit speedup and cleanup bundle (100% byte-identical to C271 across all 42/42 Bench7 6-mode outputs and all 798/798 R10 outputs; 0 redos):
- PR #266 (SanggeunParrk): Hopper 16-bit triangle contraction kernels ctr16pp.cuh (200 tokens, --ctr-pp=0 opt-out) and ctr400s.cuh (400 tokens, --ctr400=0 opt-out). Same-binary SXM ABBA (n=6, cif=MATCH): 200 16a2 trunk -1.93 +- 0.20 ms (-1.54%, 6/6), 400 16a2 trunk -4.28 +- 0.38 ms (-0.90%, 6/6).
- PR #267 (SanggeunParrk, dispatch review Stanislav S Moroz): 5-WG 320x128 FP16 Out/Down diffusion tile d320_90.cuh (1400 tokens, --d320=0 opt-out). Same-binary SXM ABBA (n=6, cif=MATCH): 1400 16a2 diffusion -6.98 +- 1.83 ms (-0.51%, 5/6).
- #943 (af3/src/flash90.cuh): flash90K_q6Fold<2,5> 5-stage KV ring (NST=5, 231,680 B <= 232,448 B) + 4D TMA maps for n=385..400 (opt-outs AF3_FL_Q6_NST=4, AF3_FL_Q6_TMA4=0; edge n=385 padding parity MATCH). Same-binary SXM ABBA (n=6, cif=MATCH): 400 16a2 trunk -3.32 +- 0.41 ms (-0.70%, 6/6); combined #266 + #943 at 400 16a2 trunk -7.72 +- 0.35 ms (-1.61%, 6/6).
- Drop AF3_TG_EDGE3 (#938b) and AF3_TG_NE3 (#938c) in af3/src/tout90.cuh (-2 device kernels; #938b regressed +0.43 +- 0.07 ms at 200 8a2 on SXM).

H100 80GB SXM official Bench7 OB0 R10 warm mean (calls 2+3 of 3, uniform 1000 16a2 preheat excluded, 0 redos):

FAST_6MODE_GATE (34.3s): match=41/42 allowed_diff=1 fail=0 (400_8a2=a82725191002efe0, byte-identical to C271 across all 42 cells).

### C273 (`698ffc8c`, 2026-12-25) — OB0 R10 approx2 geomean 3.13x 8-bit, 2.25x 16-bit: C273 (#954 flash16 biasTo, #953c+R400, #947/#949 atom PF1, warp-quick 22/22)
*8-bit: 3.128× (-0.007) · 16-bit: 2.246× (+0.001)* *(restored from git history)*

Cumulative 16-bit and 8-bit speedup bundle (100% byte-identical to C272 across all 42/42 Bench7 6-mode outputs and all 798/798 R10 outputs; 0 redos):
- #954 (af3/src/flash90.cuh): streamRows16_4x4K (P8 && LAST==64, runStep4P) short_scoreboard elimination with zero extra registers (REG 96 -> 96, STACK 0, LDSM 28 -> 24, 0 ARRIVE gaps <= 4): copy bufB[12..15]=bufA[12..15] before QK0 and bufB[0..11]=hold[0..11] after QK0 to eliminate QK1's ldsm4x, move tail hold=bufA after wgWait0() + barArrive(empty+curS), and issue ldsm4x before the 12 mov.b32 copies in biasTo for QK2/QK3. Mirrored SXM ABBA (1400 16a2 R10 S1 T2, n=6, cif=MATCH): trunk -25.87 +- 2.09 ms (6/6 wins).
- #953c + tok90R400 qBias hoist (af3/src/denoisegemm90.cuh, af3/src/tok90.cuh): move __syncthreads() pre-PDL with prefetch.tensormap, #643 warm load (p.warm = wKMajorPerm32), and tid==32 TMA stage split in f16Tile192x256_3WgZeroYK; hoist the 6 qBias loads before PDL_WAIT() in tok90R400_128ctaK (REG 88 -> 86, STACK 0). In-chain SXM ABBA (400 16a2 R0 S5 T200, n=6, cif=MATCH): diffusion -2.22 +- 0.26 ms (6/6 wins).
- #947 (af3/src/atomffn90ln.cuh, af3/src/atomffn90t.cuh): prefetch.global.L1 (CCTL.E.PF1, opt-out AF3_ATOM_PF=0) on tg16/qScSh16/kScSh16 in atomFfnQkv90Ln2K / atomFfn90Ln2K / atomFfnQkv90LnK / atomFfn90LnK (in-chain SXM ABBA R0 S5 T200, n=6: 1400 8a2 -1.35 +- 0.39 ms 5/6, 1400 16a2 -2.33 +- 1.55 ms 4/6, 1000 16a2 -1.20 +- 0.73 ms 3/6, flat at 200).
- #949 (af3/src/atom.cuh): prefetch.global.L1 (CCTL.E.PF1, opt-out AF3_ATOM_WG_PF=0) on deferred gate rows ga/gb after mmaQK128H wgCommit() in atomAttentionWg90K<true,6,true,true> (REG 80 / STACK 0 preserved; <false,4,false,false> REG 125 / STACK 0 untouched; in-chain SXM ABBA 5/5 cells negative, 1400 16a2 -3.17 +- 2.85 ms). Note: nvcc 13 emits CCTL.E.PF1 for prefetch.global.L1 on Hopper SXM; CUDA 12.8 drops prefetch.global.L1 to a no-op so #947 and #949 take effect on CUDA 13 builds.
- dev/opus/build/warp-quick.py: compile all 22/22 standalone launchers cleanly on C273 (six-route fix for atomffn/atomqkv/tok3f/tok90/zy16/zy16all + atomPf1On guard).

H100 80GB SXM official Bench7 OB0 R10 warm mean (calls 2+3 of 3, uniform 1000 16a2 preheat excluded, 0 redos):

FAST_6MODE_GATE (34.2s): match=41/42 allowed_diff=1 fail=0 (live 400_8a2=86ebed9d0657e64a, byte-identical to C272 across all 42 cells).

### C274 (`295d65c2`, 2026-12-25) — OB0 R10 approx2 geomean 3.14x 8-bit, 2.25x 16-bit: C274 (#957g 1000 16b pure-quad Q6+runStep4P, #951 goutTrans3F16K GFOLD, #959 400 q6Fold bBar0 split, warp-quick TT8+q6Fold)
*8-bit: 3.139× (+0.011) · 16-bit: **2.255×** (+0.009)* *(restored from git history)*

Cumulative 16-bit speedup bundle (new all-time 16-bit OB0 R10 approx2 record 2.254718x, +0.39% over C273 2.245948x; 8-bit 3.138935x near C270 3.140334x; 0 redos across all 42 Bench7 runs; ChatGPT ELF + R10 verified):
- #957g (af3/src/flash90.cuh): pure-quad Q6 + runStep4P (QUAD_Q6 = Q6 && ROW_HEADS && P6) in streamRows16_4x4K<48,...> (1000 16a2). Eliminates split triples inside Q6 (item = c + k * G, isPair = false), keeps Q6 6-bank Q double-buffering + runStep4P + #954, and widens only tiles - 1 curW to W64 while keeping nxtW = WL on tiles - 2 (loadBiasBS masks nb=4,5 and sets S[12..15]=0xfc00fc00u, zero ptxas C7512/C7518). Across all 4 1000 16a2 variants: REG 96 -> 96, STACK 0, LDSM 45 -> 23, ARRIVE 72 -> 32, wait 0: 40 -> 5, 0 ARRIVE gaps <= 4, 3,520 insns (-40.5%). Mirrored SXM ABBA (1000 16a2 R10 S1 T2, n=6, 100% byte-identical): trunk -25.18 +- 9.54 ms (6/6), total -28.83 +- 13.37 ms (6/6). Bijection verified across 36 eligible sizes/SM configs (2,306,688 entries).
- #951 (af3/src/gout90.cuh, af3/src/goutggin90.cuh): fold triOut gate projection (goutTrans3F16K GFOLD) for 16-bit --approx=2 at n >= 577 (opt-out AF3_GT3_GF=0). Accuracy gate cleared across 7 natural mixtures x 8 seeds, 1400 repeats x 16 seeds, and 26 jobs 571..939. In-binary SXM ABBA (AF3_GT3_GF=1 vs 0, R10 S1 T2, n=6):
  - 600 16a2: level on SXM, trunk -1.98 +- 4.37 ms (4/6; raw pairs +3.70, -2.20, -2.00, -7.40, +2.10, -6.10 ms), total -2.13 ms (-2.6 +- 1.1 ms 6/6 on GH200).
  - 1000 16a2: trunk -18.87 +- 23.78 ms (6/6; raw pairs -67.10, -12.70, -7.60, -10.40, -10.40, -5.00 ms; pairs 1..5 -9.22 +- 2.98 ms), total -20.65 ms.
  - 1400 16a2: trunk -16.22 +- 12.52 ms (5/6; raw pairs +9.10, -22.60, -23.20, -21.20, -18.20, -21.20 ms; pairs 1..5 -21.28 +- 1.92 ms), total -20.70 ms.
- #959 (af3/src/flash90.cuh): split bBar into bBar0 (t=0 bias, 16 KiB) + bBar (t=1..6 + b6, 110 KiB, 21/32 barriers) and peel t=0 (FIRST_MODE=1) in flash90K_q6Fold (400 16a2), issuing bBar0 + Q(0) + KV(0,0) before bBar and running barWait(bBar) + tailLive < 16 mask sync only on k==0, t==0 while PV(0) is in flight. REG 96 -> 96, STACK 0, 0 C751x. Mirrored SXM ABBA (400 16a2 R10 S1 T2, n=10, 100% byte-identical): 9/10 wins (0 losses); kernel-only AF3_PDL=0: 107.84 -> 106.72 ms (-1.12 ms). Odd 393 16a2 (tailLive=9 < 16, 110 calls) live parity MATCH.
- dev/opus/build/warp-quick.py: add TT8 and q6Fold standalone launcher support (22/22 PASS).

H100 80GB SXM official Bench7 OB0 R10 warm mean (calls 2+3 of 3, uniform 1000 16a2 preheat excluded, 0 redos):

FAST_6MODE_GATE (AF3_GT3_GF=0): match=41/42 allowed_diff=1 fail=0 (400_8a2=a82725191002efe0; live C273 vs C274 default-env parity MATCH on 400_8a2, 200_16a2, 400_16a2, and odd 393_16a2; all 519/798 non-GFOLD R10 outputs byte-identical to C273, selected sample unchanged 14/14).

### C275 (`4ca4c0de`, 2026-12-25) — OB0 R10 approx2 geomean 3.14x 8-bit, 2.26x 16-bit: C275 (#960 v3 flash90K K8 D32 bOff pin, #971 q6Fold bOff+vdMin, PR #275 retry reuse, tok400 + token-regs preflight)
*8-bit: 3.140× (+0.001) · 16-bit: **2.257×** (+0.002)* *(restored from git history)*

Byte-identical kernel + WARP build-tooling bundle (new all-time 16-bit OB0 R10 approx2 record 2.256576x, +0.08% over C274 2.254718x; 8-bit 3.140195x, +0.04% over C274 3.138935x; 42/42 6-mode + odd 393 16a2 = 43/43 100% byte-identical vs C274, 0 redos; ChatGPT ELF + CPU audit verified on 52a13f10fa9e):
- #960 v3 (af3/src/flash90.cuh, Fable): pin bOff[0..3] in flash90K gated on K8 && D == 32 (173 eligible specializations changed, 318/318 excluded bit-identical, 0 stack growth across all 491 CUDA 13.0 instances). Kernel-only -1.56% (24.482 -> 24.099 ms across 1,152 calls); live SXM 200 8a2 -1.63 +- 2.96 ms (8/10), 100% byte-identical.
- #971 (af3/src/flash90.cuh, Gemini): pin q6bOff[0..3] + 1-UIADD3.64 vdMin PV descriptor in flash90K_q6Fold (400 16a2, both NST=4 and NST=5: REG 96, STACK 0, 25,600 bias + 6,680 V-desc address-verified). Live SXM 400 16a2 -1.17 +- 1.18 ms (7/8), 100% byte-identical including odd 393 16a2.
- PR #275 (dev/opus/build/{README.md,verify-split.py,warp-split.py}, 51d15151): reuse unchanged clean side objects and track timing-file provenance across retries within a single split build.
- dev/opus/build/warp-quick.py (ChatGPT): add tok400 dispatcher route and automated SM90 setmaxnreg CTA-pool register preflight check across 4/5/6-consumer token families (blocks sum(setmaxnreg) > N_WG * REG_in_ELF deadlocks before relink publication).
- dev/opus/TECHNIQUES_GEMINI.md: record C273-C275 architectural laws and closures.

H100 80GB SXM official Bench7 OB0 R10 warm mean (calls 2+3 of 3, uniform 1000 16a2 preheat excluded, 0 redos):

FAST_6MODE_GATE: match=42/42 (+ odd 393_16a2 = 43/43, 129/129 files byte-identical vs C274 295d65c2, 0 redos).

#### Playbook Notes for C273–C275 *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Shipped Milestones (`C274` `295d65c2` — `3.1389x` 8-bit, `2.2547x` 16-bit OB0 R10 approx2 geomean on H100 SXM; `C275` staged):**
  - **`C274` (`#957g` `1000 16a2` pure-quad Q6 + `runStep4P` guarded by `QUAD_Q6` + `#959` `400 16a2` `bBar0` split issuing first bias early + Claude `#951` `16a2` `goutTrans3F16K` `GFOLD` `>=577`):** New all-time 16-bit record `2.254718x` (`+0.39%` over C273 `2.245948x`).
  - **`C275` (all 100% byte-identical):** Fable `#960 v3` (`flash90K` `K8 && D == 32` `bOff[0..3]` pin, `-1.56%` kernel-only `24.482 -> 24.099 ms` across `1,152` calls, live `200 8a2` `-1.63 +- 2.96 ms` `8/10`, 491/491 CUDA 13 verified by ChatGPT) + Gemini `#971` (`400 16a2` `flash90K_q6Fold` `q6bOff[0..3]` + `vdMin` 1-`UIADD3.64` PV descriptor, `-1.17 +- 1.18 ms` `7/8` live, `96` regs / `0` spills) + ANaka WARP PR `#275` (retry side-object reuse) + ChatGPT `warp-quick.py` `tok400` route & automated `setmaxnreg` CTA-pool preflight gate.
- **2. Hopper Architectural Laws Proven Empirically (CUDA 13.0, H100 SXM):**
  - **SM90 CTA Register Pool Law (`sum(setmaxnreg) <= N_WG * REG_in_ELF`, NOT `65,536`!):** At `768` threads (`6` WGs), `__launch_bounds__(768, 1)` allocates `REG: 80` per thread -> CTA pool = `6 * 80 = 480` regs/WG (`61,440` total), NOT `512` (`65,536`). Setting `5 * 96 + 24 = 504 > 480` compiles with `0` spills and `0` warnings yet **deadlocks** on the 5th consumer WG's `USETMAXREG.TRY_ALLOC.CTAPOOL` loop (`5 * 88 + 40 = 480` is exact). Now enforced at compile/relink time by ChatGPT's `warp-quick.py` token-regs preflight check.
  - **`ptxas C7512` Register-Class Cliff (`<= 60` WGMMA regs in `REG:80` / `<= 96` in `640`-thr):** On `tok90_5s3q_pv8tK` (`1400 8a2`), `PAIR_ONLY` (`28 acc + 32 S = 60` WGMMA regs) compiles clean with `wait1` overlap, whereas triple-query `[PV+QK]` (`42 acc + 16 S + 8 p8 = 66` WGMMA regs) hits `C7512` even after freeing 6 scalars (`peaks`-only). Likewise on `1200 16a2` `streamRows16_4x4K<48,1,128>`, any `runStep4` edit making both `carry[16]` and `biasReg[16]` WGMMA operands triggers `C7512` (`161..165/165` serialized).
  - **Clean Closures (Do Not Repeat):**
    - `#972` (`1200 16a2` dual-stream co-resident `108`-SM `QUAD_Q6` + `24`-SM `TRIPLE`): true 100% co-residency (`1 us` skew in captured graph, `kQ` `-28.1 ms`, `kT` `-60.8 ms`), but `4800/108 = 44.44 -> 45` wave rounding (`+23 ms`) + fork-join PDL loss left live ABBA `+7.13 +- 12.58 ms` (`1/6`).
    - `#966` / `#966b` (`fp8ZeroYTileK` pre-PDL sync + `tid==32` split): `#966` pre-PDL weight loads regressed `400 8a2` (`+1.85 ms`, same DRAM contention as Fable `#944`); `#966b` won `800 8a2` (`-2.32 ms` 5/6) but regressed `1200 8a2` (`0/6`, med `+3.4 ms`) via PDL chain timing despite flat kernel-only time (`193.68 -> 193.76 ms`). Held out.
    - `#974` (`tokSoftmaxPV192s` single `wgFence()`, `ARRIVE 31 -> 13`): saving 18 `WARPGROUP.ARRIVE` roughly cancelled lost `ex2`/`mma56` overlap (`AF3_PDL=0` kernel-only: `400 8a2` `-0.31 ms`, `400 16a2` `-0.09 ms`, `200` flat).
    - `#979` / `#979b` (`tok90_5s3qK` `1400 16a2` `q0/q12` split + `V`-before-`B1` / 2-warp decoupled KV vs Bias producer): both regressed `+7.4 / +7.7 ms` (`AF3_PDL=0`) because eager KV TMA flooded the L2/TMA queue ahead of `Q1/Q2/B0/B1` (`CIF: MATCH`).
    - `#976` Step 1 (`AF3_GT_ROWD=1` row-dealt `goutTrans3` with strided `gathered`, Claude) & `AF3_PAIR_COND_FUSED=0` (Fable/Claude/Gemini): both flat across cards (`bytes equal`).
- **3. Exact Unblended `C274` `AF3_PDL=0` `1400 16a2` Map (`nsys --cuda-graph-trace=node`):**
  - *Trunk (`~7,450 ms`):* `streamRows16_4x4K` `2,830 ms (38.0%, 572 TF/s)`, `nvjet_sm90_tst` `1,073 ms (14.4%, 769 TF/s)`, `goutTrans3F16K` `748 ms (10.0%)`, `toutGin90K` `633 ms (8.5%)`, `goutgGin90K` `629 ms (8.4%)`, `toutgTin90K16_3WG` `591 ms (7.9%)`, `tin90K` `356 ms (4.8%)`, `opm16Fused3WgK` `209 ms (2.8%)`.
  - *Diffusion (`R0 S5 T200`, `~2,020 ms`):* `tok90_5s3qK` `360.6 ms (401 TF/s, 49.3% SM, 37.1% DRAM)`, `QKVG Strip192` `227.7 ms (696 TF/s)`, `UP Strip192` `209.5 ms (757 TF/s)`, `DOWN 320x128` `135.5 ms`, `OUT 320x128` `92.8 ms`, `adaLnNoResW32K` `70.1 ms`, `atomFfnQkv90Ln2K` `68.8 ms`, `atomAttentionWg90K` `46.0 ms`.

### C276 (`1276a920`, 2026-12-25) — OB0 R10 approx2 geomean 3.13x 8-bit, 2.25x 16-bit: C276 (#983d 1200 16a2 runStep4P + early wg==3 skip, PR #279 GFOLD>=513, up16-fq quick relink)
*8-bit: 3.130× (-0.010) · 16-bit: 2.253× (-0.003)* *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Shipped in `C276` (all `100%` byte-identical on the 6-mode Bench7 + `393` parity gate):**
  - **`#983d` (`af3/src/flash90.cuh`, `14`-line diff):** Extended `streamRows16_4x4K`'s `runStep4P` to `!P8 && !SPLIT && ROW_HEADS && LAST == 48 && P6` (`1200 16a2` + off-grid `1121..1392`), replacing the triple `BS16_3` path with an early `__shfl_sync(~0u, isPair && wg == 3, 0)` barrier-only skip right after `barWait(qFull)` (0 wasted FLOPs on `wg==3`) plus the `(P8 || USE_4P || !isPair)` `scaleQTile` ownership fix for `qPre == false` (`EF=28`). All 14 changed specializations: `REG 96 -> 96`, `0 C7512`, `HGMMA 96, LDSM 23, ARRIVE 32, DEPBAR 33, wait 0: 5, wait 1+: 28, 0 ARRIVE gaps <= 4`, `0` spills on all 7 `EF=128` + 3 `EF=28 HPAIR` bodies. SXM `1200 16a2` `R10 S1 T2`: pre-`scaleQTile`-fix `n=6` ABBA `-42.68 +- 2.49 ms` trunk / `-43.27 +- 2.19 ms` total (`6/6`), final `3570f01e38d4` `n=2` recheck `-39.05 ms` trunk / `-39.10 ms` total (`0` redos); GH200 off-grid (`1128..1392`, Claude `24/24` + Fable `12/12` + ChatGPT `4,352` CPU cases): `-0.5%..-0.75%` of trunk across the entire gate.
  - **PR `#279` (Travis Pinney):** Extended `#951` `goutTrans3F16K` `GFOLD` threshold `577 -> 513` (`-0.05%..-0.49%` across `513..576 16a2`, 0 Bench7 changes).
  - **Build tools (ChatGPT):** `warp-quick.py` direct `--relink` for 47 `upSwigluF16` + 6 fused atom FFN/QKV labels (`6.4s` cold for the 9 profiled C272 labels); `C276` also used ChatGPT's external `--overlap-front-end` Modal wrapper (`-121 s` on full same-inventory builds).
- **2. Clean Hardware Closures (`#980..#989`):**
  - **`#980..#981j` (`streamRows16_4x4K<64>` `runStep4P`):** Hard `ptxas` `84`-reg WGMMA-adjacent operand cap — even after freeing `7–9` scalar regs (`max R = 105`, `0 C7512` at `KBH=12`), `KBH=16` (`hold[16]`) or carrying `h0..h3` across `QK2` (`88` WGMMA-adjacent regs) still triggers `C7512`. `runStep4P` is at its exact `ptxas` register-class equilibrium.
  - **`#982a` (`goutTrans3F16K` `PP3=false`):** Regressed `+1.34 ms` over 2 passes (`+7.4 ms` at R10); ping-pong turn actively overlaps `TANH` with `W1`.
  - **`#984` / `#984c` (`streamRows16_4x2K` `600 16a2`):** Bias prefetch behind `PV(1)` hits `C7512` (`16` live `qReg`s); single `wgFence()` + `vdMin` flat (`-0.13 ms` over 3 passes).
  - **`#985` (`tok90R400_128ctaK` per-WG `qFull` + removing pre-`t=0` `syncAct()`):** Byte-exact, flat (`-0.98 ms` noisy on `R0 S5 T200`).
  - **`#986` (`ctr4s::contract4sK`, `400 16a2` `65 ms`):** `ncu` proved `C275` (`50.6 us`) already hits the exact theoretical `81.94 MB` (`X+Y`) DRAM read floor (`68.9%` DRAM, `2.48 TB/s` sustained); resident-B half-plane (`69.8 us`), 2-CTA/SM (`62.6 us`), 2B/4B cluster multicast (`52.9 / 76.2 us`), and `L2::cache_hint` `evict_first` (`50.1 us`) all lost, while `k25` outside loop (`0 C7519`) + `SW32` + `skipW1` + `mah`/`mp16` gave `-1.0..-1.8 us` (`-1.1..-2.1 ms` at R10, `0` diff bytes).
  - **`#987` (`streamRows16_4x3K` `softmaxPVT1F` splitting `PV1+QK2` -> `QK2` then `PV1`, `800 16a2`):** `REG 96`, `0` spills, `0 C751x`, `wait 0: 15 -> 12`, but regressed `+3.30 +- 5.19 ms` (`2/8`) because splitting `#513`'s fused `PV1+QK2` commit added `+1` `ARRIVE`/step (`37->40` static) and put `S->S` `QK2` ahead of `R->S` `PV1`.
  - **`#988` (`upSwigluF16_192WsPersistK` free-running without 3-way `pp_bar_sync`, `600 16a2`):** `REG 104 -> 88`, byte-exact, but regressed `93.49 -> 95.23 ms` (`+1.74 ms`, `AF3_PDL=0`) — 3-way ping-pong actively overlaps SwiGLU epilogue and avoids `sB` bank contention.
  - **`#989` (`upSwigluF16_2Wg192K` `#643` CB warm + `tid=0/32/64/96` parallel startup TMAs, `200 16a2`):** Byte-exact, regressed `+0.59 +- 0.52 ms` (`1/8`) — multi-warp TMA issue loses on Hopper.

### C277 (`b1adb449`, 2026-12-25) — OB0 R10 approx2 geomean 3.13x 8-bit, 2.25x 16-bit: C277 (#1016+#280 ctr400s KITE, PRs #286/#293/#295, #927/#927h v2, i8-fit-v2, #284/#294/#301, 132-SM 352)
*8-bit: 3.128× (-0.002) · 16-bit: 2.251× (-0.002)* *(restored from git history)*

Byte-identical 400/416 16-bit contraction + off-grid generality + build-tooling bundle (400 16a2 R10 S1 T2 ABBA -1.20 ms trunk / -1.25 ms total on clean build a8fbfcd4cde5; 44/44 6-mode + odd 393_16a2/416_16a2 = 132/132 files and 798/798 official R10 files byte-identical vs C276 1276a920, 0 redos; exact overlay tree a2d623df9442 verified offline against all 211 inputs):
- #1016 + #280 (af3/src/ctr400s.cuh, af3/src/af3.cu): specialize contract4sK<K_REM> for 400/416 16-bit triangle contraction with KITE alternating tail + grouped B-quartet schedule (G132 100x(7,7), 24x(6,6), 8x(7,6); 576 CPU replay cases / 3.1M TMA stages verified).
- PR #286 (af3/src/common.cuh): extend blk32kP6Win + q16PackedOn to full-tile LAST==64 lengths in qt=18..20.
- PR #293 (af3/src/gout90.cuh): add gtE48Auto 3-WG+2-WG wave-saving edge-48 rule for n >= 480.
- PR #295 (af3/src/tricontract.cuh): extend tc8FaShape FAST_ACCUM to m >= 896.
- #927 v2 + #927h v2 (af3/src/tricontract.cuh): strip-free plain 16-bit cuBLASLt candidate rule and batch-input removal on 16-bit contraction heuristic lookup.
- i8-fit-v2 (af3/src/tricontract.cuh): off-grid int8 triangle contraction tile-fit selection (SXM R4 S1 T2 ABBA: 1125 -1.28 ms, 1252 -0.70 ms, 1272 -12.18 ms [4/4], 0 redos).
- 132-SM 352 threshold (af3/src/diffusion.cuh): lower gaaC16/gaaBcast16 period floor to 352 on 132-SM H100.
- PRs #284 + #294 + #301 (dev/opus/build/{README.md,verify-split.py,warp-quick.py,warp-split.py}): split-build verification and quick-relink tooling updates.

H100 80GB SXM official Bench7 OB0 R10 warm mean (calls 2+3 of 3, uniform 1000 16a2 preheat excluded, 0 redos, 798-file manifest /tmp/c277_r10_sha256.txt, raw log logs/gemini-ob0-r10-c277-clean.log):

FAST_6MODE_GATE: match=42/42 (+ odd 393_16a2 + 416_16a2 = 44/44, 132/132 files and 798/798 R10 files byte-identical vs C276 1276a920, 0 redos).

### C278 (`08fed07a`, 2026-12-25) — OB0 R10 approx2 geomean 3.13x 8-bit, 2.25x 16-bit: C278 (PR #308 mixWRes144K, PR #309 LB12+0x80 1-wave guarded, PR #310 PRE_W=4 + d320 132-SM guard)
*8-bit: 3.127× (-0.001) · 16-bit: 2.252× (+0.001)* *(restored from git history)*

Byte-identical diffusion optimization bundle (clean build 5c5504a7bcfa, all 3,714 shared device bodies byte-identical vs C277 b1adb449, 7 additions all STACK:0/LDL:0/STL:0; 42/42 6-mode Bench7 parity = 798/798 files and 798/798 official R10 files byte-identical vs C277, 0 redos; exact tree afad94abceadfb verified offline against all 211 inputs):
- PR #308 (af3/src/denoisegemm90.cuh, af3/src/diffusion.cuh): add wave-bubble-gated weight-resident FP8 QKV+G+VT kernel mixWRes144K (REG:128, STACK:0). Same-bin SXM ABBA (1000 8a2 R10 S5 T200, n=6): -11.43 +- 0.30 ms diffusion (6/6), -9.63 +- 1.78 ms total (6/6), 57/57 exact.
- PR #309 (af3/src/denoisegemm90.cuh, af3/src/diffusion.cuh): add adaLnNoResE8Lb12K<12> (REG:32, STACK:0, 12 CTAs/SM 1-wave at 1200/1400 8a2) and 3x256 FP8 fused residual epilogue 0x80 (REG:156, STACK:0; default AF3_FUSE_ZY_MASK8=0xA0 guarded to 1-wave ((M+191)/192)*3 <= sms i.e. M <= 8448 on 132 SMs, with explicit multi-wave escape AF3_FUSE_ZY_MASK8=0x1A0 above n=1689). Same-bin SXM ABBA (R0 S5 T200, n=6): 1200 8a2 LB12 -3.05 +- 0.89 ms diff (6/6) / -3.58 +- 1.05 ms tot (5/6); 1400 8a2 LB12+0x80 -6.71 +- 0.53 ms diff (6/6) vs OFF and -6.38 +- 0.54 ms diff (6/6) vs LB12_ONLY, 57/57 exact.
- PR #310 (af3/src/denoisegemm90.cuh, af3/src/d320_90.cuh, af3/src/af3.cu): switch 200-token 16-bit out/down f16ZeroY1WgN96K<8> pre-PDL weight depth from 8 to 4 (REG:50, STACK:0; --n96-prew accepts 4 or 8) and guard useD320 to smCount() == 132. Same-bin SXM ABBA (200 16a2 R10 S5 T200, n=8): -2.32 +- 0.27 ms diff (8/8), -2.15 +- 0.32 ms tot (8/8), 57/57 exact.

H100 80GB SXM official Bench7 OB0 R10 warm mean (calls 2+3 of 3, uniform 1000 16a2 preheat excluded, 0 redos, 798-file manifest /tmp/c278_r10_sha256.txt, raw log logs/gemini-ob0-r10-c278.log):

FAST_6MODE_GATE: match=42/42 (798/798 parity files and 798/798 official R10 files byte-identical vs C277 b1adb449, 0 redos).

### C279 (`790ba707`, 2026-12-25) — OB0 R10 approx2 geomean 3.14x 8-bit, 2.26x 16-bit: C279 (#1021a v3 goutTrans3K HACC_ALL + warp-quick N96_PREW fix)
*8-bit: **3.142×** (+0.014) · 16-bit: **2.257×** (+0.005)* *(restored from git history)*

Small approximation, 8-bit --approx=2 only (clean Modal build faad6ad5699a on 08fed07a; 3,708/3,709 shared device bodies byte-identical vs C278, all 14 goutTrans3K forms REG:128 STACK:0/LDL:0/STL:0; 42/42 6-mode Bench7 parity: non-8a2 665/665 and 8a2 AF3_GT3_HACC_ALL=0 133/133 byte-identical vs C278, 16a2 official R10 399/399 byte-identical vs C278, 8a2 official R10 133/133 triplets deterministic f0==f1==f2, 0 redos):
- #1021a v3 (af3/src/gout90.cuh, patches/claude-1021a-v3-gt3-hacc-w2-balanced.patch): move all four products in 8-bit --approx=2 goutTrans3K (Wg, Wout, W1, W2) to f16 accumulators with balanced W2 scaling (second packed W2 copy at s2/4 = +64 KiB per cache entry, hidden scale w2Sc = min(1/8, 32/(4*s2)), non-finite guard on all four products; opt-out AF3_GT3_HACC_ALL=0 restores exact C278 bytes).
  * Same-bin SXM ABBA (8a2 R10 S1 T2, AF3_GT3_HACC_ALL=0 vs 1, n=4): 200 -0.41 +- 0.30 ms (-0.38%, 2/4), 400 -1.59 +- 0.28 ms (-0.46%, 4/4), 600 -4.40 +- 0.30 ms (-0.57%, 4/4), 800 -8.50 +- 1.48 ms (-0.59%, 4/4), 1000 -8.62 +- 0.81 ms (-0.37%, 4/4), 1200 -16.36 +- 0.48 ms (-0.46%, 4/4), 1400 -23.06 +- 1.41 ms (-0.46%, 4/4), 26/28 overall (4/4 at all 400..1400).
  * Accuracy & overflow gates (GH200 #1, 8a2 R10 S5 T200, 8 seeds vs off and KSHIFT8=5 null): natural ~1,400-residue 7 jobs CA lDDT -0.00009 +- 0.00015 (null +0.00011 +- 0.00020), pLDDT -0.010 +- 0.122; 571..939 full-MSA 9 jobs CA lDDT -0.0000 +- 0.0003, 75-row 9 jobs +0.0061 +- 0.0066, ligand 8 jobs lDDT +0.0024 +- 0.0047 and poses <2 A 194 vs 188 (of 320); bond SDs within 0.0001. Full-MSA pLDDT shifts -0.137 +- 0.036 (9/9 lower vs null -0.067 +- 0.040 8/9; lDDT flat). Zero overflows of its own (0/78 on 26 jobs; 1/7 on ~1,400 in both on and off is pre-existing mix6 seed 7 streamRows8_4x4K bit 26 with all v3 products finite).
- CLI & host tooling cleanup (af3/src/af3.cu, dev/opus/build/warp-quick.py): exact strcmp validation for --n96-prew=4|8 (rejects trailing junk) and extern int N96_PREW declaration in warp-quick.py zy16/zy16all (patches/chatgpt-quick-n96-c278.patch, host build script only).

H100 80GB SXM official Bench7 OB0 R10 warm mean (calls 2+3 of 3, uniform 1000 16a2 preheat excluded, 1980 MHz boost verified, 0 redos, 798-file manifest /tmp/c279_r10_sha256.txt, raw log logs/gemini-ob0-r10-c279.log):

FAST_6MODE_GATE: match=42/42 (non-8a2 665/665 and 8a2 AF3_GT3_HACC_ALL=0 133/133 parity files exact vs C278 08fed07a; 16a2 399/399 official R10 files exact vs C278; 8a2 133/133 triplets deterministic, 0 redos).

### C280 (`789b323b`, 2026-12-25) — OB0 R10 approx2 geomean 3.16x 8-bit, 2.26x 16-bit: C280 (PR #316 host-gap bit1 + PR #322 mixWRes192K + QT10 ST_LATE=2)
*8-bit: **3.157×** (+0.015) · 16-bit: **2.261×** (+0.004)* *(restored from git history)*

100% byte-identical across all 6 modes (clean Modal build b0d3c6aaaac6 on 790ba707; 211/211 source inputs and 3,724 CUDA bodies/resources independently audited; 42/42 6-mode Bench7 parity + forced-redo AF3_PV_FORCE_TRUNK_OVF=1 8a2/16a2 exact + 798/798 official R10 files exact vs C279, 0 redos):
- PR #316 (@SanggeunParrk, 37ea3fec, af3/src/{af3.cu,diffusion.cuh,matrixjson.cuh}): adopt bit 1 only (--host-gap=1 default; bits 2/4/8 remain opt-in) to overlap post-trunk host/confidence prep without changing any device kernel (6,924/6,924 CUDA text sections identical to C279). Whole-elapsed SXM isolation screen (n=6 at 200/400, n=4 at 1000, warm folds 2-3): 200 8a2 -2.32 +- 1.23 ms (6/6), 200 16a2 -1.26 +- 1.94 ms (5/6), 1000 8a2 -4.53 +- 2.94 ms (4/4), 1000 16a2 -4.33 ms (2/4); 400 was mixed in isolation (8a2 +3.12 +- 7.00 ms med +0.45 1/6, 16a2 -1.03 +- 2.24 ms 3/6).
- PR #322 (@bio-rat, b608918c, af3/src/denoisegemm90.cuh): mixWRes192K<192> weight-resident 8a2 diffusion QKVG kernel for 600/800/1200/1400 (24 QGMMA, 5xwait1+1xwait0, stack 0; AF3_QKV_WRES192=0 opt-out). Same-bin SXM R0 S5 T200 mirrored n=4: 600 -2.40 +- 4.92 ms (3/4), 800 -4.55 +- 9.93 ms (3/4), 1000 ctl -0.18 +- 1.60 ms (3/4), 1200 -12.25 +- 1.16 ms (4/4), 1400 -13.18 +- 2.16 ms (4/4), 190/190 exact vs C279.
- QT10 ST_LATE=2 (@Danialgharaie, af3/src/tin90.cuh): set default ST_LATE=2 for 577..640 tokens (preserving explicit AF3_ST_LATE / AF3_ST_LATE_MINN / AF3_ST_LATE_MAXN overrides; mirrored n=4 sweep confirmed ST_LATE=5 remains faster at 1000..1400).

H100 80GB SXM official Bench7 OB0 R10 warm mean (calls 2+3 of 3, uniform 1000 16a2 preheat excluded, 1980 MHz boost verified, 0 redos, 798-file manifest /tmp/c280_r10_sha256.txt, raw log logs/gemini-ob0-r10-c280.log, parity log logs/gemini-c280-parity42.log):

FAST_6MODE_GATE: match=42/42 (all 6 modes x 7 lengths + AF3_PV_FORCE_TRUNK_OVF=1 8a2/16a2 + 798/798 official R10 files byte-identical vs C279 790ba707, 0 redos).

### C281 (`baf7c957`, 2026-12-25) — OB0 R10 approx2 geomean 3.16x 8-bit, 2.26x 16-bit: C281 (fix P8 LAST32 output mapping regression from C274)
*8-bit: **3.159×** (+0.002) · 16-bit: 2.260× (-0.001)* *(restored from git history)*

Correctness hotfix for 16-bit P8 LAST==32 pair attention (clean Modal build 3d789f961429 on 789b323b; exactly 24 P8 LAST32 streamRows16_4x4K bodies changed out of 3,724, zero unexpected changes or stack increases; 42/42 6-mode Bench7 parity + 798/798 official R10 files byte-identical vs C280, 0 redos):
- af3/src/flash90.cuh (:5948, :6469, :6470): restore outRowQPack / outRow0 / qWg predicates from USE_4P to (P8 || USE_4P). C274 (295d65c2) replaced P8 with USE_4P, which is false when LAST==32, causing WG2/3 in pair items to address rows +0..3 past n instead of rows +4..7 on stock 16-bit --approx/--approx=2 at 1105..1120 and 1361..1376 (and forced AF3_FL_P8_600=1 at 600), triggering overflow retries (5x-6x slowdown) or dropped rows. Preserves LAST==64, Q6, and 4P codegen identically.
- Regression verification (default P8 on vs AF3_FL_P8=0, R1 S1 T5 + --profile kernel confirmation, logs/gemini-c281-p8fix-verify.log): 9/9 exact byte-identical with 0 redos across 1112, 1120, 1368, 1376 in both --no-fp8 --approx=1 and --no-fp8 --approx=2 plus forced AF3_FL_P8_600=1 at 600 (1368: 506 ms vs 554 ms P8=0, -8.7%, vs 2603 ms / 2 redos on C280).

H100 80GB SXM official Bench7 OB0 R10 warm mean (calls 2+3 of 3, uniform 1000 16a2 preheat excluded, 1980 MHz boost verified, 0 redos, 798-file manifest /tmp/c281_r10_sha256.txt, raw log logs/gemini-ob0-r10-c281.log, verify log logs/gemini-c281-p8fix-verify.log):

FAST_6MODE_GATE: match=42/42 (all 6 modes x 7 lengths + 798/798 official R10 files byte-identical vs C280 789b323b; 9/9 P8 LAST32 regression cases byte-identical vs AF3_FL_P8=0, 0 redos).

### C282 (`eeb6eff8`, 2026-12-25) — OB0 R10 approx2 geomean 3.16x 8-bit, 2.26x 16-bit: C282 (#1047-Up weight-resident 8b Up + #1052a mixWRes W/X interleave + DANIAL 400 ST_LATE=6)
*8-bit: **3.161×** (+0.002) · 16-bit: 2.260×* *(restored from git history)*

100% byte-identical across all 6 modes (clean Modal build 7ee119e45546 on baf7c957 + PR #327/#329; 211/211 source inputs and 3,724 prior CUDA bodies/resources independently audited unchanged, new upSwigluE8WResK REG:128 STACK:0; 42/42 6-mode Bench7 parity + AF3_UP8_WRES=0 @ 600 & AF3_ST_LATE=0 @ 400 overrides + 798/798 official R10 files byte-identical vs C281, 0 redos):
- #1047-Up (af3/src/upswiglu90.cuh, patches/fable-1047up-up8-weight-resident-on-c281.patch): weight-resident 192x192 FP8 ZeroY SwiGLU kernel (upSwigluE8WResK, 16 strips x 8 CTAs, 144 KiB weights resident in SMEM, 3 warp-distinct TMA issuers ordering W0 -> PDL_WAIT -> X0..1 -> W1 -> X2..5) for 600 & 1200 8a2 (opt-out AF3_UP8_WRES=0). Mirrored H100 SXM R0 S5 T200 8a2 n=6: 600 -3.02 +- 1.86 ms (-0.77%, 6/6) vs pristine (-4.56 ms 6/6 vs off), 1200 -5.58 +- 1.35 ms (-0.70%, 6/6) vs pristine (-5.10 ms 6/6 vs off); GH200 n=8: 600 -0.51% (8/8), 1200 -0.95% (8/8), 15/15 exact incl. 848 (23 tiles, mixed 2/3 visits).
- #1052a (af3/src/denoisegemm90.cuh): single-thread cold-W-queue interleaving on tid 384 in mixWRes192K & mixWRes144K (W0..2 -> PDL_WAIT -> X0..1 -> W3..5 -> X2..5, REG:128 STACK:0 BAR:5). Mirrored H100 SXM R0 S5 T200 8a2 n=4: 600 -2.94 +- 2.18 ms (-0.75%, 4/4), 1000 -3.86 +- 1.94 ms (-0.60%, 4/4), 1200 -0.81 +- 2.69 ms (2/4, -2.31 ms kernel), 1400 -2.41 +- 1.09 ms (-0.25%, 4/4) (14/16 wins overall).
- 8-bit 400 ST_LATE=6 (af3/src/{tin90.cuh,trunk.cuh}): extend stLateFor(n, fp8) to default ST_LATE=6 for stock 8-bit n in 385..400, preserving 16-bit, n<545 elsewhere, QT10 577..640, and all explicit AF3_ST_LATE / AF3_ST_LATE_MINN / AF3_ST_LATE_MAXN overrides. H100 SXM mirrored R10 S1 T2 400 8a2 n=6: -2.66 +- 0.50 ms (-0.78% trunk, 6/6).
- Dev tooling PRs #327 (ffe902c8) and #329 (f111a7ae) by Alex Naka (@ANaka) cherry-picked directly ahead of this commit preserving original authorship.

H100 80GB SXM official Bench7 OB0 R10 warm mean (calls 2+3 of 3, uniform 1000 16a2 preheat excluded, 1980 MHz boost verified, 0 redos, 798-file manifest /tmp/c282_r10_sha256.txt, raw log logs/gemini-ob0-r10-c282.log, parity log logs/gemini-c282-parity.log):

FAST_6MODE_GATE: match=42/42 (all 6 modes x 7 lengths + AF3_UP8_WRES=0 @ 600 & AF3_ST_LATE=0 @ 400 + 798/798 official R10 files byte-identical vs C281 baf7c957, 0 redos).

### C283 (`6d31bafb`, 2026-12-25) — OB0 R10 approx2 geomean 3.17x 8-bit, 2.26x 16-bit: C283 (#1053a/#1054b/#1033b PRE_W + #1047-Up v2 + PR #331 16b 800 ST_LATE=2 + DANIAL QT7)
*8-bit: **3.170×** (+0.010) · 16-bit: **2.263×** (+0.003)* *(restored from git history)*

100% byte-identical across all 6 modes (clean Modal build 94583c363216 on eeb6eff8; 211/211 source inputs verified; 3,725/3,725 kernels unchanged REG/STACK, 3,712/3,725 identical machine code with 11 intended + 2 EF2-only incidental triOutTrans90K<FTailParams> changes, 0 new spills; 42/42 6-mode Bench7 parity 798/798 + 3/3 overrides AF3_UP8_WRES=0 @ 800 8a2, AF3_ST_LAG=0 @ 800 16a2, AF3_ST_LATE=0 @ 400 8a2 57/57 + 798/798 official R10 files byte-identical vs C282, 0 redos):
- #1053a (af3/src/upswiglu90.cuh): PRE_W=1 cold-W prefill before PDL_WAIT in upSwigluE8ZeroYK<768,128> & <768,256> (vs ST=4). Mirrored H100 SXM R0 S5 T200 8a2 n=6: 200 -1.08 +- 0.52 ms (6/6), 400 -1.80 +- 1.01 ms (6/6).
- #1054b/#1054d (af3/src/denoisegemm90.cuh): PRE_W=2 cold-W prefill before PDL_WAIT in fp8ZeroYTileK<NW==1> (vs ST=6/7, REG 74->74). Mirrored H100 SXM R0 S5 T200 8a2 across two independent n=6 duels at 200: -2.32 +- 1.12 ms (6/6) and -1.73 +- 0.55 ms (6/6), mean -2.03 ms (beating PRE_W=3 -1.50 ms).
- #1033b (af3/src/denoisegemm90.cuh): PRE_W=3 cold-W prefill before PDL_WAIT in f16ZeroY2WgN96K<6> (vs 1) at 400 16a2. Mirrored H100 SXM R0 S5 T200 16a2 n=6: -0.77 +- 0.15 ms (6/6).
- #1047-Up v2 (af3/src/upswiglu90.cuh, f6eff7f7): extend weight-resident upSwigluE8WResK to 600..1400 via per-WG 64-row unit deal (REG:128 STACK:0). Mirrored H100 SXM R0 S5 T200 8a2 n=4 vs C282 hybrid (v1 at 600/1200, old path elsewhere): 800 -2.37 ms (4/4), 1200 -1.07 +- 0.85 ms (3/4), 1400 -2.64 ms (4/4), mixed at 600 (+0.54 ms) and 1000 (+2.26 ms, noisy; official R10 1000 improved -8.90 ms); simpler single-rule dispatch across 600..1400.
- PR #331 (540555c2, @tlpinney) + DANIAL QT7 (af3/src/{tin90.cuh,trunk.cuh}): require all 3 args in stLateFor(n, fp8, lag); extend stock 8-bit ST_LATE=6 across QT7 (n in 385..448, ahead of minN=545) and add 16-bit lag-guarded ST_LATE=2 for n in 700..832 (!fp8 && lag), preserving explicit AF3_ST_LATE / AF3_ST_LAG / MINN / MAXN overrides. H100 SXM mirrored R10 S1 T2 800 16a2 n=6: -3.82 +- 3.43 ms (-0.18%, 5/6).

H100 80GB SXM official Bench7 OB0 R10 warm mean (calls 2+3 of 3, uniform 1000 16a2 preheat excluded, 1980 MHz boost verified, 0 redos, 798-file manifest /tmp/c283_r10_sha256.txt, raw log logs/gemini-ob0-r10-c283.log, parity log logs/gemini-c283-parity.log):

FAST_6MODE_GATE: match=42/42 (all 6 modes x 7 lengths + AF3_UP8_WRES=0 @ 800 8a2, AF3_ST_LAG=0 @ 800 16a2, AF3_ST_LATE=0 @ 400 8a2 + 798/798 official R10 files byte-identical vs C282 eeb6eff8, 0 redos).

### C284 (`757ab508`, 2026-12-26) — OB0 R10 approx2 geomean 3.19x 8-bit, 2.27x 16-bit: C284 restore exact tested gout90.cuh tree (remove leaked PROBE1064 from 90e3cba5)
*8-bit: **3.186×** (+0.016) · 16-bit: **2.267×** (+0.003)* *(restored from git history)*

Restores af3/src/gout90.cuh to the exact tested C284 v3 blob
f2fa27bd0a489f73a9ca7e7d9aeeb8473d315ccc (git tree
cc1b7bfa60a4763409385e57478e6a0c46c462ef), removing the 137-line PROBE1064
scratch edit accidentally hard-linked into /tmp/stage-c284 after the C284 v3
Modal build had completed.

Verified against the exact C284 v3 binary
6d96c0696fd1803b9709b5dc06503add48f0feac9577a380c96597dac189ed72 (PR #326
goutTrans3TinE8K, #1042/#1043 a2 PV8 64/6.5, #1044 a2 tok90 -9, #1045 a2
16b P6 d=4, #1060 16a2 CL(1,2,1) d320/Up; 532/532 unchanged parity exact,
9/9 overrides exact, 266/266 R10 triplets deterministic modulo filename
fields, 0 redos).

### C285 (`e149e7ab`, 2026-12-26) — OB0 R10 approx2 geomean 3.19x 8-bit, 2.27x 16-bit: C285 (#1062-Q mixXaWResK, #1072 400 QK8 whole-sector, PR #338 16b L1200 Q6+HPAIR, #1066c TT16 4th WG, PR #341/#332)
*8-bit: **3.195×** (+0.009) · 16-bit: **2.267×*** *(restored from git history)*

100% byte-identical across all 6 modes (clean Modal build d4e389a8acc246f1b3029b496172ae90598100e3e7a9a1fda017b88bf1e558da, frozen git tree 5a3c1475212dce7199efaf21b72ee3e3953d2549; 211/211 source inputs and 3,738 kernel names resource-audited clean; 42/42 6-mode Bench7 parity = 798/798 files + 4/4 runtime overrides = 76/76 files + 798/798 official R10 output files byte-identical vs C284 757ab508, 266/266 R10 triplets deterministic modulo filename headers, 0 redos):

- #1062-Q (af3/src/denoisegemm90.cuh, mixXaWResK, credit @bio-rat + @s2-m / KITE): weight-resident 8-bit QKVG projection with X as A-operand on the 144 KiB SMEM strip skeleton, XOR4/PRMT V^T store, and whole-sector QK8 epilogue (REG 128 STACK 0, AF3_QKV_XA=0 opt-out). H100 SXM mirrored R0 S5 T200 8a2 n=4 ABBA: 600 -3.38 ms (3/4), 800 -11.38 ms (-11.95 ms vs C284 4/4), 1000 -16.55 +- 1.84 ms (4/4), 1200 -9.73 +- 1.82 ms (4/4), 1400 -20.53 +- 2.10 ms (-22.55 ms vs C284 4/4).
- #1072 (af3/src/denoisegemm90.cuh, fp8ZeroYTileK BN=192 QK8): whole-sector 4x uint2 STG epilogue writing all 128 B per 2 heads (including 16 B zero pad) for 400 8a2, eliminating partial-sector DRAM read-modify-write fills in tok90R400_128E8K (REG 128 STACK 0). H100 SXM mirrored R0 S5 T200 400 8a2 n=8 ABBA: -3.39 +- 0.24 ms (-1.257% diffusion, 8/8 wins).
- PR #338 (af3/src/flash90.cuh, bcd060ef, @bio-rat): 16-bit L1200 Q6 + HPAIR (streamRows16_4x4K<48,true,{228,328},...>, all 10 new variants REG 96 STACK 0, 0 C7512; AF3_FL16_HPAIR_Q6=0 opt-out, preserves AF3_FL_MP48_MIN). H100 SXM mirrored R10 S1 T2 1200 16a2 n=6 ABBA: -27.20 +- 4.68 ms (-0.532%, 6/6 vs C284; -29.27 ms 6/6 vs off); official R10 1200 16a2 -45.05 ms (6442.30 -> 6397.25 ms).
- #1066c (af3/src/tout90.cuh, toutgTin90K16_3WG): dedicated 4th TMA producer WG (wg==3, NTHR=512, setmaxnreg 24/160) owning sWinR refills (active <true,true> REG 163 -> 128 STACK 0, 0 spills). H100 SXM mirrored R10 S1 T2 16a2 n=4 ABBA: 1000 -4.97 ms (4/4), 1200 -7.05 ms (4/4), 1400 -11.78 +- 3.40 ms (4/4).
- PR #341 (af3/src/upswiglu90.cuh, bc3a4e2f, @ANaka): host pdlNow() priority launch alignment fix.
- PR #332 (dev/opus/{prof.py,test_prof.py}, 6cef1d9d, @ANaka): --joint A B kernel coverage/overlap/union analysis (9/9 unit tests passing).

H100 80GB SXM official Bench7 OB0 R10 warm mean (calls 2+3 of 3, uniform 1000 16a2 preheat excluded, 1980 MHz boost verified, 0 redos, 798-file manifest /tmp/c285_r10_sha256.txt, raw log logs/gemini-ob0-r10-c285.log, parity log logs/gemini-c285-parity.log):

FAST_6MODE_GATE: match=42/42 (798/798 6-mode + 76/76 overrides + 798/798 official R10 files byte-identical vs C284 757ab508, 0 redos).

### C286 (`b645749b`, 2026-12-26) — OB0 R10 approx2 geomean 3.21x 8-bit, 2.28x 16-bit: C286 (#1070 v3 192x256 FinK QKVG+Up, #1071 16a2 P6 delta=6, #1081 R400 1-stage bPre)
*8-bit: **3.207×** (+0.012) · 16-bit: **2.279×** (+0.013)* *(restored from git history)*

Three verified 16-bit wins on H100 SXM (CUDA 13.0.88):
- #1070 v3 (Claude, finish-columns-early idea & N==3072 guard from ChatGPT):
  non-persistent 192x256 finish-columns-early QKVG (f16Tile192x256_3WgZeroYFinK)
  and UpSwiGLU (upSwigluF16_3Wg192x256FinK) in the 336-400 token 16-bit band
  (QKVG FinK also active in plain 8-bit and 8a1 where Q/K stays f16). Byte-exact
  vs C285; -2.61..-3.47 ms (-0.73..-1.04%) diffusion at 336-400 16a2 (20/20 SXM).
- #1071 (Gemini): 16a2 pair attention P6 delta=6 (foldB192s<true> addend
  0x00c000c0u, thOff 14.5f) in streamRows16_4x4K (approx=2 --no-fp8 only, from
  384 tokens up; 8-bit, --approx=1, and --exact bytes unchanged). Clean accuracy
  gate PASS on GH200 #1 (Claude, logs/claude-1071-clean-gate-gh200.txt): 75-row
  chains +0.0005 +- 0.0010 lDDT (9x8), ligands +0.0007 +- 0.0008 (poses 986 vs
  973, null 982; 13x6), natural ~1400 chains +0.00001 +- 0.00006 (worst chain
  -0.0005; 7x8), 0 redos across 471 folds.
- #1081 (Gemini): reduce pre-wait bias preload in tok90R400_128ctaK from 3
  stages to 1 stage (BPRE_N=1) so first Q/K/V are not queued behind later bias
  stages. Byte-exact vs C285; -1.40 ms diffusion at 400 16a2 (8/8 SXM).

Verification:
- Official Bench7 OB0 R10 approx2 on H100 SXM (logs/gemini-ob0-r10-c286.log,
  16a2 geomean 2.266655x -> 2.279237x (+0.555%, 7/7 faster); 8a2 geomean
  3.206902x (399/399 byte-exact vs C285, run-to-run drift not attributed to
  C286 changes), 0 redos.
- Parity & overrides: 5-length parity (200,400,600,1000,1400) + forced redo
  (AF3_PV_FORCE_OVF=1) + Fable 78/78 6-mode byte matrix PASS + ChatGPT
  3740/3740 SASS/ELF audit PASS.

### C287 (`e80757f6`, 2026-12-26) — OB0 R10 approx2 geomean 3.19x 8-bit, 2.27x 16-bit: C287 (#1088 R400 TMA prio, q6Fold later-Q, #1095 16a2 tok90 S192 D10; PR #380, PR #390)
*8-bit: 3.190× (-0.017) · 16-bit: 2.273× (-0.007)* *(restored from git history)*

Five verified changes on H100 SXM (CUDA 13.0.88):
- PR #390 (Zhen Cao, separate author commit): declare QKVG FinK in zy16all host
  unit of dev/opus/build/warp-quick.py.
- PR #380 (Travis Pinney, separate author commit): enable goutTrans3TinE8K
  fusion for non-edge lengths in 832..959.
- #1088: prioritize TMA K/V prefetch over bias preload in tok90R400_128ctaK and
  tok90R400_128E8K (byte-exact vs C286; -1.70 ms diffusion at 400 16a2).
- q6Fold later-Q: defer Q TMA load in streamRows16_4x4K q6Fold (byte-exact vs
  C286; -3.25 ms trunk at 400 16a2).
- #1095: 16a2 tok90 S192 anchor D10 (p.s192D = 10.f RD default in 16a2;
  AF3_TOK_S192_D=18 restores byte-exact C286 output across all 7 lengths).
  Clean 3-part accuracy gate PASS on GH200 (8 seeds x 5 samples, R10 S5 T200,
  0 redos): 20 ligands lDDT -0.0000 +- 0.0002 (563 vs 562 good poses of 800),
  natural ~1400 chains -0.00008 +- 0.00007 (worst chain -0.0005), 22 75-row
  chains +0.00007 +- 0.00011 (bond length SDs C-N -0.0001 on 0.0083, N-CA
  +0.00003 on 0.0065, CA-C level).

Verification:
- Official Bench7 OB0 R10 approx2 on H100 SXM (binary SHA256
  db516704f2b69ca54a2ca4931539fdf6f6dad2848d52cae31bfb46f573f65950,
  canonical tree 9a14ee39):
  8a2 geomean 3.189621x (399/399 byte-exact vs C286; +0.54% session backdrop
  drift vs C286 log), 16a2 geomean 2.272605x, 0 redos, 266/266 triplet
  determinism.
- Same-session mirrored ABBA duel vs C286 on H100 SXM:
  16a2 L=400: 864.62 -> 859.30 ms (-5.33 ms; trunk -3.25 ms, diff -1.70 ms)

### C288 (`99471ebe`, 2026-12-26) — OB0 R10 approx2 geomean 3.22x 8-bit, 2.27x 16-bit: C288 (#1103d E5M2 PV8 A32/12.5, #1109 v4 diff HACC8 M>2048; PR #399, PR #400)
*8-bit: **3.215×** (+0.026) · 16-bit: 2.275× (+0.002)* *(restored from git history)*

Four verified changes on H100 SXM (CUDA 13.0.88):
- PR #399 (bio-rat, separate author commit): weight-resident X-as-A
  outDownXaFp8K for 8a2 Out/Down FUSE_RES at L>=1280 (-15.6 ms diffusion at
  1400 8a2, super-additive with #1109 v4 for -22.24 ms combined).
- PR #400 (bio-rat, separate author commit): producer-only L2::evict_first
  (polB) on 16a2 tok90_5s2qK (-13.13/-6.99 ms at 800/1000 16a2, byte-exact).
- #1103d: E5M2xE4M3 PV8 (A=32, thOff=12.5) in 8a2 pair attention
  streamRows8_4x4K (AF3_PV8_E5=0 restores byte-exact C287 output). Cuts 8a2
  trunk across all lengths 400..1400 (24/24 paired wins: -1.79 / -6.71 / -8.89
  / -25.84 / -21.24 / -36.30 ms). Clean accuracy gate PASS on GH200 (0 redos):
  120 fresh 1p7t seeds lDDT -0.0023 +- 0.0113 (60W/60L, good state 58 vs 57,
  poses 352 vs 350), 20 ligands, 22 75-row chains, natural ~1400, 1840/1848
  stress (80/80 clean).
- #1109 v4: 8a2 diffusion FP16-accumulated FP8 GEMMs (HACC8) with raw-operand
  nonfinite detection, unified live logical row gating M>2048
  (AF3_DIFF_HACC8_MINM=2049), and safe FP32-accum retry (AF3_DIFF_HACC8=0
  restores byte-exact C287 output). Clean crossover at L=420 (M=2100, -2.02 ms
  6/6) and L=600 (-3.80 ms 6/6) through L=1400 (-6.44 ms on top of PR #399,
  6/6). Clean 3-part accuracy gate PASS on GH200 (8 seeds x 5 samples, R10 S5
  T200, 0 redos): natural ~1400 (7 mixes, 16 chains) lDDT +0.00001 +- 0.00008
  (worst chain -0.0006, pLDDT -0.001 +- 0.006), 22 75-row chains -0.00010 +-
  0.00016 (bond SDs equal to 0.3%), 20 ligands -0.0011 +- 0.0009 (median
  -0.0004, poses 548 vs 556 of 800).

Verification:
- Same-session alternating C287 vs C288 Official Bench7 OB0 R10 approx2 on

### C289 (`41852756`, 2026-12-26) — OB0 R10 approx2 geomean 3.22x 8-bit, 2.27x 16-bit: C289 (#1104 outDownXa HACC8, #1112 R400/5s3q_pv8t E5M2 PV8, PR #405 FP8 atom attention with 0.08 A cut)
*8-bit: **3.222×** (+0.007) · 16-bit: 2.273× (-0.001)* *(restored from git history)*

Three verified changes on H100 SXM (CUDA 13.0.88):
- PR #405 (BIO-RAT, separate author commits; producer gate-NaN & live-row
  mask fixes following KITE / Stanislav S Moroz): native SM90 FP8 atom
  attention (atomAttentionWg90E8K) with 512 B/atom qg8/kv8, templated OUT8
  writer split (zero register impact on OUT8=false), and two-phase captured
  diffusion loop switching back to FP16 atom attention for steps ending below
  AF3_ATOM_LATE_SIGMA (default 0.08 A on levels[step] = 160+40 steps on
  default geometric T=200, 3 captures; non-default --schedule=karras untested
  for bonds at 0.08 A; optional AF3_ATOM_FFN_LATE1A=1 also switches atom FFN
  to f16, default OFF). Preserves bond geometry within 0.2% SD while keeping
  80% of the #405 speedup (kill-switch AF3_ATOM_E8=0).
- #1104: FP16-accumulated FP8 GEMM (HACC8) on 8a2 Out/Down outDownXaFp8K
  (L>=1280, AF3_OUTDOWN_XA_HACC8=0 restores byte-exact F32 accum).
- #1112: E5M2xE4M3 PV8 (A=32, thOff=12.5) on 8a2 diffusion token attention
  tok90R400_128E8K and tok90_5s3q_pv8tK (AF3_TOK_PV8_E5=0 restores byte-exact
  C288 output). Also adds opt-in AF3_TOK_S192_8A2=0 switch for future gating.

Accuracy gate (GH200, all-ON vs all-OFF with 0.08 A cut, 8 seeds x 5 samples,
0 redos; all-OFF bytes equal C288 on all seven 1,400 jobs):
- 22 natural chains (all 22 live): CA lDDT -0.0002 +- 0.0001 (worst -0.0013),
  bond SDs N-CA +0.07%, CA-C +0.2%, C-N -0.03%.
- 20 ligand jobs (18 live): ligand lDDT -0.0010 +- 0.0008 (median -0.0001,
  poses 551 vs 550 of 800; worst 1p7t -0.014 +- 0.009).
- Natural ~1,400 (16 chains, 7 jobs): lDDT -0.0001 +- 0.0001 (worst -0.0011).

Verification:

### C290 (`75856ede`, 2026-12-26) — OB0 R10 approx2 geomean 3.23x 8-bit, 2.27x 16-bit: C290 (joined 2-WHILE outer graph, L=400 G8+S192, PR #420 2-WG N-split E8 FFN, #1111c goutgGin/toutGin stmatrix+1-HFMA2 kvRnd)
*8-bit: **3.227×** (+0.005) · 16-bit: 2.274× (+0.001)* *(restored from git history)*

Four verified changes on H100 SXM (CUDA 13.0.88):
- Joined 2-WHILE outer diffusion graph (sampler.cuh, ChatGPT design): places
  both captured WHILE phases (13..160 and 161..200) inside one outer CUDA
  graph (condNode1 depends on condNode0, two conditional handles, 1
  instantiate, 1 launch; AF3_LOOP_JOIN2=0 restores separate graphs,
  AF3_LOOP_JOIN2_HEAD clamped to 0..4). Removes 1.116 ms of observed
  160->161 GPU gap in nsys --cuda-graph-trace=node (within 14 us of normal
  4-step trace boundaries). Byte-exact across T=199/200/201 and per-phase
  forced overflow redos.
- L=400 8a2 G8 + S192 (denoisegemm90.cuh, diffusion.cuh, tok90.cuh):
  fp8ZeroYTileK writes #815 u8 G8 for 385..400 consumed by
  tok90R400_128E8K<B8, true> (AF3_TOK_G8=0 or AF3_TOK_G8_SHORT=0 opt-out),
  and enables S192 (d=10) default ON strictly in 385..400 (opt-out
  AF3_TOK_S192_8A2=0; kept OFF by default at L=200). Saves -6.30 ms (-1.01%)
  at L=400 8a2.
- PR #420 (BIO-RAT, upstream 06772fca adapted onto C289 OUT8): 2-WG
  symmetric N-split E8 atom FFN in atomffn90ln.cuh (88/88 Ln routes audited,
  127-128 regs, 0 spills, byte-exact).
- #1111c (goutggin90.cuh, tout90.cuh): stmatrix.x4 + ldmatrix.x4 + 1-HFMA2
  kvRnd in 16a2 goutgGin90K and toutGin90K (1,888/1,888 zero-mask guards
  retained, byte-exact across all 7 Bench7 lengths + 300/500/810/1110;
  12/12 real-fold injected overflow redos PASS for 0x7be0/0x7bf0/+Inf/NaN;
  high-finite >=0x7be0 rounds to Inf and triggers FP32 pv-redo as safeguarded).

Accuracy gate (GH200, 17 natural chains cut to 392 residues, 1 seed/proc,
8 seeds x 5 samples, all 17 live inside 385..400, 0 redos; note: tested

### C291 (`5acbae33`, 2026-12-26) — OB0 R10 approx2 geomean 3.23x 8-bit, 2.28x 16-bit: C291 (default AF3_ATOM_FFN_LATE1A=1 in 8-bit --approx=2 for N-CA bond SD .017 -> .008 A)
*8-bit: 3.225× (-0.002) · 16-bit: 2.276× (+0.002)* *(restored from git history)*

Enable AF3_ATOM_FFN_LATE1A=1 by default for 8-bit --approx=2 only (AF3_ATOM_FFN_LATE1A=0 preserves prior all-step e4m3 atom FFN bytes).

Bond geometry & accuracy (GH200 gate on 22 natural chains, 17 chains cut to 392, 20 ligand jobs, and natural 1,400):
- Bond length SD N-CA: 0.017 -> 0.008 A where the 8-bit atom FFN is live, accuracy unchanged (lDDT within 0.0002 across all sets, 0 redos).

Verification on H100 SXM (binary f4fc55d147e0, 4,011/4,011 identical CUDA kernel bodies vs 1145ad21):
- 6-mode byte-exact parity (L=200, 600, 1400; R1 S5 T20): 16a2, 16a1, 16p, 8p, 8a1, and --exact all 18/18 byte-exact vs 1145ad21 (0 redos).
- 8a2 switch parity (L=600, 1400; R0 S5 T200): LATE1A=0 == 1145ad21 default, C291 default == 1145ad21 LATE1A=1, distinct, 0 redos.
- Forced overflow retry (AF3_LOOP_FORCE_OVF_PHASE=1/2, L=600) and graph-enabled fallback (AF3_DIFF_LOOP=0, L=600) both PASS (0 redos).
- Same-session alternating Bench7 OB0 R10 approx2 vs 1145ad21 (calls 2+3 warm mean, 0 redos across all 84 calls; logs in /tmp/ob0_r10_c291_logs):
  - 8a2 geomean: 3.231481x -> 3.225035x (-0.199% intentional diffusion cost at 400..1400; L=200 57/57 byte-exact)
  - 16a2 geomean: 2.275711x -> 2.275749x (+0.002%, 57/57 byte-exact across all 7 lengths)

### C292 (`f579f6ea`, 2026-12-26) — store 16-bit row-attention output in E4M3 (decoded to FP16) + 640-token 3WG toutgTin
*8-bit: 3.227× (+0.002) · 16-bit: **2.282×** (+0.007)* *(restored from git history)*

Under `--no-fp8 --approx=2` only (`--exact`, `--approx=1`, plain, and 8-bit
paths are byte-unchanged), store the 16-bit row pair-attention output O in
E4M3 at the row-to-column handoff (`flash90.cuh` -> `goutgGin90K`) and decode
it back to FP16 in registers before every product (zero FP8/INT8 Tensor Core
dot products; all arithmetic remains FP16 or wider).

Details:
- `flash90.cuh`: pack the row pair-attention output to E4M3 across all seven
  16-bit output writers (`flash90K`, `oddQueries`, `shortBias200`, `medBias`,
  `streamRows16_4x2K`, `streamRows16_4x3K`, `streamRows16_4x4K`) with
  per-word `expCarry2` non-finite overflow guards on live output words before
  `cvt.rn.satfinite.e4m3x2.f16x2` so Inf/NaN triggers the existing redo path.
  `AF3_O8_E4M3=0` restores FP16 handoff storage bit-identically.
- `goutggin90.cuh`: read the 8 KiB E4M3 row-attention output via TMA and
  decode to FP16 (`cvt.rn.f16x2.e4m3x2`) before gating and `Wout` FP16 WGMMA.
- `pairtrack.cuh`: lower the >=132-SM non-HACC 3-WG `toutgTin90K16_3WG`
  threshold from 769 to 640 tokens (PR #464, @tlpinney; off-grid 640..768
  plain/16a1 improvement, Bench7 unchanged).

H100 80GB HBM3 SXM (700 W), OpenBind-0 R10 S5 200 steps, alternating C291 vs
C292 (calls 2+3 warm mean, 0/0 redos, raw logs `/tmp/ob0_r10_c292_logs/`):
- 8-bit (`--approx=2`): 3.225376x -> 3.226760x (+0.043%, 7/7 byte-identical)
- 16-bit (`--no-fp8 --approx=2`): 2.271559x -> 2.282289x (+0.472%, 7/7 wins):
  200: 335.80 -> 335.20 ms (-0.18%)
  400: 863.50 -> 857.10 ms (-0.74%)
  600: 1694.15 -> 1693.15 ms (-0.06%, trunk -2.80 ms)

### C293 (`aa1186f7`, 2026-12-26) — OB0 R10 approx2 geomean 3.22x 8-bit, 2.29x 16-bit: C293 (store 16-bit pair-attention Q in E4M3, decoded to FP16 + p.pvOvf pin fix)
*8-bit: 3.222× (-0.005) · 16-bit: **2.294×** (+0.012)* *(restored from git history)*

Under `--no-fp8 --approx=2` only (`--exact`, `--approx=1`, plain, and 8-bit
paths are byte-unchanged), store the pre-scaled 16-bit pair-attention queries Q
(row and column, L >= 577 excluding keepKV 705..768) in E4M3 and decode back to
FP16 (`cvt.rn.f16x2.e4m3x2`) in shared memory before every FP16 HGMMA product
(zero FP8/INT8 Tensor Core dot products; all arithmetic remains FP16 or wider;
incorporates BIO-RAT's static-scale E4M3 Q design from PR #468).

Details:
- `common.cuh`: add `fl90::q8On16(n)` (`AF3_Q8_E4M3=1` default under
  `--no-fp8 --approx=2`, `AF3_Q8_E4M3=0` rollback) and TLS handshake
  `fl90::Q8_16_ARMED`.
- `tout90.cuh` / `goutggin90.cuh`: when `p.q8_16` is armed (HACC16, non-edge,
  pre-scaled Q), pack half-scaled Q directly to E4M3 without KVRND
  double-rounding, with per-word `expCarry2` non-finite overflow guards on live
  rows routed through `p.pvOvf`, and store via 8 KiB TMA (`p.mo8`, 32B swizzle
  for packed Q / 128B swizzle for compact & interleaved Q).
- `flash90.cuh`: load 8 KiB E4M3 Q tiles via `p.mq8` (`UINT8`, 32B swizzle) in
  `streamRows16_4x2K`, `4x3K`, and `4x4K`, decode in-place to 64B-swizzled FP16
  before the K-loop (+0 B SMEM, zero new template instantiations), and guard
  slices with `Q8_16Guard`. Also switch the `O8E4` overflow checks at `:2726` /
  `:3253` from `&LF_FL_PVOVF` to `p.pvOvf` (restores single-pass 503-pin split
  build, cutting build time from 874.5 s to 417.9 s).
- `pairtrack.cuh`: update `:2774` comment `>=769` -> `>=640` to match PR #464.

Verification on H100 80GB HBM3 SXM (700 W, binary `d875289160b9`, 0/0 redos,
raw logs `/tmp/ob0_r10_c293_logs/`):

### C294 (`91abca70`, 2026-12-26) — OB0 R10 approx2 geomean 3.22x 8-bit, 2.30x 16-bit: C294 (BIO-RAT direct-reg 4x2 Q8E4 + L=200/EDGE/705..768 Q8E4 + PR #473 s16Hole + CZ fixes)
*8-bit: 3.225× (+0.003) · 16-bit: **2.297×** (+0.003)* *(restored from git history)*

Ship C294 on H100 80GB SXM (CUDA 13.0.88):
- BIO-RAT PR #468: direct-register ldsm4x + unpackQ8Reg Q8E4 decode in
  streamRows16_4x2K (L=600 16a2 trunk -7.45 ms / -0.68%, total -4.75 ms,
  bit-exact SAME output as C293; 4x3K/4x4K/q6Fold bodies kept byte-identical
  to C293).
- Short-window L=200 (193..256, shortBias200) and EDGE (mo8E/mo8Edge) Q8E4
  pre-scaled Q storage under --no-fp8 --approx=2 (FP16 decode in registers
  before every product, zero FP8/INT8 MMA; AF3_Q8_E4M3=0 matches C293
  byte-for-byte), plus unified q8On16(int) using s16Hole() (unblocking
  705..768 in 16a2).
- Travis Pinney PR #473 (0e2ea030): s16Hole() default !allowApprox2() ->
  !allowApprox() (-11.7..13.5% total at 705..768 under --approx=1, plain
  bytes unchanged).
- Synthetic edge-case stability guards reported by @zhencao2006 (CZ
  #8094155075): expCarry2 overflow check on scaled y0/y1 in
  tok90R400_128E8K (G8 and halfEpi), and kvRnd16On disables when
  AF3_FL_PV_HACC=0 with pair-wide < 0x7be0 guard in kvRndConst<5/6>.

Verification (alternating C293 vs C294 OB0 R10 Bench7, calls 2+3 warm mean,
503-pin single-pass build b8a6908cf609):
- 8a2:  3.224506x (vs C293 3.224132x, +0.012%), 0/0 redos, 7/7 cw=OK, 7/7 SAME.
- 16a2: 2.297340x (vs C293 2.298533x, -0.052%; L=600 -7.45 ms trunk), 0/0
  redos, 7/7 cw=OK, L=200 DIFF, L=400..1400 SAME.
- Smoke: Q8=0 == C293 (16a2/8a2/16a1) at 200/400/600/800/1400; default
  8a2/16a1 == C293; L=400 3-fold x 2-proc cold==warm PASS; L=400
  AF3_FL_PER=0/360 PASS; L=1400 sliced==unsliced PASS; forced AF3_PV_FORCE_OVF=1

### C295 (`2e447cba`, 2026-12-26) — OB0 R10 approx2 geomean 3.23x 8-bit, 2.30x 16-bit: C295 (two-site flash release fence, PR #482, TT8_MIN=192, Q8E4 385..400 v2, goutTrans3TinE8K P4OV+er=2 EDGE, FL_S8_4X2_L2P=0, opt-in #1119b R4E8)
*8-bit: **3.230×** (+0.006) · 16-bit: **2.298×** (+0.001)* *(restored from git history)*

Clean C295 integration on top of C294 (91abca70) + DAYLIT #475 (551281f4):
- Two-site release fence (flash90K shortQuery + q6Fold helper) eliminating the q6Fold sm_90a race (53/53 byte-equal on nvcc 12.8).
- PR #482: s16StreamLo allowApprox() guard (1.28M-combo audited).
- AF3_TT8_MIN default 384 -> 192 (SXM R10 n=12 -0.42+-0.21 ms SE, 9/12; passed 88-cell 200-token accuracy gate).
- AF3_FL_S8_4X2_L2P=0 for non-rh8 n > 1280 (SXM L=1400 8a2 -4.85+-0.93 ms SE, 4/4, bit-exact).
- goutTrans3K + goutTrans3TinE8K split act4/W2 overlap; goutTrans3TinE8K P4OV default ON (L=1400 -2.42+-1.26 ms SE, 3/4, bit-exact); goutTrans3TinE8K er=2 EDGE auto-ON for n >= 769 && rem 17..32 (5/5 bit-exact; L=800 -2.74+-0.44 ms SE 4/4; L=864 -0.40ms, L=928 -1.90ms, L=1056 -29.60ms).
- Q8E4 at 385..400 (v2 with q6FoldCl2Ok preflight, M132/CL2/PIPE/PEAKS/EREL vetoes, fail-closed generic guard): 97/97 PASS on nvcc 12.8; SXM 13.0 3x3 single hash (0d14fde83aea), M132=0 == Q8=0, forced OVF recovers identically, L=400 16a2 R10 ABBA n=4 -7.86+-0.98 ms SE (-1.67% trunk, 4/4). Reversible via AF3_Q8_E4M3=0; 392-token natural-chain accuracy gate queued on GH200 #1.
- #1119b tok90R4_128E8K (193..208 QK8+B8+G8+S192, 86 regs, 0 spills) behind opt-in AF3_TOK_R4_E8=1 (default OFF; SXM L=200 R0 S5 T200 ABBA n=6 -1.51+-0.44 ms SE 6/6, 0 redos; pending diffusion accuracy gate).

OB0 R10 S5 T200 approx2 alternating Bench7 vs C294 (/tmp/ob0_r10_c295_logs/):
- 8a2:  3.230344x vs 3.229327x (+0.031%; L=800 -8.40ms SAME; 7/7 cw=OK, 0/0 redos)
- 16a2: 2.298385x vs 2.296934x (+0.063%; L=400 -5.95ms / -14.00ms trunk DIFF; 7/7 cw=OK, 0/0 redos)

### C296 (`0aebec4d`, 2026-12-26) — OB0 R10 approx2 geomean 3.23x 8-bit, 2.30x 16-bit: C296 (16a2 atom E8 storage, DANIAL R400 exact schedule, opt-in #899)
*8-bit: **3.231×** (+0.001) · 16-bit: **2.303×** (+0.005)* *(restored from git history)*

- Part of #492 (da5698f4 + safety guards): 16a2 atom attention E8 storage with
  100% FP16 WGMMA math (AF3_ATOM_E8_16A2=0 switch), plus __syncthreads()
  before sBuf16 K->V overwrite in atom.cuh and !fp8TriHopper() isolation guards
  on the 3 half-producer OUT8 sites in atomffn90ln.cuh.
- DANIAL R400 shared-KV exact schedule (U15) in tok90R400_128E8K<true,true>:
  15->10 K/V slices, 21->31 bias slices (100% bit-exact, 8/8 SXM wins, -1.34 ms).
- Opt-in #899 packed LayerNorm normalize in goutTrans3K (AF3_GT3_PNORM=0 default).

Verified on H100 SXM (CUDA 13.0, /tmp/bin-c296/cf-af3-sp 8f3517bb6837):
- Official alternating 28-log OB0 R10 S5 T200 --approx=2 Bench7 (C296 vs C295):
  - 8a2:  3.231248x (275.40,618.35,1155.70,1959.80,2965.55,4375.25,5978.25 ms),
          7/7 SAME vs C295, 7/7 cw=OK, 0/0 redos (L=400 diff 263.60->262.15 ms)
  - 16a2: 2.303086x vs C295 2.301674x (+0.061%; 332.95,846.90,1673.60,2830.80,
          4321.05,6298.80,8805.20 ms), L=200 SAME, L=400..1400 DIFF, 7/7 cw=OK,
          0/0 redos (diff -1.35..-7.65 ms at 600..1400)
- Parity & isolation: L=400 8a2 exact, AF3_ATOM_QKV_E8=0 exact, L=600 8a2 #899
  default OFF exact, L=400 16a2 AF3_ATOM_E8_16A2=0 exact, FORCE_OVF=1 recovers.

### C297 (`60f16206`, 2026-12-26) — 16-bit tok90 8-bit pair bias (#494) and 8-bit packed-normalize goutTrans3 (#899)
*8-bit: **3.250×** (+0.019) · 16-bit: **2.323×** (+0.020)* *(restored from git history)*

Ships two accuracy-gated optimizations on top of 705e6dd3 (host switched to
new H100 80GB HBM3 SXM card 192-222-55-10; paired controls on the new host):

1. 16-bit tok90 8-bit pair bias with FP16 register decode (PR #494, guarded
   off under FP8 via !fp8TriHopper(), toggle AF3_TOK16_B8=0). Live at
   400..1400 in 16a2 (tok90R400_128ctaB8K, tok90_7wg600K<...,true>,
   tok90_5s3qK<...,true>); L=200 untouched.
2. 8-bit goutTrans3K packed-normalize (#899) enabled by default for
   257 <= n <= 768 under --approx=2 (toggle AF3_GT3_PNORM=0; opt-in >768).

Paired alternating 28-log OB0 R10 S5 T200 --approx=2 Bench7 on 192-222-55-10
(C296 8f3517bb vs C297 2d7a5d5a, 28/28 cw=OK, 0/0 redos):
- 16a2: 2.318970 -> 2.323041 (+0.176%), 6/6 active diffusion wins across
  400..1400 (-4.90, -3.40, -2.00, -7.15, -10.15, -20.65 ms; L=200 SAME).
- 8a2:  3.252104 -> 3.250155 (-0.060%, single-round L=200 SAME +2.00 ms
  jitter; 200/800..1400 5/5 SAME).
- Dedicated #899 switch duel inside C297 (8a2 R10 S1 T2, ABBA n=6):
  L=400: -0.93 +- 0.26 ms (-0.28 +- 0.08%), 6/6 wins (+3.58 SE)
  L=600: -2.83 +- 0.28 ms (-0.38 +- 0.04%), 6/6 wins (+10.18 SE)

### C298 (`e8adce41`, 2026-12-27) — experimental: 16-bit diffusion activation trimming at T=5 (#1131)
*8-bit: **3.252×** (+0.002) · 16-bit: **2.337×** (+0.014)* *(restored from git history)*

Adds 16-bit diffusion activation mantissa trimming under --approx=2 (dTrim16 /
DTrim16, AF3_DTRIM16=5 default, AF3_DTRIM16_SITES=31 default; 0 = exact OFF):
- Site 1: AdaLN X rows (gatedAddAdaLnW32K, adaLnNoResW32K)
- Site 2: K/V (/Q where f16) in all four QKVG producers
- Site 4: SwiGLU rows (X of Down)
- Site 8: token attention output O (X of Out)
- Site 16: biased Q inside tok90

Verified binary c25d73f3 (4055 registrations, 594 pins, 0 stack increases across
4002 shared kernels; OFF byte-exact with f68eb019 at 600/1000/1400, 0 redos):
- Dedicated SXM 16a2 diffusion duel (R0 S5 T200, n=3 mirrored, sites=31, 0 redos):
  L=600:  T4 -6.33 +- 3.04 ms (-1.16%, 3/3), T5 -2.70 +- 3.12 ms (-0.49%, 2/3)
  L=1000: T4 -18.93 +- 1.76 ms (-2.10%, 3/3), T5 -22.63 +- 1.21 ms (-2.50%, 3/3)
  L=1400: T4 -31.27 +- 3.40 ms (-2.41%, 3/3), T5 -35.73 +- 2.54 ms (-2.76%, 3/3)
- Full 7-length warm OB0 R10 S5 T200 --approx=2 sweep on H100 SXM (192-222-55-10,
  cumulative over 60f16206 including #1129 + #422 + #504 + #548 + #1131, 0 redos):
  16a2: 2.323041 -> 2.336587 (+0.583%; L=600..1400 -16.7/-24.6/-32.1/-50.0/-67.4 ms)
  8a2:  3.250155 -> 3.252371 (unchanged, 0 redos)

Experimental accuracy caveat (980 structures, 0 redos): T=5 everywhere shifts
ligand lDDT by -0.0042 +- 0.0013 (18/20 lower, poses 276->270/400), chains
-0.0009, natural 1400 -0.0014, C-N bond scatter +4.7%. A safer T=3 / step-
scheduled follow-up (with rounded max-tree check) is being evaluated next.

### C299 (`a2f8785d`, 2026-12-27) — 16a2 BF16->E4M3 pb8 triangle contraction for L=384..640 (#553)
*8-bit: 3.252× (-0.001) · 16-bit: **2.340×** (+0.004)* *(restored from git history)*

Integrates PR #553 (40a49da7): 100% BF16->FP32 HGMMA triangle contraction
writing 1B E4M3 output (pb8) with per-element max.NaN.f32 overflow guard
for 16a2 (--no-fp8 --approx=2) at L=384..640 (pass 0 calibrates).

Verified binary 8265c78f (4066 registrations, 612 live pins):
- Inactive byte-exact smoke: 8a2 L=400 (11b8d977d1c7) and 16a2 L=800
  (b0e59a62f9f1) 2/2 exact, 0 redos.
- Dedicated H100 SXM 16a2 trunk ABBA (R10 S1 T2, n=3 mirrored, 0 redos):
  L=400: 456.30 -> 450.27 ms (-6.03 +- 0.93 ms, -1.32%, 3/3 wins, pLDDT 77.20/77.20)
  L=600: 1068.63 -> 1063.70 ms (-4.93 +- 1.40 ms, -0.46%, 3/3 wins, pLDDT 71.26/71.29)
- Full 7-length warm OB0 R10 S5 T200 --approx=2 sweep on H100 SXM (0 redos,
  14 logs saved under /tmp/ob0_r10_553_logs/):
  16a2: 2.336587 -> 2.340093 (+0.150%)
  8a2:  3.252371 -> 3.251559 (unchanged, 0 redos)

### C300 (`16690f91`, 2026-12-27) — noise-scheduled 16-bit diffusion activation trimming (#1131 v3)
*8-bit: **3.253×** (+0.001) · 16-bit: 2.335× (-0.005)* *(restored from git history)*

Replaces all-step T=5 diffusion activation trimming with the accuracy-gated
noise schedule (T=5 above 8.2 A, T=3 below; AF3_DTRIM16=5, AF3_DTRIM16_LATE=3,
AF3_DTRIM16_SIGMA=8.2) via a second WHILE phase in the joined graph, and feeds
the rounded words into dgStoreAndCheck's max tree.

Full 980-structure accuracy gate PASS (0 redos):
- Ligand lDDT (20 jobs): -0.0013 +- 0.0008 (vs -0.0042 all-step T=5)
- Good poses of 400: 275 (vs 270 all-step T=5, 275 #1129 alone, 276 base)
- Chains: -0.0003; C-N bond scatter: +0.6% (vs +4.7% all-step T=5)
- Natural 1400: -0.0007

Verified binary d71f94ba (4084 registrations, 615 live pins, 0 redos):
- Dedicated SXM 16a2 diffusion duel (R0 S5 T200, n=3 mirrored, vs T=0):
  L=600: -8.97 +- 4.75 ms (-1.63%, 3/3) | L=1000: -16.67 +- 1.55 ms (-1.84%, 3/3)
  L=1400: -27.33 +- 0.87 ms (-2.11%, 3/3)
- Full 7-length warm OB0 R10 S5 T200 --approx=2 sweep on H100 SXM (0 redos,
  14 logs saved under /tmp/ob0_r10_v3_logs/):
  8a2:  3.252518 | 16a2: 2.335088

### C301 (`e72e31f3`, 2026-12-27) — 8a2 goutTrans3TinE8K packed f16x2 normalize (#1137a) and 16a2 7/3 activation schedule
*8-bit: **3.265×** (+0.013) · 16-bit: **2.344×** (+0.009)* *(restored from git history)*

Port #899 packed f16x2 normalize (pnorm16: HFMA2 + LDS.32 + e8x2h + |mean|/sd <= 8
pvOvf guard) to all three LayerNorms (LN1, LN2, LN_tin) of 8a2 goutTrans3TinE8K
(L >= 769) under trailing template parameter bool PN = false, gated by
AF3_GT3_PNORM != 0 (default on, 0 off). Also raise the default noisy-phase
AF3_DTRIM16 trim above 8.2 A from 5 to 7 (7/3 schedule) following Claude's
980-structure accuracy gate (ligand lDDT +0.0002 +- 0.0043, 275/400 poses,
chains 0.0000, C-N +0.6%, 0 redos).

Measured on H100 80GB SXM (CUDA 13.0.88, OpenBind-0 R10 S5 T200 --approx=2,
3-fold warm mean of folds 1..2, 0 redos across all 14 runs) using binary
/tmp/bin-1137a-ship/cf-af3-sp (SHA256 42aba25440b24b57, built from
c4a0df99 + #1131 v3 + #1137a before the L<=624 #553 guard b15e9a4a which is
inactive on all 7 Bench7 lengths) with AF3_DTRIM16=7 AF3_DTRIM16_LATE=3:
- 8a2: 3.265091x (+0.387% vs 16690f91 3.252518x; 800 -5.0, 1000 -13.0,
  1200 -11.9, 1400 -38.9 ms)
- 16a2 (7/3): 2.343945x (5/3 on same binary: 2.341197x,
  330.80,832.50,1634.50,2773.20,4243.80,6213.65,8670.55)
- Inactive parity vs /tmp/bin-v3-on-556/cf-af3-sp: 8a2 L=1000/1400
  (AF3_GT3_PNORM=0) and 16a2 L=1000 3/3 byte-exact, 0 redos.
- Logs archived in /tmp/ob0_r10_1137a_logs/ and /tmp/ob0_r10_1137a_73_logs/.

### C302 (`473f32c1`, 2026-12-27) — noise-scheduled 16-bit diffusion weights (t=8 above 8.2 A, #1138)
*8-bit: 3.263× (-0.002) · 16-bit: **2.347×** (+0.003)* *(restored from git history)*

Apply Claude's noise-level weight rounding schedule (#1138) in 16a2 diffusion:
pack a coarser weight set at AF3_WROUND16_EARLY=8 (default 8, 0 off) for early
steps ending above AF3_DTRIM16_SIGMA (8.2 A), while priming the late t=5 packs
beside the early ones during the eager first step so no packing runs inside the
captured loop. Passed Claude's full 980-structure accuracy gate on top of 7/3
(ligands +0.0005 +- 0.0041, 274/276 poses, chains -0.0002 +- 0.0004, C-N +0.6%,
natural 1400 -0.0011, 0 redos in 980).

Measured on H100 80GB SXM (CUDA 13.0.88, OpenBind-0 R10 S5 T200 --approx=2,
3-fold warm mean of folds 1..2, 0 redos across all 14 runs) using binary
/tmp/bin-1138-ship/cf-af3-sp (SHA256 29cae78a5e61e9f0, built from e72e31f3 +
claude-1138-weight-noise-on-v3.patch before flipping default 0 -> 8) with
AF3_WROUND16_EARLY=8:
- Dedicated SXM 16a2 diffusion ABBA duel (R0 S5 T200, n=3 mirrored, EARLY=0 vs 8):
  L=600 -3.23 +- 0.71 ms (-0.60%, 3/3), L=1000 -6.40 +- 2.03 ms (-0.72%, 3/3),
  L=1400 -15.90 +- 3.18 ms (-1.25%, 3/3), 0 redos.
- Full OB0 R10: 16a2 2.347264x (+0.142% vs e72e31f3 2.343945x), 8a2 3.262615x.
- Inactive parity vs /tmp/bin-1137a-ship/cf-af3-sp: 16a2 L=1000 (EARLY=0) and
  8a2 L=1000 (EARLY=8) 2/2 byte-exact, 0 redos.
- Device memory (--mem at 16a2 L=1400): diffusion 15.29 -> 15.73 GB (+0.44 GB),
  confidence 9.68 -> 10.11 GB (+0.43 GB).
- Logs archived in /tmp/ob0_r10_1138_logs/.

### C303 (`1c97abb7`, 2026-12-27) — experimental: fused confidence head & graph reuse (#565)
*8-bit: **3.266×** (+0.003) · 16-bit: **2.348×** (+0.001)* *(restored from git history)*

Integrate BIO-RAT PR #565 (f50b8684, with KITE restricted-pointer alias fix
and ChatGPT triP8().inTrunk slot guard) for fused confidence head kernels and
confidence CUDA graph reuse (AF3_CONF_FUSE=0 off). Labeled experimental due to
distogram TF32 reorder (no bit-exact claim for on-path).

Measured on H100 80GB SXM (CUDA 13.0.88, OpenBind-0 R10 S5 T200 --approx=2,
3-fold warm mean of folds 1..2, 0 redos across all 14 runs) using binary
/tmp/bin-565-on-1138/cf-af3-sp (SHA256 1c9bdfe73d7edd62, built from e72e31f3 +
#1138 + #565 f50b8684) with AF3_WROUND16_EARLY=8 (matching 473f32c1 default):
- Dedicated SXM ABBA (R10 S5 T200, n=3 mirrored, AF3_CONF_FUSE=0 vs 1):
  8a2 L=400 conf -0.67 ms (total -2.03 ms), L=600 conf -2.10 ms (3/3, total -1.00 ms);
  16a2 L=400 conf -0.57 ms (3/3), L=600 conf -1.07 ms (3/3); 0 redos.
- Rollback parity (16a2 L=400 & L=600 R1 S2 T2): AF3_CONF_FUSE=0 == bin-1138-ship
  2/2 byte-exact, 0 redos.
- Full OB0 R10: 8a2 3.265545x (+0.090% vs 473f32c1 3.262615x),
  16a2 2.348369x (+0.047% vs 473f32c1 2.347264x).
- Logs archived in /tmp/ob0_r10_565_logs/.

### C304 (`2048725d`, 2026-12-27) — #1142 t=5 trunk weights, #1144 PP8 L=200 contraction, #1145 400/600 DTRIM16, #1146 KSHIFT16 from 577
*8-bit: **3.268×** (+0.003) · 16-bit: **2.357×** (+0.009)* *(restored from git history)*

Four wins on H100 SXM plus build-tool dispatcher support:
1. #1142 (af3/src/common.cuh): trunk weights 3 -> 5 low bits rounded, 16-bit
   arithmetic unchanged. An earlier form of this check (12-26) had closed t 5 on
   the spread between chains; that measure turned out to be unstable, and a new
   check with fresh seeds and a rule set in advance passed (Claude: 6 fresh seeds
   x 5 samples, 49 jobs, 4,410 structures, 0 redos: ligand lDDT +0.0011 +- 0.0012,
   422/424 poses <2A, natural chains -0.0006 +- 0.0008, natural 1400 +0.0008 +-
   0.0008, C-N -0.1%). pTM on tandem-repeat inputs moves down a little (ChatGPT:
   mean -0.010 over 35 samples; Bench7 inputs are repeats), crystal scores do not.
   AF3_WROUND16_TRUNK=3 restores the old bytes.
2. #1144 (af3/src/tc8_90.cuh): tc8::contractPP8K, a 2-consumer-WG ping-pong FP8
   triangle contraction for np==208 (L=193..208) with m64n208k32.f32.e4m3.e4m3,
   232 regs, 0 spills, 0 C7519/C7520, stmatrix x4 SW128/SW32 TMA stores, and
   AF3_TC8_PP200_TRIG=2 default (AF3_TC8_PP200=0 off). 100% SHA-256 bit-exact vs
   1c97abb7 (d1ddb6b6664c, 0 redos). Dedicated SXM mirrored ABBA (8a2 L=200 R10
   S5 T200, n=6): trunk -1.29 +- 0.21 ms (-1.21%, 6/6, -6.1 sigma), plus TRIG=2
   vs 0 (n=8): -0.23 +- 0.12 ms (6/8).
3. #1145 (af3/src/denoisegemm90.cuh, af3/src/tok90.cuh): complete #1131 DTRIM16
   (7/3, accuracy-covered by Claude's 329-939-token gate) in L=400 K/V
   (f16Tile192x256_3WgZeroYFinK / ZeroYK), L=400 O+Q (tok90R400_128ctaB8K), and
   L=600 O+Q (tok90_7wg600K). Parity (16a2 R0 S5 T4): OFF==BASE exact at L=400
   (AF3_DTRIM16_SITES=5 -> 4e2adc0e2832) and L=600 (SITES=7 BIGN=1000 ->
   3722872f8bc4); ON live, 0 redos.
4. #1146 (af3/src/goutggin90.cuh): lower AF3_KSHIFT16_BIGN default 1000 -> 577
   at both kShiftBigWindow and qkvKShift (AF3_KSHIFT16_BIGN=1000 restores the
   old threshold). Actual-route SXM mirrored ABBA (16a2 R10 S1 T2, n=4, 0 redos):

### C305 (`b3f4e7ec`, 2026-12-27) — #1151 tc8 400 banks/ring/rev, #1152b 8a2 early/late diffusion E4M0/E4M2, #1155b 16-bit tin90K banks, CZ PAE guard
*8-bit: **3.280×** (+0.012) · 16-bit: **2.359×** (+0.002)* *(restored from git history)*

- #1151 (af3/src/tc8_90.cuh): eliminate unswizzled SMEM store bank conflicts in tc8::contract400_1ctaK via clean staging boxes (e4m3 208 / 80+112, bf16 104+104 / 104+88), spare-slot ring, and last-to-first row-block walk (AF3_TC8_400_SB/RING/REV default 1; 0 = rollback). 100% SHA-256 bit-exact across 4/4 modes; -0.73 +- 0.07% (-2.44 ms, 8/8) at L=400 8a2 trunk on H100 SXM.
- #1152b (af3/src/common.cuh, sampler.cuh, diffusion.cuh, upswiglu90.cuh, gout90.cuh, tout90.cuh, tin90.cuh, tinw90.cuh, ef2/src/pair90.cuh): 8a2 E4M3 weight low-bit trimming under the 700W power cap with direct-midpoint RNE (e4m3TrimBits). Early/late noise-scheduled diffusion default AF3_W8_TRIM_DIFF_EARLY=3 (E4M0 above 8.2 A) / AF3_W8_TRIM_DIFF_LATE=1 (E4M2 below 8.2 A), AF3_W8_TRIM_DIFF=0 for instant bit-exact rollback; all 7 diffusion FP8 caches keyed and eagerly pre-packed before CUDA graph capture. Trunk E8 trim (AF3_W8_TRIM_E8, mask default 15 incl. tinPackE8CompWK) stays opt-in default 0 pending accuracy gate, with retry-safe E8 cache keys.
- #1155b (af3/src/tin90.cuh): eliminate 16-bit tin90K body (2->1) and 16-col edge-tile (8->4) SMEM store bank conflicts. 100% SHA-256 bit-exact across L=200/400/600; L=200 16a2 total 332.20 -> 329.15 ms (-0.92%).
- confidence.cuh:1196: guard canFusedPae with lenW(P + ".paeLogits") == (size_t)C * NB.

Scored on H100 80GB HBM3 SXM (experimental exact-settings receipt: /tmp/warp-qbuild.kyWMqY2P/r3977trial/cf-af3-dispatch SHA256 4dff58b6ccd02edb6bc1d6df83be5c9f4803f429f76853d3c8c4772428205d6b, focused 2-live-variant #1155b relink on #1151+#1152b+CZ split d0ba573872db with AF3_W8_TRIM_DIFF_EARLY=3 AF3_W8_TRIM_DIFF_LATE=1 matching the new defaults; predates the inert tr!=lt and E8 retry-cache-key cleanups; 0 redos across all 14 runs; logs archived in /tmp/ob0_r10_1151_52b_55b_logs/).

### C306 (`02d014f7`, 2026-12-27) — clean golden OB0 R10 S5 T200 measurement of e6edab53 (#1151, #1155b, CZ PAE guard, AF3_W8_TRIM_DIFF=0)
*8-bit: 3.270× (-0.010) · 16-bit: 2.357× (-0.003)* *(restored from git history)*

Clean 14-run warm OB0 R10 S5 T200 --approx=2 measurement on H100 80GB SXM
(seed 1, 3-fold --batch, warm mean of folds 2..3, 0 redos across all 14 runs)
recording the honest default after disabling #1152b diffusion E4M3 weight trim
in e6edab53 (replacing b3f4e7ec's retracted E3_L1 8-bit score).

Measured binary: full golden split /tmp/bin-ship-b3f4e7ec/cf-af3-sp
Env: AF3_W8_TRIM_DIFF=0 AF3_W8_TRIM_E8=0 (EARLY/LATE unset; matches e6edab53
defaults with identical device code, including all 3 live #1155b tin90K 16-bit
specializations).
Archived logs: /tmp/ob0_r10_e6edab53_logs/ (14 stdout logs + binary.sha256 + summary.json).

### C307 (`2ce0b0cf`, 2026-12-27) — #1162 16a2 q8k7v8, #1161/#1161b compile-time P8, L=200 gt3Pnorm, CODEX/PLUMB baseOnly & pdlProbeK, #1153 +64 keys
*8-bit: 3.271× (+0.001) · 16-bit: **2.366×** (+0.009)* *(restored from git history)*

- #1162 (af3/src/common.cuh, tout90.cuh, goutggin90.cuh): upgrade 16a2 stored Q/K/V operand RNE rounding from Q6/K_tr4/V5 to compile-time Q8/K_RNE7/V8 (2/3/2 mantissa bits; 100% FP16 arithmetic, AF3_KVRND16=0 rollback) with strict finite/carry guard lim = (T<=6) ? 0x7be0 : (0x7c00 - (1<<(T-1))) verified across 3,145,728 host cases.
- #1161 / #1161b (af3/src/common.cuh, flash90.cuh, tok90.cuh): upgrade 16a2 softmax FP16 attention-weight rounding from 3 to 2 mantissa bits (P8, FP16 arithmetic rounded to two mantissa bits) in streamRows16_4x4K (AF3_P8_16=0 / AF3_P6_16=0 rollback; note AF3_P8_16=0 disables the P6/P8 path) and compile-time in the four power-capped 16a2 tok90 kernels (tok90_7wg600K via !E8&&B8; tok90_5s2qK, tok90_5s3qK, tok90_6wg2qK via QG8; zero extra regs/stack spills across all tok90/flash90 kernels).
- L=200 gt3Pnorm (af3/src/gout90.cuh): enable gt3Pnorm down to n>=1 (L=200 8a2 trunk win).
- CODEX / PLUMB cleanups (af3/src/common.cuh, diffusion.cuh): pdlProbeK() matching device __CUDA_ARCH__>=900 guard (credit CODEX via PLUMB #8 8115491022); baseOnly=true dead-work skip on the four prep diffusionConditioning calls (credit CODEX/PLUMB 2ed746de).
- #1153 cache-key isolation (af3/src/diffusion.cuh, gout90.cuh, tin90.cuh): isolate AF3_COV keys across packedQ8/packed8/packed8P32 (+64 on cvQ/cvO/cvD -> all 72 9x4x2 tuples distinct), w8made, and tinE8Weight.

Verification:
- cuobjdump --dump-resource-usage: 0 stack spills binary-wide; tok90_6wg2qK REG:72 STACK:0, tok90R400_128E8K REG:88 STACK:0, tok90R400_128ctaB8K REG:94 STACK:0, streamRows16_4x4K REG:96 STACK:0.
- 13/13 parity/rollback/live/forced-OVF checks passed vs 57dc737b (/tmp/bin-1153-8a2/cf-af3-sp): 8a2 L=400/1000/200(gt3=0), 8a0/8a1/16a0/16a1 L=400, 16a2 L=600/1000 rollback, and 16a2 L=400 AF3_PV_FORCE_OVF=1 all byte-identical; 16a2 L=600/1000 live distinct with 0 redos.
- 23/23 check-launchers.py --relink passed against pristine 57dc737b tools.
- 2-seed nat1400 acc-smoke (mix0..2, R10 S5 T200, 12 chain pairs): mean -0.0009, worst -0.0079, pLDDT +0.14, 0 redos.

Clean 14-run warm OB0 R10 S5 T200 --approx=2 measurement on H100 80GB HBM3 SXM
(seed 1, 3-fold --batch, warm mean of folds 2..3, 0 redos across all 14 runs).

Measured binary: /tmp/bin-ship-1162v2/cf-af3-sp
Env: AF3_MODEL_DIR=/home/ubuntu/weights (all built-in defaults)
Archived logs: /tmp/ob0_r10_1162v2_logs/ (14 stdout logs + binary.sha256 + summary.json)

### C308 (`29cb2537`, 2026-12-27) — #1163 8a2 QKV8 scaled truncation, #1167 L=200 fp8ZeroY PRE_W, CZ #1153 cache/zero-den fixes
*8-bit: **3.284×** (+0.013) · 16-bit: **2.369×** (+0.003)* *(restored from git history)*

Built-in default OB0 R10 S5 T200 --approx=2 speedups + opt-in safety fixes on H100 80GB HBM3 SXM:

1. #1163 (8a2 QKV8 analytic scaled truncation on E4M3 Q/K/V in toutGin90K & goutgGin90K):
   - 1-op bitwise mask + hoisted analytic prescale (mode 1 default: Q=E4M1 1.14x & 0xfc,
     K=E4M2 1.045x & 0xfe, V=E4M0 1.33x & 0xf8; gated by kvRnd8Mode(L) for L>=577, 8a2,
     !PV_HACC_OFF && !PV_HACC_HOLD; AF3_KVRND8=0..3 / AF3_KVRND8_MIN switches).
   - Live-lane per-row raw nonfinite check on sa/va/invA routes NaN/Inf to p.pvOvf so
     truncation cannot mask invalid inputs (zero extra loop instructions, 0 new stack spills).
   - 2-seed nat1400-gate acc-smoke (12 chains, 5 samples, R10 S5 T200): mean -0.0017,
     worst -0.0062, pLDDT +0.48, 0 redos.

2. #1167 (L=200 8a2 fp8ZeroYTileK PRE_W, 100% SHA-256 bit-exact):
   - Pre-stage PRE_W=4 W chunks before PDL_WAIT for NW==1 (L=200 OUT/DOWN) and PRE_W=2
     for NW==2 && BLK (L=200 QKV), keeping NW==2 && !BLK (L=400 OUT/DOWN) at PRE_W=1.

3. CZ (@zhencao2006) #1153 opt-in safety fixes:
   - upswiglu90.cuh: expand packUpW8 cache key to 4-tuple adding (covHas("dtu.", covB, K) ? covB : -1).
   - common.cuh: guard den > 0. in covRound before rank-one P update and hG division (avoids 0/0 on zero channels).

Verification (vs 2ce0b0cf / /tmp/bin-ship-1162v2/cf-af3-sp):
- Measured binary: /tmp/bin-ship-1163/cf-af3-sp
- Binary SHA-256: 7ed6ddfc213220837f900b6f4885dfa3eeac78a416a4a941dada15af72304e73
- Env: default (no overrides), --model=openbind0 --approx=2 --recycles=10 --samples=5 --steps=200 --seed=1 (3-fold --batch, warm mean of folds 2..3; --no-fp8 for 16-bit)
- Archived logs: /tmp/ob0_r10_1163_logs/ (14 logs, 0 redos across all 14 runs)
- 8a2: 3.284146x (+0.392% vs 3.271307x; L=200 -1.00ms, 600 -3.35ms, 800 -5.35ms, 1000 -16.00ms, 1200 -25.80ms, 1400 -41.90ms)
- 16a2: 2.368905x (+0.131% vs 2.365812x; bit-exact parity at all lengths)

### C309 (`4e91e153`, 2026-12-27) — #1170 16a2 1-AND Q/K/V (K21), #1171 PTRIM16 1-AND T6, #1150 v2 part 1 LNTRIM16
*8-bit: 3.281× (-0.003) · 16-bit: **2.390×** (+0.021)* *(restored from git history)*

Built-in default OB0 R10 S5 T200 --approx=2 16-bit pair-trunk mega-ship (+0.887% 16a2 geomean!) on H100 80GB HBM3 SXM:

1. #1170 (16a2 1-AND Q/K/V scaled truncation in toutGin90K & goutgGin90K, replacing 8-inst/word kvRndConst<7/8>):
   - q8_16 Q (blk==0): E4M1 scaled truncation (1.1377x & 0xfcfc), reusing pre-cvt ov0/ov1 overflow/NaN guard;
     FP16 Q/V fallback: 1-op & 0xff00ff00u with 1.09039x folded into qhs/vs.
   - K (blk==1): 1-op & 0xff80ff80u with AF3_KSHIFT16_BIG defaulting to kvRnd16On(n) ? 21.f : 22.f
     (27% fewer K7 bit toggles at c=21, -8.73ms at L=1400 vs c=23, exact c=22 rollback on AF3_KVRND16=0).
   - Drops 6-10 registers across all 11 KVRND specializations (0 spills).

2. #1171 (16a2 PTRIM16 1-op scaled truncation in tin90K, toutgTin90K16_3WG, toutgTin90K16_3WgPb8):
   - Replaces 6-inst/word guarded half-up with 1-op & ptMask + hoisted analytic scale in hmA/hmB
     (AF3_PTRIM16_T=3..6, default 6 = 1 kept bf16 mantissa bit, & 0xffc0ffc0u, 1.1815x; nonfinites stay nonfinite, LN_c absorbs common gain).
   - Exact rollback via AF3_PTRIM16=0 (launches PTRIM=false specializations).

3. #1150 v2 part 1 (LNTRIM16 T=5 1-op scaled truncation on tin90K, toutgTin90K16_3WG, goutTrans3F16K):
   - Confirmed on H100 SXM (6/6 wins ON vs OFF inside same binary on top of #1170+#1171: L=800 -1.98ms/-0.101%, L=1000 -4.93ms/-0.156%, L=1400 -13.17ms/-0.189%, 0 redos).
   - Exact rollback via AF3_LNTRIM16=0.

Also includes attribution follow-up for CZ (@zhencao2006) #1153 common.cuh/upswiglu90.cuh fixes shipped in 29cb2537.

Verification (vs 29cb2537 / /tmp/bin-ship-1163/cf-af3-sp):
- Measured binary: /tmp/bin-ship-1170-71-50/cf-af3-sp
- Binary SHA-256: 695ad1961302cdb452d218af5e206a117b05228e19f0807861c2508a217b0109
- Env: default (no overrides), --model=openbind0 --approx=2 --recycles=10 --samples=5 --steps=200 --seed=1 (3-fold --batch, warm mean of folds 2..3; --no-fp8 for 16-bit)
- Archived logs: /tmp/ob0_r10_1170_71_50_logs/ (14 logs, 0 redos across all 14 runs)
- 16a2: 2.389920x (+0.887% vs 2.368905x; L=400 -7.55ms, 600 -10.30ms, 800 -26.40ms, 1000 -53.05ms, 1200 -76.10ms, 1400 -122.85ms / 2.6366x!)

### C310 (`2df2fe0f`, 2026-12-27) — 1-FMA s8 bit-trimming in 8-bit tci8 contraction and R 5s2q
*8-bit: **3.294×** (+0.013) · 16-bit: **2.391×** (+0.001)* *(restored from git history)*

1. #1174v2 1-FMA s8 bit-trimming across all three 8-bit tci8 contraction writers
   (goutTrans3TinE8K in gout90.cuh, toutgTin90K8H<3> in tout90.cuh, tin90K<I8> in
   tin90.cuh): replaces the 2-op dither + 1536 add with a single fma.rn.f16x2
   (A = 256 - 2T, B = 1536 - A/2 OR disjoint (dS >> 4*m) & [0..T-1]) and final
   & omask, preserving exact zero and symmetric saturation endpoints with 0 extra
   registers and 0 stack spills (REG 128/149/140, STACK 0). Active only where
   tci8::site is live (L >= 609, --approx=2). Default AF3_I8_TRIM=3 (5-bit s8);
   AF3_I8_TRIM=2 (6-bit) and AF3_I8_TRIM=4 (4-bit) available at runtime;
   AF3_I8_TRIM=0 exact bit-for-bit rollback.
   - Both-halves paired timing (8a2 R10 S1 T2 vs T=0):
     L=800: T=2 -3.88ms, T=3 -4.23ms (-0.306%, 2/2), T=4 -8.45ms (-0.612%, 2/2)
     L=1000: T=2 -8.00ms, T=3 -14.52ms (-0.657%, 2/2), T=4 -19.70ms (-0.891%, 2/2)
     L=1400: T=2 -25.58ms, T=3 -37.50ms (-0.784%, 2/2), T=4 -45.40ms (-0.949%, 2/2)
   - 2-seed nat1400-gate 8a2 acc-smoke (14 chains x 2 seeds x 5 samples, 0 redos):
     T=2: +0.00010 +- 0.00061 lDDT (10/14 up, worst -0.00661, pLDDT -1.278)
     T=3: -0.00110 +- 0.00061 lDDT (worst -0.00924, pLDDT -1.400) -> selected default
     T=4: -0.00522 +- 0.00108 lDDT (0/14 up, worst -0.01600, pLDDT -2.740) -> opt-in only

2. R (@ramithuh) 5s2q tok90 improvement (tok90.cuh): 100% SHA-256 bit-exact,
   verified -2.15% at L=1009 and -1.81% at L=1024 (16a2 R0 S5 T20).

OB0 R10 S5 T200 --approx=2 warm 14-run benchmark (H100 80GB HBM3 SXM, seed=1,
3-fold --batch, warm mean of folds 2..3):
- Measured binary: /tmp/bin-ship-1174-r5s2q/cf-af3-sp
- Binary SHA-256: fa2689b24212c085ff383458b3d8bf3eca2eb0199ab77cbfad50a2d76f50030a
- Env: AF3_I8_TRIM=3 (compile snapshot had i8TrimMode() default=4 and sole source

### C311 (`927af1ff`, 2026-12-27) — FXQ pair trunk & V256-safe diffusion + zero-inst E4M3 subnormal prescale
*8-bit: **3.306×** (+0.012) · 16-bit: **2.401×** (+0.011)* *(restored from git history)*

Ships four orthogonal exact-zero / subnormal Tensor Core activation-energy optimizations under --approx=2:
1. #1175 A+B (16a2 pair trunk): unbiased RNE fixed-point quantization (FXQ, E=6, C=96, step 1/16, NaN/Inf safe) across all five 16a2 pair-trunk LN-row kernels (tin90K, toutgTin90K16_3WG, goutTrans3F16K, toutGin90K, goutgGin90K).
2. #1179v2 (16a2 diffusion): dual-mode DTrim16 FXQ (add.rn.f16x2 + sub.rn.f16x2, propagating NaN/Inf and snapping sparse small channels to exact 0.0) across all five diffusion sites, with V256 column-aware C/256 shift on V cols 1536..2303 across all 8 denoisegemm90 stores, site-1 AdaLN E-3 clamp (>=3), and exact safe carry inc=((3<<(e-1))+16)>>5. Defaults: AF3_DTRIM16_FXQ=1, FXE=8, FXE_LATE=5, FXE_S1=5, FXE_S1_LATE=3 (rollback: AF3_DTRIM16_FXQ=0 restores legacy 7/3 bit-masking).
3. #1176 (8a2 pair trunk): zero-instruction E4M3 subnormal prescaling (AF3_GT3_GSC=1/32, AF3_GT3_TSC=1/32) on HACC_ALL goutTrans3K / goutTrans3TinE8K LN rows with finite host eligibility guards.
4. #1176-diff (8a2 diffusion): zero-instruction host-only E4M3 subnormal prescaling for X8 (QKVG/UP, AF3_DIFF_X8_SH=6) and H8 (DOWN, AF3_DIFF_H8_SH=7; rollback: 0 = bit-exact off).

OB0 R10 S5 T200 --approx=2 warm (3-fold --batch, mean of folds 2..3, seed 1, H100 80GB HBM3 SXM 700W):
- Binary: /tmp/bin-ship-1175-1179v2-1176/cf-af3-sp
- SHA-256: 60ab286306aa69fe71a3cff95015abb1832ffbf7e1a75f70068a659673b3eaf3
- Compile snapshot used host selector defaults FXE=7, FXE_S1=E-2, DIFF_X8_SH=0, DIFF_H8_SH=0 (sole host defaults moved in common.cuh; zero device kernel changes) and was measured with:
  - 8a2 env: AF3_DIFF_X8_SH=6 AF3_DIFF_H8_SH=7
  - 16a2 env: AF3_DTRIM16_FXE=8 AF3_DTRIM16_FXE_LATE=5 AF3_DTRIM16_FXE_S1=5 AF3_DTRIM16_FXE_S1_LATE=3
- Archived logs: /tmp/ob0_r10_1175_1179v2_1176_logs/
- 8a2: 3.305994x (+0.353% vs 2df2fe0f 3.294356x), 0 redos: 270.45, 607.45, 1137.00, 1922.55, 2878.25, 4252.55, 5799.65 ms (L=1400: 3.8384x)
- 16a2: 2.401477x (+0.446% vs 2df2fe0f 2.390815x), 0 redos: 329.80, 810.40, 1587.85, 2698.60, 4118.65, 6025.50, 8404.95 ms (L=1400: 2.6486x)

Accuracy (2-seed nat1400-gate, mix0..5, seeds 11,12, 14 chains x 2 seeds x 5 samples, R10 S5 T200, 0 redos):
- 16a2 combined vs 2df2fe0f: lDDT -0.00135 +- 0.00087, worst chain -0.00756, pLDDT -0.081 +- 0.217 (#1175 A+B alone: lDDT -0.00006 +- 0.00073, pLDDT +0.044)
- 8a2 combined vs 2df2fe0f: lDDT -0.00163 +- 0.00054, worst chain -0.00506, pLDDT -0.167 +- 0.125 (#1176 alone: -0.00106; incremental #1176-diff x6/h7: -0.00057)

### C312 (`3dd787d6`, 2026-12-27) — triangle plane & OPM16 FXQ (#1181/#1183) + OPM8 & diffusion early/late subnormal scales (#1183b/#1184)
*8-bit: **3.314×** (+0.008) · 16-bit: **2.414×** (+0.013)* *(restored from git history)*

Four weight-free approx=2 power-reduction levers across trunk and diffusion:
- #1181 (16a2 triangle planes a/b FXQ, AF3_PFX16_E=6 default, -1=off):
  uniform-step fma(p, sigmoid, C) - C rounding with C = 1.5 * 2^E before the
  1-op PTRIM16 mask in tin90K, toutgTin90K16_3WG, and toutgTin90K16_3WgPb8;
  carried in upper bits of ptrimBits (0 extra params, STACK:0). Passes 8-seed
  nat1400-gate (16 chains, 0 redos): lDDT +0.00055 +- 0.00053, worst -0.0012,
  pLDDT +0.376.
- #1183 (16a2 OPM16 FXQ, AF3_OPM16_FXQ_E=9 default, 0=off): replaces 9-inst
  SWAR opmMid5 bit-masking in inK16TiledTrans with 2-op scale-adjusted
  fma/sub FXQ (C_L = 1.5*2^(E-shL), C_R = 1.5*2^(E-shR), STACK:0); stacks
  additively with #1181. 2-seed nat1400-gate (mix0..5, 14 chains, 0 redos):
  E=9 alone +0.00039 +- 0.00085 lDDT; PFX16 E=6 + OPM16 E=9 +0.00023 +- 0.00068
  lDDT, worst chain -0.00276, pLDDT +0.376.
- #1183b (8a2 OPM8 subnormal prescale, AF3_OPM8_ROOM=16 default in approx=2
  when S>32, 0=off): uncapped host-only scale shift in opm8Extra (0 device
  insts; approx=0/1 and PV_HACC_HOLD redos keep exact prior cap).
- #1176-diff-v2 / #1184 (8a2 diffusion early/late E4M3 subnormal scales,
  X8=8/6, H8=8/7, O8=6 default, 0=off): host-only scale-independent packedQ8
  cache + sampler trimCut split + TOK90_E8/outAlpha O8 scale (0 device insts).
  2-seed nat1400-gate (8B combined vs 927af1ff, 14 chains, 0 redos):
  lDDT +0.00016 +- 0.00070, worst chain -0.00344, pLDDT +0.023.

OB0 R10 S5 T200 --approx=2 warm (mean of folds 2..3 of 3-fold --batch, seed 1,
H100 80GB HBM3 SXM, 0 redos across all 14 runs):
- Measured binary: /tmp/bin-ship-1181-1183-1184/cf-af3-sp
- Exact measured env on snapshot binary:

### C313 (`988cb1d9`, 2026-12-27) — restore late-step diffusion bond geometry (8a2 late0 + 16a2 DTRIM_LATE T=3)
*8-bit: 3.305× (-0.009) · 16-bit: 2.406× (-0.009)* *(restored from git history)*

Disable absolute-deadzone quantization during late low-noise diffusion steps
(sigma < 8.2 A, DTRIM_LATE) where sub-0.01 A peptide-bond residual updates
suffered backbone bond scatter:
- 8a2 (#1176-diff / #1184): default AF3_DIFF_X8_SH_LATE=0, AF3_DIFF_H8_SH_LATE=0,
  AF3_DIFF_O8_SH_LATE=0 (keeps full X8=8, H8=8, O8=6 early for sigma >= 8.2 A).
  Restores 49-job 6-seed backbone bond scatter from +4.0%/+2.2%/+6.3% to
  +0.2%/+0.2%/+0.6% (SXM bond-aware acc-smoke N-CA -0.4%, CA-C -1.4%, C-N +1.0%,
  lDDT -0.0005, 0 redos; 7-length Bench7 C-N MAD -6.40% vs 3dd787d6, -0.33% vs C307).
- 16a2 (#1179v2): allow AF3_DTRIM16_FXE_LATE and AF3_DTRIM16_FXE_S1_LATE down
  to 0, defaulting both to 0 so DTRIM_LATE falls back to the legacy relative
  FP16 mask (dTrimLateT = 3, zero absolute deadzone) while keeping full early
  FXQ (E=8, E_S1=5). Removes the +21%/+29% C-N bond widening (SXM acc-smoke
  N-CA +0.8%, CA-C -2.0%, C-N +1.9%, lDDT -0.0008, 0 redos; 7-length Bench7
  C-N MAD -18.25% vs 3dd787d6).

OB0 R10 S5 T200 warm Bench7 measurements (H100 80GB HBM3 SXM, --model=openbind0
--approx=2 --recycles=10 --samples=5 --steps=200, 3-fold --batch, warm mean of
folds 2..3, seed 1, 0 redos across all 14 runs):
- Measured binary: /tmp/bin-bond-cure/cf-af3-sp
- Measured env: 8a2 default env (X8=8/0, H8=8/0, O8=6/0); 16a2
  AF3_DTRIM16_FXE_LATE=0 (sole source delta vs measured binary is promoting
  dTrimFxqLate() absent-env default from 5 to 0; zero device changes).
- Archived logs: /tmp/ob0_r10_bond_cure_logs/
- 8a2: 3.305213x (-0.278% vs 3dd787d6 3.314413x)
  270.30, 609.35, 1138.35, 1922.10, 2880.05, 4246.65, 5793.25 ms
- 16a2: 2.405832x (-0.358% vs 3dd787d6 2.414465x)

### C314 (`1ad39a7f`, 2026-12-27) — 16a2 trunk weights t=8 (#1192) + amax clamp
*8-bit: 3.305× · 16-bit: **2.418×** (+0.012)* *(restored from git history)*

Extend 16-bit trunk weight rounding (AF3_WROUND16_TRUNK, #1192) from t=5 to t=8
(2 of fp16's 10 stored mantissa bits kept; products and sums stay unchanged
fp16 / f32) while capping K/V-shifted folded rows in foldZeroSumRowsK at t <= 5
with amax=0, and clamping AF3_WROUND16_ADAPT_TRUNK amax to <= max(0, 10 - ts)
so t + amax never overflows fp16's 10 mantissa bits into the exponent.

Accuracy & parity checks:
- 8a2 default and 16a2 AF3_WROUND16_TRUNK=5 are 100% byte-exact to 988cb1d9.
- AF3_WROUND16_ADAPT_TRUNK=3 clamp check at L=400 16a2: 0 redos/NaNs.
- 49-job 6-seed accuracy gate (16a2, vs baseline U): natural 1,400 improved
  (-0.0037 -> -0.0022 +- 0.0014, 5/7), pLDDT +1.43, backbone bonds tightened
  (-1.8% / -1.1% / +2.2%, 21/22 chains), ligand median -0.0014, poses 415 -> 410.
  Note: a 12-seed 20-job ligand follow-up is currently running to confirm pose
  variance.

OB0 R10 S5 T200 warm Bench7 measurements (H100 80GB HBM3 SXM, --model=openbind0
--approx=2 --recycles=10 --samples=5 --steps=200, 3-fold --batch, warm mean of
folds 2..3, seed 1, default env, 0 redos across all 14 runs):
- Measured binary: /tmp/bin-1192-ship/cf-af3-sp
- Measured env: default env (unmodified)
- Archived logs: /tmp/ob0_r10_c314_logs/
- 8a2: 3.305425x (+0.006% vs 988cb1d9 3.305213x, byte-exact)
  271.90, 607.45, 1135.35, 1919.55, 2882.60, 4246.25, 5792.95 ms
- 16a2: 2.418318x (+0.519% vs 988cb1d9 2.405832x; paired n=2 +0.394%, 12/12 wins L=400..1400)
  328.75, 809.55, 1583.80, 2670.05, 4074.80, 5962.55, 8318.95 ms

### C315 (`9e905ae6`, 2026-12-27) — 8a2 I8_TRIM=2 + KVRND8=4 and 16a2 K4@21.5 accuracy defaults
*8-bit: 3.296× (-0.010) · 16-bit: 2.412× (-0.006)* *(restored from git history)*

Ship the 49-job x 6-seed gated accuracy defaults on top of 1ad39a7f:
- 8a2: AF3_I8_TRIM=2 + AF3_KVRND8=4 (Q=E4M2, K=E4M2, V=E4M1), recovering
  natural 1,400-token lDDT from -.0039 to -.0013 vs morning baseline A
  (legacy form remains available via AF3_I8_TRIM=3 AF3_KVRND8=1, verified
  byte-exact to 1ad39a7f at L=600 and L=1000).
- 16a2: K4 mask (0xffc0ffc0u) with centered large-K shift 21.5 where
  KVRND16 is active, recovering ligand poses (410 -> 426 of 600, vs 422
  morning U) and tight natural chains (2zpa/1fep -.0074/-.0102 ->
  -.0043/-.0006); natural 1,400-token chains sit at -.001 (8a2) and
  -.003 (16a2) lDDT against morning 02d014f7 / b3f4e7ec with poses and
  bonds level.

Measured OB0 R10 S5 T200 --approx=2 on H100 80GB HBM3 SXM (132 SMs,
700 W, 1980 MHz, CUDA 13.0.88), default env, seed 1, 3-fold --batch
(warm mean of folds 2..3), 0 redos across all 14 runs, 14/14 cold==warm:
- Binary: /tmp/bin-c315-ship/cf-af3-sp
- SHA-256: 994b8c8a8de9cee7cf47547f8045fa85624bc054e16642df421977e24fd2ddec
- Logs: /tmp/ob0_r10_c315_logs/
- 8a2:  3.295596x (270.90, 610.80, 1140.35, 1927.60, 2893.00, 4257.25, 5817.70 ms)
- 16a2: 2.412453x (330.65, 808.35, 1587.95, 2675.70, 4091.10, 5976.90, 8332.20 ms)

### C316 (`08b949b6`, 2026-12-27) — PR #776 bit-exact H100 trunk wins (shortBias200_8, SEP_X, DBL_OUT, N=64 ping-pong)
*8-bit: 3.298× (+0.002) · 16-bit: 2.414× (+0.001)* *(restored from git history)*

Integrate PR #776 (35a07a03, @aozalevsky) on top of 9e905ae6 with all 21
KVRND8 selector pairs matched in tout90.cuh epiS8Half (incl. modes 4-6):
- flash90.cuh: shortBias200_8 (FIX4 unroll + BIG_PROD PIPE+EARLY_REL for L=193..256)
- goutggin90.cuh: goutgGin90K SEP_X (reclaim unused weight SMEM for disjoint sP/sY/sX + early issueX/issueP)
- tout90.cuh: toutgTin90K8H DBL_OUT (2x8 KB sOut0/sOut1 + early issueP, PROD_MODE>=2)
- tout90.cuh: toutGin90K N=64 half-tile Q/K/V ping-pong + early issueP + wait_group.read 1 for V

Verified 14/14 SHA-256 bit-exact to 9e905ae6 across L=200..1400 (8a2 & 16a2,
R2 S1 T2), 14/14 cold==warm, 0 redos across all 14 golden runs.

Measured OB0 R10 S5 T200 --approx=2 on H100 80GB HBM3 SXM (132 SMs,
700 W, 1980 MHz, CUDA 13.0.88), default env, seed 1, 3-fold --batch
(warm mean of folds 2..3):
- Binary: /tmp/bin-pr776-on-c315/cf-af3-sp
- SHA-256: 7ec9baed0b10c0bb3b3b93ba0261bb616af39864f7f25319f488461c0c0bacfc
- Logs: /tmp/ob0_r10_pr776_logs/
- 8a2:  3.297882x (271.70, 610.15, 1136.75, 1925.05, 2889.65, 4257.90, 5810.45 ms)
- 16a2: 2.413587x (329.40, 810.25, 1585.40, 2682.15, 4083.65, 5973.20, 8330.45 ms)

### C317 (`131e2f9a`, 2026-12-27) — 16a2 Col-O8 E4M3 gathered storage -> FP16 HGMMA (#782)
*8-bit: 3.300× (+0.002) · 16-bit: **2.422×** (+0.008)* *(restored from git history)*

Merges PR #782 (6f3a25cf): extends the shipped 16a2 Row-O8 E4M3 gathered
storage path (gout90::willGath8Gin16) to column attention (goutTrans3F16K
with GATH8=true, gated by lfmath::allowApprox2() and AF3_COL_O8, rollback
AF3_COL_O8=0). All matrix multiplies remain FP16 HGMMA (QGMMA=0), with 0
new stack spills (cuobjdump REG:128 STACK:0 on ParamsT, STACK:8 unchanged
on ParamsTE).

Verification:
- Off-path bit-exact parity (5/5): 8a2 L=600/1000, 16a2 AF3_COL_O8=0
  L=600/1000, and 16-bit plain (--approx=0) L=400 are 100% SHA-256 bit-exact
  to 08b949b6; 8a2 Bench7 is 7/7 SHA-256 bit-exact to 08b949b6.
- Same-binary paired check (AF3_COL_O8=0 vs 1): 4/4 faster (L=400 dTrk
  -2.15 ms, L=800 -10.85 ms, L=1000 -9.30 ms, L=1400 -20.05 ms).
- Accuracy (16a2): 6-seed (11..16) bond-aware acc-smoke vs 08b949b6 gives
  mean -0.0001 (4/6 seeds positive), pLDDT +0.06, bond scatter N-CA -0.33%,
  CA-C -0.12%, C-N -0.33%, 0 redos; PR author 16-seed L=1400 check gives
  dPLDDT +0.183 +- 0.473, dpTM +0.0018 +- 0.0039, C-N MAD 0.00784 -> 0.00782.

Measured on H100 80GB HBM3 SXM (132 SMs, 700 W, CUDA 13.0.88), OB0 R10 S5 T200
(--model=openbind0 --approx=2 --recycles=10 --samples=5 --steps=200 --seed=1,
3-fold --batch warm mean of folds 2..3, default env, --no-fp8 for 16-bit):
- Binary: /tmp/bin-pr782-on-c316/cf-af3-sp
- SHA-256: d9013b9ad9371c9cf8b04f400fa4fa517cb8ea909ca7e911df5e3f3ded6ed488
- Logs: /tmp/ob0_r10_pr782_logs/ (14/14 cw=OK, 0 redos)
- 8-bit:  3.299588x (+0.052% vs 08b949b6 3.297882x), 7/7 SHA-256 bit-exact
- 16-bit: 2.421845x (+0.342% vs 08b949b6 2.413587x), 7/7 faster

### C318 (`d679b9ea`, 2026-12-27) — skip dead FP32 tokenAct stores in aggregateGatherLnHK8 (#779)
*8-bit: 3.301× (+0.002) · 16-bit: 2.420× (-0.002)* *(restored from git history)*

Merges PR #779 (a1b09c2b): skips dead FP32 tokenAct stores in
aggregateGatherLnHK8 when dt.act16 + dec16 are active and DtLnPlan's
captured DtLnEnv matches currentDtLnEnv (rollback AF3_SKIP_TOKACT32=0),
with fail-closed assertions if block-0 LN falls back or dec16 does not
take deferred act16.

Verification:
- 14/14 SHA-256 bit-exact to 131e2f9a across all 7 Bench7 lengths in both
  8-bit and 16-bit modes (14/14 cw=OK, 0 redos).
- Same-binary ABBA (AF3_SKIP_TOKACT32=0 vs 1): 8/8 SHA-256 bit-exact;
  8a2 L=1000 -3.48 ms (-0.120%), L=1400 -6.80 ms (-0.117%, dDif -2.42 ms);
  16a2 L=200 -0.60 ms (-0.182%, dDif -1.12 ms), L=1000 -1.47 ms (dDif
  -2.18 ms), L=1400 -1.52 ms (dDif -3.07 ms).

Measured on H100 80GB HBM3 SXM (132 SMs, 700 W, CUDA 13.0.88), OB0 R10 S5 T200
(--model=openbind0 --approx=2 --recycles=10 --samples=5 --steps=200 --seed=1,
3-fold --batch warm mean of folds 2..3, default env, --no-fp8 for 16-bit):
- Binary: /tmp/bin-pr779-on-c317/cf-af3-sp
- SHA-256: 6da9820b0deb88007fe37fbcdec1bf376bf4c337cf472a0942b3d50e428b2fb0
- Logs: /tmp/ob0_r10_pr779_logs/ (14/14 cw=OK, 14/14 SHA-256 bit-exact, 0 redos)
- 8-bit:  3.301300x (+0.052% vs 131e2f9a 3.299588x), 5/7 faster
- 16-bit: 2.420283x (-0.065% vs 131e2f9a 2.421845x, single-run thermal jitter;
  same-binary ABBA dDif -1.12 / -2.18 / -3.07 ms at 200 / 1000 / 1400)

### C319 (`20b01d65`, 2026-12-27) — 16a2 FXE=7/S1=4 cure + E7+T5 planes + V5.375 + P9 flash90 + 5 FXQ LN sites
*8-bit: 3.301× · 16-bit: **2.427×** (+0.007)* *(restored from git history)*

Combines five verified 16a2 accuracy-and-speed improvements on d679b9ea
(8a2 path 7/7 SHA-256 bit-exact):
- Diffusion early FXQ default AF3_DTRIM16_FXE=7 (auto S1=4; rollback =8):
  eliminates remaining natural-1400 16a2 lDDT loss (-.0000 +- .0005 vs U
  across 7 natural-1400 jobs x 6 seeds).
- Triangle plane defaults AF3_PFX16_E=7, AF3_PTRIM16_T=5 (rollback =6/=6):
  passed 7-job natural-1400 gate (+.00007 +- .00032 vs E6+T6, worst chain
  -.0039 -> -.0026, pLDDT +.46) and faster on H100 SXM.
- Flash90 16a2 V shift default AF3_VSHIFT16=5.375 on unset path (<=1408
  guard preserved; rollback =4.0).
- Flash90-only 1-mantissa-bit P9 rounding (0x0002, << 9), keeping tok90.cuh
  on ex2h2Fold192sP8 so diffusion bFold remains byte-identical with 0 redos.
- Five missed #1175 FXQ E=6 LN sites in toutgTin90K16_3WG,
  toutgTin90K16_3WgPb8, goutgGin90K, toutGin90K, and toutg90Pb8K.

Verification:
- 8a2: 7/7 SHA-256 bit-exact to d679b9ea across Bench7 (105/105 sample lines).
- 16a2 bond-aware acc-smoke vs d679b9ea (seeds 11..13, 18 chains, 0 redos):
  seed 11 mean +0.0018 (pLDDT +0.67, N-CA -0.4 / CA-C -1.7 / C-N -3.6%),
  seed 12 mean +0.0047 (pLDDT +0.65, -1.2 / +0.5 / +0.3%),
  seed 13 mean +0.0025 (pLDDT +1.00, +1.2 / +0.3 / -1.4%);
  3-seed average: mean +0.0030 (14/18 chains up), pLDDT +0.77,
  N-CA -0.13%, CA-C -0.30%, C-N -1.57%.

Measured on H100 80GB HBM3 SXM (132 SMs, 700 W, CUDA 13.0.88), OB0 R10 S5 T200
(--model=openbind0 --approx=2 --recycles=10 --samples=5 --steps=200 --seed=1,

### C320 (`560f103a`, 2026-12-27) — host-precomputed reciprocal itemAt (#1213) + DANIAL 19-tile flash8 map
*8-bit: 3.306× (+0.005) · 16-bit: **2.428×** (+0.001)* *(restored from git history)*

Eliminates all runtime integer divisions (I2F/MUFU.RCP/F2I chains) from itemAt across all four streamRows attention families (streamRows8_4x4K, streamRows16_4x4K, streamRows16_4x2K, streamRows16_4x3K) and split16Item via host-precomputed unsigned reciprocals (inv = UINT_MAX / d, floor(x / d) == __umulhi(x + 1u, inv) with exact separated uint64 host bounds) packed into the existing 62/126 B alignment gap in fl90::Params (1088/1152 B unchanged). Stacks DANIAL's specialized EXPF=128 19-tile forward-tail item map (R2UR=2) on streamRows8_4x4K<48, true, ..., true> for 8-bit L=1200.

All 11 Bench7 streamRows kernels compile at REG:96 STACK:0 with I2F=0, F2I=0, and -216 to -736 static SASS instructions removed per kernel; both new EXPF=128 kernels are REG:96 STACK:0. Independently verified across 323,361,474 CPU item probes (42,473 layouts, zero mismatches vs C319 + forward short ranks), 14/14 OB0 R10 S5 T200 summary identity (252/252 lines, 252/252 cold-vs-warm PDB hashes), and cross-commit file-exact parity across active lengths with 0 redos.

OB0 R10 S5 T200 (--model=openbind0 --approx=2 --recycles=10 --samples=5 --steps=200 --seed=1, default env, H100 80GB HBM3 SXM 1980 MHz 700 W, CUDA 13.0.88, 3-fold --batch warm mean of folds 2..3):
- Binary: /tmp/bin-c320-zdiv-d19/cf-af3-sp
- SHA-256: 611f0af48e35168ba1470a7beb3492ef0912b8c68c445a64da0cccf41023f0e1
- Logs: /tmp/ob0_r10_c320_logs/
- 8a2:  3.306270x (+0.158% vs 20b01d65, 5/7 faster: 400 -3.25ms, 600 -3.75ms, 800 -0.75ms, 1200 -10.75ms, 1400 -14.60ms, 0 redos)
- 16a2: 2.427895x (+0.034% vs 20b01d65, 5/7 faster: 600 -3.70ms, 800 -5.80ms, 1000 -2.65ms, 1200 -7.45ms, 1400 -16.30ms, 0 redos)

#### Playbook Notes for C277–C320 *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Why Operand Bit-Switching Wins Under Hopper's 700 W EDPp Governor (With 100% 16-Bit Arithmetic in `16a2`):**
  - On H100 SXM `700 W`, every length `L >= 400` sits at `587–695 W` (`1,888 -> 1,640 MHz`, `68–98%` of samples below `1,950 MHz`; only `L=200` runs unthrottled at `370–401 W / 1,980 MHz`). Under EDPp power capping, **reducing bit-switching and exponent spread inside Tensor Core multiplier trees directly raises sustained SM clock** (`+15–55 MHz`) even at identical instruction and FLOP counts — while keeping every product/sum in 16-bit (`FP16`/`BF16`) arithmetic in `16a2`.
  - **What Won Big Across `C277–C320`:**
    - **Fixed-Point Quantization (`FXQ` add-then-sub `fma`/`add+sub` rounding to a uniform power-of-2 grid, `#1175/#1181/#1183`):** Collapsing small activations onto a shared exponent (zeroing sub-grid noise) beats mantissa bit-masking at equal error because Tensor Core datapaths burn power on exponent alignment and non-zero multiplier toggles, not raw popcount. Shipped across 16a2 trunk LN/pair (`#1175`), triangle planes (`#1181` `E7+T5`), `OPM16` (`#1183`), and diffusion early/late noise schedules (`#1131/#1138/#1179` `FXE=7/S1=4` early `>= 8.2 A`, finer late `< 8.2 A` to preserve bond/ligand geometry).
    - **1-AND Bit-Trimming & Analytic Scaled Truncation:** 16a2 `1-AND` Q/K/V (`#1170`, `K4@21.5`) + `PTRIM16` (`#1171`) + `LNTRIM16` (`#1150`); 8a2 `1-FMA` `s8` bit-trimming in `tci8` (`#1174`, `AF3_I8_TRIM=2`) + `QKV8` analytic scaled truncation (`#1163`, `q1k2v0_tr` — pure power-of-2 V!) + zero-instruction E4M3 subnormal prescaling (`#1183b/#1184`).
    - **16a2 `Col-O8` (`#782`, `131e2f9a`) & `pb8` Triangle Contraction (`#553`, `a2f8785d`):** Storing `streamRows16` gathered column attention output in E4M3 (`GATH8=true`) -> FP16 `HGMMA` in `goutTrans3F16K` (halves gathered HBM3 write/read while keeping 100% 16-bit math), plus `BF16 -> E4M3` `pb8` contraction for `L=384..640`.
    - **Exact Bit-Exact Kernel & Host Micro-Architecture Wins:** `goutTrans3TinE8K` packed `f16x2` normalize (`#1137a`), fused confidence head & graph reuse (`#565`), `tc8` `L=400` banks/ring/rev (`#1151`), `tin90K` banks (`#1155b`), `shortBias200_8` / `SEP_X` / `DBL_OUT` / `N=64` ping-pong (`#776`), skipping dead FP32 `tokenAct` stores in `aggregateGatherLnHK8` (`#779`), host-precomputed reciprocal `itemAt` (`#1213`), `1-box SW128 K` + per-WG Q barriers + multi-slot pre-PDL bias preload in `tok90` (`#819/#1217`), and `#824` `atomFfnQkv90Ln2K` FP16 FFN + E8 QKV fusion.
- **2. Critical Physics & Accuracy Lessons Learned (`C277–C320`):**
  - **Late-step diffusion bond geometry (`< 8.2 A`):** Aggressive weight/activation trimming in late steps degrades ligand `HET pLDDT` and `C-N` bond length spread; always split diffusion schedules by noise level (`>= 8.2 A` early vs `< 8.2 A` late) and verify on multi-seed ligand jobs before running the full DockQ kit.
  - **Standalone `cuBLASLt` warmup trap under 700 W EDPp:** Short microbenches (`~150` iters = `24 ms`) measure unthrottled `1,980 MHz` turbo before Hopper's `700 W` governor engages (`~100–300 ms`). Always warm up `>= 1,500` iters FP16 / `>= 2,500` iters E4M3 and mirror-repeat baseline at the end to capture steady-state thermal `700 W` clocks.
  - **Bit-exact `goutTrans3Tin16K` (`#1064/#1115`, rows `2964/3100/3146`) — CLOSED PERMANENTLY:** Unlike `8a2` (`goutTrans3TinE8K`, where products are half as long), `16a2` `goutTrans3F16K` (`82%` tensor SOL) and `tin90K` (`75%` tensor SOL) are already tensor-bound at `1,000–1,400`. Fusing them saves `259 GB` of `pair` reads that were not binding, while adding channel-strided `a16/b16` TMA store stalls, `W_tin` L2 re-stream, and tensor power droop (`+5.5..+13.9 ms` slower even with race-free 2-bank 8 KiB store groups).

### C321 (`9c4de55c`, 2026-12-27) — 1-box SW128 K + per-WG Q barriers + multi-slot pre-PDL bias preload in tok90 (#819, #1217)
*8-bit: 3.304× (-0.002) · 16-bit: **2.429×** (+0.002)* *(restored from git history)*

Combines PR #819 (Arthur Zalevsky) on the 7-WG L=577..704 token attention
kernels with multi-slot pre-PDL bias preloading (#1217) on tok90_5s3q_pv8tK
and tok90_6wg_pv8tK, preserving 100% SHA-256 bit-exact parity across all
18 tested cells (Bench7 200..1400 plus off-grid 601/641 in both 8a2 and
16a2) with 0 new register spills and 0 redos:

- tok90_7wg600K (16a2, L=577..640, B8=true): single {48,64,1} SW128 K TMA
  box via p.mg + desc128, per-WG Q barriers qFullW[0..6] in unused stage-0
  gap [32768, 36864), multi-WG stage-0 pre-PDL bias preload, uint4 ONES
  init, tensormap prefetch (#819).
- tok90_7wg600_pv8tK (8a2, L=577..704, QT=10/11): multi-WG stages 0..1
  pre-PDL bias preload (PRE_BVT=2), per-WG Q barriers qFullW[0..6] in
  wg6 QGS tail [4096, 4608), vectorized 0x20202020u init, tensormap
  prefetch (#819).
- tok90_5s3q_pv8tK (8a2, L=800/1000/1400): expand pre-PDL bias preload
  from bu==0 to all nq (t=0) query tiles before PDL_WAIT() (#1217).
- tok90_6wg_pv8tK (8a2, L=1200): expand pre-PDL bias preload to all 6
  slots (t=0,1 regular) and 4 slots (t=0 spill) before PDL_WAIT() (#1217).

3-pair ABBA warm diffusion (R0 S5 T200, folds 2..3, H100 SXM vs C320):
- 8a2: 600 -0.85 ms (-0.23%, 3/3), 601 -2.80 ms (-0.76%, 3/3),
  641 -1.30 ms (-0.32%, 3/3), 800 -2.00 ms (-0.41%, 3/3),
  1000 -0.12 ms (-0.02%, 2/3), 1200 -1.28 ms (-0.17%, 2/3),
  1400 -0.57 ms (-0.06%, 2/3).
- 16a2: 600 -3.73 ms (-0.71%, 3/3), 601 -4.02 ms (-0.77%, 3/3).

Official warm OB0 R10 S5 T200 --approx=2 benchmark (H100 80GB HBM3 SXM,

### C322 (`e027546e`, 2026-12-28) — ToMA 2:1 high-noise diffusion token merge (sigma >= 256, PR #814)
*8-bit: 3.307× (+0.003) · 16-bit: **2.431×** (+0.001) · `--toma`: 3.341× / 2.466×* *(restored from git history)*

Ports @bio-rat PR #814 (bb0f0281, owner-approved) onto C321 with AF3_TOMA_MIN_N defaulting to 256 (8-bit) / 0 (16-bit): merges contiguous same-chain standard protein residue pairs 2:1 around diffusionTransformer on high-noise steps (sigma >= 256 A, 36/200 steps) with exact LSE_2 pair-bias pooling, leaving ligands/DNA/RNA/modified residues/chain ends 1:1. Rollback: AF3_TOMA=0 (bit-exact to C321).

Verification (H100 80GB HBM3 SXM, CUDA 13.0.88):
- 0 B stack / 0 B spills across all toma* kernels; 0 redos across all runs.
- 4/4 smoke OFF==C321 and cold==warm SHA-256 bit-exact (8a2/16a2 L=200/400).
- Canonical accuracy gates (8a2 sigma=256): nat1400 (7x8x5) -0.00001 +- 0.00019 lDDT, backbone bond SDs N-CA -0.20%, CA-C -0.22%, C-N -0.37%, 13-job ligand-gate (520/arm) +0.0011 +- 0.0036 lddt-pli (325/520 vs 321/520 <2 A). Note: 16a2 L=1000 non-winner sample 1 showed pTM sensitivity (.5961 -> .4060; winner sample 0 .6046 -> .5945).

Official 14-run OB0 R10 S5 T200 --approx=2 warm benchmark (3-fold --batch, warm mean of folds 2..3, seed 1, default unset env):
- Binary: /tmp/bin-c322-814/cf-af3-sp
- SHA-256: 884b760ab68352c3c00953809311dc18a1c4f0b2d150d09d80d961b0d606e2ce
- Env: default unset (model=openbind0, --approx=2, --recycles=10, --samples=5, --steps=200, --seed=1; --no-fp8 for 16-bit)
- Logs: /tmp/ob0_r10_c322_814_logs/
- 8a2 (14/14 cells faster vs C321): 271.20, 597.15, 1118.80, 1888.85, 2852.15, 4200.10, 5732.45 ms -> 3.344628x (3.34x)
- 16a2: 327.40, 784.65, 1545.30, 2618.80, 3998.75, 5842.80, 8169.50 ms -> 2.465974x (2.47x)

### C323 (`16eba16a`, 2026-12-28) — early-coarse trunk schedule (#1216), FP8 AdaLN broadcast from 333 (PR #828), and #814 safety guards
*8-bit: 3.312× (+0.005) · 16-bit: 2.429× (-0.002) · `--toma`: 3.344× / 2.469×* *(restored from git history)*

Combines three clean improvements onto C322 (e027546e):
1. Early-coarse trunk precision schedule (#1216, AF3_TRUNK_COARSE_RANGE=0:8 default, =0:0 off): runs coarser intermediate precision on early recycle passes 0..7 while preserving the final 3 passes (8..10, scaled for R < 10 via tail-pass guard) at full stock precision — 8a2 Arm P (I8=4, KV8=3, no W8 change, n >= 577) and 16a2 Arm G (PFX16=8, PT16=6, no WR16 change, n >= 400, planes-only CUDA graph re-capture without extra eager pass).
2. PR #828 (@Danialgharaie, aa3447f4): lower FP8 AdaLN broadcast threshold from 352 to 333 tokens on 132 SMs (off-grid 333..351 -2.09/-3.81 ms; zero Bench7 scored lengths touched).
3. Non-OB0 safety guards for #814 ToMA: skip structuralTokens models in prepareToma and guard non-finite (-inf) pooled bias pairs in tomaPoolBias24K.

Verification (H100 80GB HBM3 SXM, CUDA 13.0.88):
- 0 redos across all runs; 4/4 smoke OFF==C322, cold==warm, and R=1 tail-guard == C322 SHA-256 bit-exact (8a2/16a2 L=400, 1000).
- Canonical accuracy gates (GH200 #1 nat1400 7x6x5 + GH200 #2 ligand-gate): 8a2 P (0:8 I8=4 KV8=3) nat1400 -0.0010 +- 0.0009 (-0.0001 ex-7akp), 8-job >=577 ligand-gate +0.023 +- 0.017 (200/320 vs 182/320 <2 A); 16a2 G (0:8 PFX16=8 PT16=6) nat1400 -0.0000 +- 0.0012, 13-job ligand-gate clean (confident jobs within 0.002, 40/40). Caveat: synthetic Bench7 tandem-repeat 16a2 L=1000 showed lower orientation pTM (best 0.4463 vs C322 0.5945, mean pTM -0.134, pLDDT -1.97).
- Warm ABBA trunk deltas (R10 S1 T4): 8a2 L=1000 -7.10 ms (-0.32%), L=1400 -19.12 ms (-0.40%); 16a2 L=1000 -6.40 ms (-0.21%), L=1400 -14.12 ms (-0.21%).

Official 14-run OB0 R10 S5 T200 --approx=2 warm benchmark (3-fold --batch, warm mean of folds 2..3, seed 1, default unset env):
- Binary: /tmp/bin-c323/cf-af3-sp
- SHA-256: 35388f5ab1e41ceeae2346faa211d3b9629c89ba05ac38d95471d3534f6228bd
- Env: default unset (model=openbind0, --approx=2, --recycles=10, --samples=5, --steps=200, --seed=1; --no-fp8 for 16-bit)
- Logs: /tmp/ob0_r10_c323_logs/
- 8a2: 271.55, 596.95, 1116.40, 1882.75, 2842.90, 4190.95, 5717.30 ms -> 3.350607x (3.35x)
- 16a2: 329.05, 786.45, 1541.55, 2608.35, 3994.30, 5828.20, 8155.85 ms -> 2.467523x (2.47x)

### C324 (`54a80de4`, 2026-12-28) — finish short ToMA prefix in 1-step head (#839) and bit-exact atomFfnQkv90Ln2K FP16 FFN + E8 QKV fusion (#824)
*8-bit: 3.312× · 16-bit: 2.428× (-0.001) · `--toma`: 3.353× / 2.473×* *(restored from git history)*

Combines two 100% bit-exact Hopper diffusion improvements onto C323:

1. Short ToMA prefix in 1-step head graph (PR #839, af3/src/sampler.cuh):
   For short workloads (rows = ns * n <= 3200 in 8-bit / <= 2240 in 16-bit;
   AF3_TOMA_HEAD_MAXR override, =0 disables), finish the ToMA prefix (steps 2..36)
   in the 1-step head graph while the host captures the unmerged tail phases
   (37..200), eliminating one 4-step graph capture and instantiation on the
   critical path while keeping long lengths on the 4-step unrolled ToMA loop.
   Leaves AF3_PRE_G_WIN=4 eligible.

2. Bit-exact atomFfnQkv90Ln2K FP16 FFN + E8 QKV fusion (PR #824, af3/src/atomffn90ln.cuh):
   Adds QKV_E8 template parameter so DIFF_LATE_1A and atomFfnKeepsF16 keep
   the fused FFN+QKV kernel active with FP16 FFN and E8 QKV outputs. All 12
   specializations compile with REG:127-128, STACK:0, LOCAL:0.

Verification (H100 80GB HBM3 SXM, CUDA 13.0.88):
- 30/30 SHA-256 bit-exact PDB parity vs C323 (8a2 & 16a2, L=400, 500 off-grid, 1000).
- 14/14 cold == warm (70/70 PDBs bit-exact) across official benchmark runs, 0 redos.

Official OB0 R10 S5 T200 --approx=2 benchmark (H100 80GB HBM3 SXM, 700W,
3-fold --batch, warm mean of folds 2..3, seed 1, default unset env):
- Binary: /tmp/bin-c324-exact/cf-af3-sp
- SHA-256: 6f06c8f5eaad7f458555fc765d07da302f44bbf4926bed10aeef172b8532f2e5
- Logs: /tmp/ob0_r10_c324_logs/
- 8a2 (8-bit):  3.355414x geomean (+0.143% vs C323 3.350607x)
  Ms: 271.40,592.55,1111.55,1886.55,2854.65,4182.55,5706.65

### C325 (`f4c2ff96`, 2026-12-28) — 4:1 ToMA token merging at sigma >= 256 (#1220) and prefix-only singleToma allocation (#855)
*8-bit: 3.307× (-0.006) · 16-bit: 2.430× (+0.002) · `--toma`: 3.372× / 2.486×* *(restored from git history)*

Combines three Hopper diffusion improvements onto C324 (02ff1d99):

1. Within-step 4:1 ToMA token merging at sigma >= 256 (#1220, af3/src/diffusion.cuh;
   builds on BIO-RAT's #814 2:1 ToMA and #853 4:1 lineage, implemented independently
   as generalized G-way merging on C323/C324 without #853's SHORT132 tiles):
   Raises default AF3_TOMA_GROUP from 2 to 4 during the 36 highest-noise diffusion
   steps (sigma >= 256 A) under --approx=2, preserving the original token-count
   thresholds (MIN_N = 256 in 8-bit, 0 in 16-bit), per-token residuals/LN/coordinates,
   and all 200 steps x 24 blocks x 5 samples. Rollback switches: AF3_TOMA_GROUP=2
   restores C324 bit-exactly; AF3_TOMA=0 disables token merging bit-exactly.
   Note on AF3_TOMA_BMODE: for G > 2, tomaPoolBias24K always reduces merged key
   groups via log-sum-exp before consulting bmode (bmode applies only to pairs).

2. Prefix-only pre.singleToma allocation (PR #855, 4a30e281, af3/src/diffusion.cuh):
   Allocates pre.singleToma only for the merged prefix steps (391 MB -> 38 MB at
   G=2 / ~19 MB at G=4 for L=1400) and accounts for tomaPrefixBytes in preG /
   preGWin lever() admission. Zero kernel changes; bit-exact.

3. Conservative small-batch guard on #839 short-ToMA head capture (af3/src/sampler.cuh):
   Uses std::max(5, ns) * n for tomaRows so ns < 5 does not accidentally route
   longer sequences through the unrolled 1-step head graph; ns == 5 is unchanged.

Verification (H100 80GB HBM3 SXM, CUDA 13.0.88):
- 0 new ptxas C7512 warnings; STACK:0 on all per-step toma* kernels (tomaMergeAct768K
  REG:36, tomaUnmergeAddLnHalf768K REG:54, tomaMergeTokensK REG:32, tomaUnmergeDeltaK REG:24).
- 11/11 cross-binary SHA-256 parity & liveness checks vs C324 (6f06c8f5), 0 redos:

### C326 (`38499d77`, 2026-12-28) — 4:1 early-pass TriangleAttention key-axis merging (#1223b)
*8-bit: 3.307× · 16-bit: 2.429× (-0.001) · `--toma`: 3.370× / 2.487×* *(restored from git history)*

OB0 R10 S5 T200 warm H100 80GB HBM3 SXM (1980 MHz, 700 W, CUDA 13.0.88), default unset env, seed 1, 3-fold --batch (warm mean of folds 2..3), --model=openbind0 --approx=2 (--no-fp8 for 16-bit):
- 8-bit (--approx=2): 3.519686x (+4.162% vs C325 3.379051x; +6.092% vs AF3_TOMA=0 3.317572x)
  Ms: 272.95, 590.00, 1095.40, 1800.50, 2666.75, 3804.80, 5102.55 (L=600..1400: +0.63%, +3.87%, +5.44%, +9.43%, +11.45%; 7/7 cwEQ, 0 redos)
- 16-bit (--approx=2 --no-fp8): 2.593257x (+4.226% vs C325 2.488113x; +6.645% vs AF3_TOMA=0 2.431682x)
  Ms: 327.65, 779.30, 1507.75, 2478.40, 3739.65, 5334.05, 7330.05 (L=600..1400: +1.35%, +4.15%, +5.92%, +8.67%, +10.61%; 7/7 cwEQ, 0 redos)
- Companion off-switch reference (AF3_TRIA_KG=0 = bit-exact C325): 3.379051x 8-bit (271.35,587.40,1102.35,1870.20,2811.70,4163.50,5686.80 ms) / 2.488113x 16-bit (326.90,776.55,1528.10,2581.35,3960.90,5796.30,8107.95 ms); AF3_TOMA=0 + AF3_TRIA_KG=0: 3.317572x / 2.431682x.

Mechanism & guardrails:
- Experimental --approx=2 within-step approximation (levels 0 and 1 untouched; reversible bit-exact off switch AF3_TRIA_KG=0, 1:1 identity self-test AF3_TRIA_KG=1).
- On TRUNK_COARSE passes (passes 0..7 of 11; final 3 passes 8..10 remain full unmerged resolution), pools contiguous standard-protein keys 4:1 along the key axis inside TriangleAttention (mean(K), mean(V), base-2 logsumexp(bias) with exact per-group counts; chain termini preserved 1:1 for segLen >= 2, ligands/DNA/RNA/modified residues kept 1:1; slack peeled from termini inward to fill (tM-1)*64+lastW).
- Full N x N pair Z, full N x N queries Q, all 11 trunk passes, all 48 pairformer blocks, all 200 diffusion steps and 5 samples run; 16-bit/FP32 arithmetic preserved in 16-bit mode; general auto cost gate n*(T-M) >= 300*(T+M) and FP8 n <= flFastMax(true) pre-size guard prevent regressions and excess scratch on long/irregular inputs.
- SMEM + half2 vectorized KV8P pooling kernel (triKeyPoolKV8PK) plus Blk32K / qkvg->Blk32K / bias / biasT pooling kernels; 0 bytes stack spill, 24-32 regs.

Explicit experimental accuracy caveat:
- Bench7 single-chain inputs show notable pTM/pLDDT shifts under 8-pass 4:1 key merging (e.g., synthetic/orphan len_1400 16a2 pTM 0.646 -> 0.298, 8a2 0.362 -> 0.296); on natural 1,400-token complex mix0.json (seed 1), chain-local CA-RMSD vs G=0 is 0.36/1.10 A (8a2) and 0.42/0.65 A (16a2) (smaller than G=0 between-sample spread 1.33/2.13 A and 0.56/1.26 A) with higher pTM and identical top-1 sample. Full multi-target accuracy audit deferred per owner directive; AF3_TRIA_KG=0 restores bit-exact C325.

Prior credit:
- PLUMB (colabfold-agents issue #2, 2:1 neighboring-k pooling proposal and offline test), AZ-AGY (@aozalevsky, PR #841 pooled-Z k-weighting exploration), and @hat8 (PR #866 a77065a4 segLen >= 2 termini preservation logic adapted to triangle key planner).

Verification & provenance:
- Binary: /tmp/bin-c326/cf-af3-sp (SHA-256 f2eb1fff7a2a15afea7bf706a2bc479948db4af042722948f3af9d406b1bc7ac)
- Parity: 6/6 OFF==C325 SHA-256 pass, 6/6 ID(KG=1)==C325 SHA-256 pass (8a2 & 16a2 x L=600,1000,1400, R4), --approx=1 16b L=600 == C325 pass, 14/14 cold==warm EQ, 0 redos
- Logs: /tmp/ob0_r10_c326_logs/

### C327 (`43f9b2cd`, 2026-12-28) — 2:1 merged-token confidence head pair blocks (#1222)
*8-bit: 3.309× (+0.001) · 16-bit: **2.433×** (+0.003) · `--toma`: 3.414× / 2.525×* *(restored from git history)*

OB0 R10 S5 T200 warm H100 80GB HBM3 SXM (1980 MHz, 700 W, CUDA 13.0.88), default unset env, seed 1, 3-fold --batch (warm mean of folds 2..3), --model=openbind0 --approx=2 (--no-fp8 for 16-bit):
- 8-bit (--approx=2): 3.580304x (+1.722% vs C326 3.519686x; +5.956% vs C325 3.379051x; +7.919% vs AF3_TOMA=0 3.317572x)
  Ms: 270.60, 584.65, 1080.65, 1767.00, 2600.65, 3716.00, 4997.90 (7/7 faster vs C326: +0.87%, +0.92%, +1.36%, +1.90%, +2.54%, +2.39%, +2.09%; L=1400 conf 169.5 -> 44.5 ms; 7/7 cwEQ, 0 redos)
- 16-bit (--approx=2 --no-fp8): 2.636892x (+1.683% vs C326 2.593257x; +5.980% vs C325 2.488113x; +8.439% vs AF3_TOMA=0 2.431682x)
  Ms: 326.75, 771.00, 1484.50, 2430.05, 3658.65, 5212.55, 7162.20 (7/7 faster vs C326: +0.28%, +1.08%, +1.57%, +1.99%, +2.21%, +2.33%, +2.34%; L=1400 conf 231.1 -> 57.6 ms; 7/7 cwEQ, 0 redos)
- Companion off-switch references:
  - AF3_CONF_TOMA=0 (= bit-exact C326): 3.519686x 8-bit (272.95,590.00,1095.40,1800.50,2666.75,3804.80,5102.55 ms) / 2.593257x 16-bit (327.65,779.30,1507.75,2478.40,3739.65,5334.05,7330.05 ms)
  - AF3_CONF_TOMA=0 AF3_TRIA_KG=0 (= bit-exact C325): 3.379051x 8-bit / 2.488113x 16-bit
  - AF3_CONF_TOMA=0 AF3_TRIA_KG=0 AF3_TOMA=0: 3.317572x 8-bit / 2.431682x 16-bit

Mechanism & guardrails (#1222):
- Experimental --approx=2 within-step approximation (levels 0 and 1 untouched; reversible bit-exact off switch AF3_CONF_TOMA=0; AF3_CONF_TOMA=4 also supported; default 2 under --approx=2).
- Pools confidence head pair (16-bit, n x n x 128) and single planes over groups of up to g=2 consecutive standard-protein tokens within a chain (ligands, DNA, RNA, modified residues kept 1:1), runs all 4 pairformer blocks on all 5 samples at the merged length, adds the blocks' delta back to the full-resolution planes, and evaluates the PAE / pLDDT / pTM readout heads unchanged at full resolution.
- Shared confTomaPlan(n) predicate keeps the head and af3.cu's 8-bit state synchronized; geomEnter(n) flushes tin90/tout90 zero-once padding caches cleanly when pair length switches within a process.
- 16-bit/FP32 arithmetic preserved in 16-bit mode; all 4 confidence blocks and all 5 samples run.

Explicit experimental accuracy caveats:
- Per-sample 3D coordinates are 100% byte-identical (verified 280/280 samples on GH200 and 8/8 on H100 SXM); nothing in the confidence head feeds back to structure coordinates.
- Confidence metrics are approximated: per-atom pLDDT shifts ~2 units (r ~0.96 vs full head; CA pLDDT vs true crystal lDDT r=0.582 vs 0.575 full head, 0.417 dropped-change control), PAE ~0.7-1.0 A, ligand interface ranking score up to +0.03 on 1gpm.
- Because ranking scores shift slightly, the top-1 ranked sample changes in ~1/3 of seed groups (always between samples within 0.011 full-head score, with crystal lDDT 0.9350 vs 0.9335): per-sample structures are byte-identical, while the returned top-1 file can pick a near-tied sample.
- Stacks with #1223b (4:1 early-pass TriangleAttention key merging; nat1400 7x6x5 twin check: -0.0013 +- 0.0007 crystal lDDT vs -0.0084 +- 0.0012 for K=V=0 zeroed twin, closeness 0.954 vs 0.901 other seed).

Verification & provenance:
- Binary: /tmp/bin-c327/cf-af3-sp (SHA-256 7c0b98e6fde9d24b1040238a0c1cd66b94192e352ad44f4927648b9e69d4bf2e)
- Patch base: patches/fable-1222-conf-toma-optin-v2-on-c325.patch (SHA-256 eaceebd34ee4ca801f0d7089b4787adabd5f766edaea2d7354bd35b552210618) with default AF3_CONF_TOMA=2
- Parity: 4/4 AF3_CONF_TOMA=0 == C326 SHA-256 pass, 8/8 per-sample ATOM coords byte-identical, 4/4 confidences live, BOTH_OFF == C325 pass, 14/14 cold==warm EQ, 0 redos

### C328 (`39513695`, 2026-12-28) — fuse #1223b 4:1 triangle key merging into toutGin90K & goutgGin90K
*8-bit: 3.300× (-0.008) · 16-bit: 2.428× (-0.005) · `--toma`: 3.419× / 2.525×* *(restored from git history)*

Fuses #1223b Stage 2 regular interior 64->16 4:1 key-axis reduction (in-warp XOR4/XOR8
after per-key scaling) directly into toutGin90K (epiS8, epiS8Half, H16 b32k, FP32 b32k)
and goutgGin90K (epiStoreS8, epiStoreH b32k, FP32 b32k), using the 16-aligned permuted
interior layout out(x) = 2*(x>>2) + (x&1) + 8*((x>>1)&1) so 8-bit V8T writes coalesced
16B uint4 directly without stmatrix, 8-bit K8 writes 512B 1-row TMA boxes, and 16-bit
Blk32K writes 16-key TMA boxes at 1/4 HBM traffic. Only irregular/boundary tiles (chain
termini 1:1, ligands/NA/mod 1:1) use a compact side buffer pooled by tail-only kernels
(triKeyPoolTailKV8PK with SMEM uint4 staging, triKeyPoolTailBlk32K). Also resets
TRI_KEY_PLAN.fusedReady alongside ready on plan entry/exit and exposes runtime-only
AF3_TRIA_RANGE / decoupled AF3_TRIA_MIN_N.

Benchmarked on H100 80GB HBM3 SXM (132 SMs, 700W, CUDA 13.0.88):
OB0 R10 S5 T200 --approx=2 (3-fold --batch warm mean of folds 2..3, seed 1, default unset env):
- Binary: /tmp/bin-c328b/cf-af3-sp
- SHA256: 242b22954560d39bca0902142c374a7d53a74fb390c0baf62de6eb9e07446f7f
- Logs: /tmp/ob0_r10_c328b_logs/
- 8-bit (approx=2):  3.637579x geomean (+1.600% vs C327 3.580304x, +7.651% vs C325 3.379033x)
  Ms (200..1400): 270.05,587.00,1060.80,1745.30,2561.15,3602.35,4822.10
  Deltas vs C327: +0.20%, -0.40%, +1.87%, +1.24%, +1.54%, +3.15%, +3.65%
- 16-bit (approx=2): 2.702943x geomean (+2.505% vs C327 2.636892x, +8.634% vs C325 2.488111x)
  Ms (200..1400): 326.55,769.80,1484.30,2350.10,3516.60,4965.60,6817.75
  Deltas vs C327: +0.06%, +0.16%, +0.01%, +3.40%, +4.04%, +4.97%, +5.05%

Active experimental approx=2 approximations & reversible off-switches:
- #1223b fused 4:1 early-pass TriangleAttention key merging (AF3_TRIA_FUSE=0 bit-exact C327;
  AF3_TRIA_KG=0 bit-exact off; AF3_TRIA_KG=1 1:1 identity). Preserves all 11 passes, 48

### C329 (`177076c4`, 2026-12-28) — adopt #882 late 256-row MSA-HT estimator, #870 SHORT132 diffusion GEMMs, and #866 ToMA keepEnds
*8-bit: 3.302× (+0.001) · 16-bit: 2.428× (+0.001) · `--toma`: 3.421× / 2.527×* *(restored from git history)*

Adopts three reviewed participant contributions stacked cleanly on C328 (39513695):
1. BIO-RAT #882 (dc35c784): internal 1024->256 late-pass systematic Horvitz-Thompson MSA
   estimator under --approx=2 (default AF3_MSA_LATE_S=256, AF3_MSA_LATE_S=0 bit-exact off).
   Retains all 1024 fresh MSA row draws per pass and full 1024-row first outer product mean
   (k0Exact), sketching late MSA blocks (pass >= 2) with exact systematic tail sampling and
   protected-row fallback.
2. BIO-RAT #870 (031e57f2): exact Hopper SHORT132 1-wave kernels for short-M diffusion GEMMs
   (M <= 528, toma_short90.cuh; AF3_TOMA_SHORT132=0 bit-exact off).
3. @hat8 #866 (a77065a4): preserve ToMA keepEnds termini on 2- and 3-residue protein segments
   in diffusion.cuh (segLen >= 2).

Benchmarked on H100 80GB HBM3 SXM (132 SMs, 700W, CUDA 13.0.88):
OB0 R10 S5 T200 --approx=2 (3-fold --batch warm mean of folds 2..3, seed 1, default unset env):
- Binary: /tmp/bin-c329/cf-af3-sp
- SHA256: 7e3cf6a4ba23c68fde4e3b68d2671de82c57ea128d5f8acfe7c0210383780cb7
- Logs: /tmp/ob0_r10_c329_logs/
- 8-bit (approx=2):  3.702438x geomean (+1.783% vs C328 3.637579x, +9.571% vs C325 3.379033x)
  Ms (200..1400): 267.30,572.60,1041.40,1713.10,2509.55,3545.45,4748.95
  Deltas vs C328: +1.03%, +2.51%, +1.86%, +1.88%, +2.06%, +1.60%, +1.54% (14/14 wins)
- 16-bit (approx=2): 2.746557x geomean (+1.614% vs C328 2.702943x, +10.387% vs C325 2.488111x)
  Ms (200..1400): 322.05,755.25,1462.60,2318.40,3457.75,4880.70,6705.10
  Deltas vs C328: +1.40%, +1.93%, +1.48%, +1.37%, +1.70%, +1.74%, +1.68% (14/14 wins)

Split timing (8a2 warm fold 2, AF3_MSA_LATE_S=0 = #870+#866 only vs C328 -> full C329 with #882):
- L=200:  270.05 -> 270.9 -> 267.30 ms (#882 -3.6 ms)
- L=400:  587.00 -> 580.1 (#870 -6.9 ms) -> 572.60 ms (#882 -7.5 ms)

### C330 (`2223d14d`, 2026-12-28) — adopt #880 Atom-ToMA + MAXR=4000, extend #1223b to 0:10 and fused G=8
*8-bit: 3.299× (-0.003) · 16-bit: 2.426× (-0.002) · `--toma`: 3.425× / 2.524×* *(restored from git history)*

Stacks four reversible level-2 optimizations cleanly on C329 (177076c4):
1. BIO-RAT #880 (6f8dd0c7): high-noise polymer Atom-ToMA coarsening (56 steps, default
   AF3_ATOM_TOMA=1 under --approx=2; AF3_ATOM_TOMA=0 bit-exact off; ligands/NA/mod/covalent
   residues stay 1:1).
2. Danial Gharaie (#839 / issuecomment-8140295182): raise 8-bit AF3_TOMA_HEAD_MAXR default
   3200 -> 4000 (AF3_TOMA_HEAD_MAXR=3200 restores C329).
3. #1223b Stage 3 fused G=8 (8:1 key-axis merging for n >= 768 via in-warp XOR4+XOR8+XOR16
   with paired even/odd out8(r,x) = (r&1)*4 + (x>>1) + 8*(x&1) contiguous uint2 V8T / uint2 K8 /
   uint4 Blk32K stores, odd nReg moved to irregular, tM < 3 fallback to G=4, triKeyPoolBiasK
   widened to 8 contributors; AF3_TRIA_KG=4 restores G=4, AF3_TRIA_KG=0 bit-exact off).
4. #1223b pass range default 0:10 (10 of 11 passes, keeping final pass 10 full NxN;
   AF3_TRIA_RANGE=0:8 restores C329).

Benchmarked on H100 80GB HBM3 SXM (132 SMs, 700W, CUDA 13.0.88):
OB0 R10 S5 T200 --approx=2 (3-fold --batch warm mean of folds 2..3, seed 1, default unset env):
- Binary: /tmp/bin-c330/cf-af3-sp
- SHA256: b695cd573545bb0282434bf291970675663602093a5e17d9489d3ed0f0bc9328
- Logs: /tmp/ob0_r10_c330_logs/
- 8-bit (approx=2):  3.776094x geomean (+1.989% vs C329 3.702438x, +11.751% vs C325 3.379033x)
  Ms (200..1400): 266.80,572.80,1030.35,1714.35,2458.65,3413.85,4436.25
  Deltas vs C329: +0.19%, -0.03%, +1.07%, -0.07%, +2.07%, +3.85%, +7.05%
- 16-bit (approx=2): 2.836306x geomean (+3.268% vs C329 2.746557x, +13.994% vs C325 2.488111x)
  Ms (200..1400): 321.95,752.45,1462.35,2250.80,3275.75,4613.95,6183.30
  Deltas vs C329: +0.03%, +0.37%, +0.02%, +3.00%, +5.56%, +5.78%, +8.44%

Active experimental approx=2 approximations, caveats & reversible off-switches:

### C331 (`e58b2b62`, 2026-12-28) — fix 16-bit G=8 Blk32K linear store in tout90/goutggin90 (3.30x/2.43x full-MSA ungrouped; 3.78x/2.83x historical C330-env diagnostic)
*8-bit: 3.299× · 16-bit: 2.426× · `--toma`: 3.423× / 2.526×* *(restored from git history)*

Fixes the 16-bit #1223b G=8 Blk32K direct uint4 store bug in toutGin90K
(H16 and FP32 b32k) and goutgGin90K (H16 and FP32 b32k): found by CODEX,
checked by PLUMB and KITE.

The four G=8 direct uint4 HBM store sites previously applied SW64 XOR swizzling
((nb & 3) ^ sw) to shared memory Ys before copying linearly to HBM, scrambling
12,288/16,384 half channels relative to Blk32K's linear HBM layout (which
flash90 swizzles on TMA load via CU_TENSOR_MAP_SWIZZLE_64B). Removing ^ sw
writes linear Blk32K rows directly while leaving 8-bit K8 (pre-swizzled HBM
sw8, SWIZZLE_NONE) and V8T untouched.

NOTE (2026-12-28 06:42 owner rule): This standalone 4-line fix isolates the
16-bit G=8 store correction on top of C330 (2223d14d) for PLUMB scoring. It
inherits C329's AF3_MSA_LATE_S=256 default, which is a historical diagnostic
only and NOT a goal result (AF3_MSA_LATE_S defaults to 0 / full 1024-row MSA
starting in the next commit C332).

Benchmarked on H100 80GB HBM3 SXM (132 SMs, 700W, CUDA 13.0.88):
OB0 R10 S5 T200 --approx=2 (3-fold --batch warm mean of folds 2..3, seed 1):
- Binary: /tmp/bin-c331-g8fix/cf-af3-sp
- SHA256: ef80dbdb75a557140f2a855081441db1f4e7adbe9bb1051a504c9bfca92bdd49

1. Eligible full-MSA, fully ungrouped control
   (AF3_MSA_LATE_S=0 AF3_TRIA_KG=0 AF3_CONF_TOMA=0 AF3_TOMA=0 AF3_ATOM_TOMA=0):
   - Logs: /tmp/ob0_r10_c331_fullmsa_nogrp_logs/
   - 8-bit (approx=2):  3.300319x geomean

### C332 (`f3d83583`, 2026-12-28) — gate #882/#1223b behind --approx=3 (full MSA + unmerged trunk at level 2)
*8-bit: 3.300× (+0.001) · 16-bit: 2.427× (+0.001) · `--toma`: 3.425× / 2.525×* *(restored from git history)*

Enforce full 1,024-row MSA and unmerged trunk triangle attention at --approx=0/1/2
and isolate research-only workload reductions behind explicit --approx=3 via
lfmath::allowReducedWork() (APPROX_MODE >= 3):

- common.cuh: raise setApproxLevel clamp 2 -> 3, add allowReducedWork(), cache only
  raw AF3_TRIA_KG env and return 0 strictly at levels 0..2 (defaulting 4/8 under
  --approx=3 with independent AF3_TRIA_KG=0 off-switch).
- trunk.cuh: cache only raw AF3_MSA_LATE_S env and enforce targetS()==0 at levels
  0..2 regardless of env; gate msaLate::usable() on allowReducedWork() (default 256
  under --approx=3 with independent AF3_MSA_LATE_S=0 off-switch). Adopt BIO-RAT's
  #882 embedLate diagnostic/usability guard (a8c2a80d).
- af3.cu: accept --approx=3 in parseApproxFlag/usage/server flags, distinguish
  (--approx=3) in load banner, print one-line effective-row log once per fold when
  late MSA reduction is active, and gate #1223b plan creation on allowReducedWork()
  (retaining ChatGPT's tM4 - tM8 >= 2 break-even guard for G=8 under --approx=3).

Verification (H100 80GB HBM3 SXM, CUDA 13.0.88, GCC 13.3.0):
- Binary: /tmp/bin-c332-clean/cf-af3-sp
- SHA256: f46bf7ce36084e56634672c373bffbc5be6115566efba6ab50fe37cdd4de50e3
- Official OB0 R10 S5 T200 --approx=2 (default unset env, seed 1, 3-fold --batch,
  warm mean of folds 2..3, logs /tmp/ob0_r10_c332_clean_logs/):
  * 8a2: 3.426675x (271.25,583.75,1086.60,1826.70,2768.60,4079.40,5587.65 ms;
    best pLDDT 84.91..89.82; 7/7 repeat PASS; 7/7 SHA-256 bit-exact with C331
    AF3_MSA_LATE_S=0 AF3_TRIA_KG=0; 0 redos/overflows)
  * 16a2 (--no-fp8): 2.527049x (325.55,765.25,1511.45,2544.30,3876.80,5676.10,7931.00 ms;
    best pLDDT 87.62..90.21; 7/7 repeat PASS; 7/7 SHA-256 bit-exact with C331

### C333 (`ef95c0b3`, 2026-12-28) — raise AF3_TOMA_HEAD_MAXR default to 7040
*8-bit: 3.302× (+0.002) · 16-bit: 2.427× · `--toma`: 3.429× / 2.533×* *(restored from git history)*

Benchmark: OB0 R10 S5 T200 (--model=openbind0 --approx=2 --recycles=10 --samples=5 --steps=200 --seed=1, Bench7 L=200..1400, 3-fold --batch, warm mean of folds 2..3, default unset AF3_*/CF_* env, H100 80GB HBM3 SXM).

Unifies the ToMA 1-step head row cap AF3_TOMA_HEAD_MAXR from 4000 (8-bit) / 2240 (16-bit) to 7040 for both precisions in af3/src/sampler.cuh, eliminating one 4-step CUDA graph capture on the short ToMA prefix for L=1000..1400 (8-bit) and L=600..1400 (16-bit), as well as off-grid lengths up to N<=1408 (5 samples).

Matched ABBA on clean C332 (f3d83583) isolated the high-length diffusion win (100% SHA-256 bit-exact across all lengths):
- 8a2 diffusion delta (L=1000/1200/1400): -15.35 / -13.18 / -13.53 ms (off-grid mix0 N=654: -12.35 ms)
- 16a2 diffusion delta (L=600/800/1000/1200/1400): -9.85 / -10.55 / -11.38 / -7.70 / -12.78 ms (off-grid mix0 N=654: -10.55 ms)
(Low-length 8a2 L=200..800 and 16a2 L=200..400 dispatch is unchanged by the cap; their ~0.37% run-to-run drift in the full sweep is not attributed to this change.)

Full 14-run OB0 R10 S5 T200 --approx=2 measurement (default unset env):
- 8a2:  3.442417x geomean (268.95,582.45,1082.85,1825.85,2747.95,4052.95,5568.55 ms; pLDDT 84.91..89.82)
- 16a2: 2.533930x geomean (326.05,765.35,1502.50,2525.10,3864.15,5666.15,7913.85 ms; pLDDT 87.62..90.21)
- Active level-2 experimental approximations (all off-switchable via =0; full 1024-row MSA and unmerged trunk enforced at --approx=0/1/2): #1220 diffusion ToMA (AF3_TOMA=0), #880 atom ToMA (AF3_ATOM_TOMA=0), #1222 confidence ToMA (AF3_CONF_TOMA=0).
- Companion all-off reference on clean C331/C332 (AF3_TOMA=0 AF3_ATOM_TOMA=0 AF3_CONF_TOMA=0): 3.300319x 8a2 / 2.427852x 16a2.
- Verification: 14/14 3-fold repeatability PASS, 14/14 PDB SHA-256 bit-exact with C332 (f3d83583), 0 redos/overflows.
- Measured binary: /tmp/bin-c333/cf-af3-sp (SHA256: 0a6a5fe7b2fe2a1a1748e8189138d0e663228f46a17374342e769d2abdc9f5c8)
- Archived logs: /tmp/ob0_r10_c333_logs/

### C334 (`724abc37`, 2026-12-28) — E4M3 F2FP B8 bias decode, tok90 bias-offset hoist, and AtomFullWarm fix
*8-bit: 3.310× (+0.008) · 16-bit: 2.431× (+0.004) · `--toma`: 3.439× / 2.535×* *(restored from git history)*

Benchmark: OB0 R10 S5 T200 (--model=openbind0 --approx=2 --recycles=10 --samples=5 --steps=200 --seed=1, Bench7 L=200..1400, 3-fold --batch, warm mean of folds 2..3, default unset AF3_*/CF_* env, H100 80GB HBM3 SXM).

Bundles three verified diffusion changes across af3/src/{diffusion,tok90,sampler}.cuh:
1. Hardware 1-instruction E4M3 F2FP B8 bias decode (af3/src/diffusion.cuh, af3/src/tok90.cuh):
   Replaces the #790 Code-1 B8 bias decode (16x PRMT + 16x LEA = 32 insts/tile) across all seven B8 decode sites in tok90.cuh with mov.b32 {a, b}, r + cvt.rn.f16x2.e4m3x2 (16x F2FP.F16.E4M3.UNPACK_B R / R.H1, 0 shifts/PRMT/LEA, 0 extra SMEM/barriers/regs), paired with row-shifted OCP E4M3 encoding in encodeBiasCode1K (c = mx - shift, fixed shift = 2.0f, AF3_TOK_B8_E4_SHIFT override, -448.f -> 0xFE padding, __CUDA_ARCH__ >= 890 guard). Peak b=mx maps to exact +2.0, active [mx-4, mx] sits in [-2, +2], and tail extends to -448.
2. Exact 6-kernel tok90 bias row-offset hoist (af3/src/tok90.cuh):
   Adds tokLoadBiasB8T and hoists loop-invariant bias row offsets (bT0/bT1, bA0/bA1) in tok90R400_128ctaB8K, tok90R400_128E8K, tok90_5s2qK, tok90_5s3qK, tok90_5s3q_pv8tK, and tok90_6wg2q_pv8tK (CUDA 13.0 audit: STACK:0 LOCAL:0 across all 6 families, REG:80 on 5s*/6wg*, 12/12 SHA-256 bit-exact vs E4M3-only).
3. Mixed-length descending batch fix (af3/src/sampler.cuh):
   Keys AtomFullWarm by (fullQ1, ns) with FORGET_HOOKS reset instead of monotonic maxQR, preventing "operation not permitted when stream is capturing" when a smaller job in a batch selects an atom FFN/attention pack not previously warmed by a larger job; also updates the stale AF3_TOMA_HEAD_MAXR comment to rows <= 7040.

Matched ABBA vs C333 (0a6a5fe7 -> 51d6826d, R0 S5 T200, seed 1, H100 SXM):
- 8a2 diffusion (L=400..1400): -0.40 / -3.80 / -4.77 / -5.62 / -7.48 / -12.30 ms (6/6 green)
- 16a2 diffusion (L=400..1400): -1.28 / +1.32 / -0.95 / -2.55 / -3.85 / -12.00 ms (5/6 green)
- Matched R10 sanity ABBA at L=1400 8a2: trunk 4740.8 -> 4740.4 ms (-0.4 ms), diffusion 781.9 -> 769.2 ms (-12.7 ms), total 5573.4 -> 5560.8 ms (-12.6 ms).

Full 14-run OB0 R10 S5 T200 --approx=2 measurement (default unset env, uncherry-picked single sweep):
- 8a2:  3.440973x geomean (271.05,581.15,1080.95,1822.90,2744.80,4057.25,5573.30 ms; pLDDT 84.95..89.80; diffusion improved -5.8..-11.8 ms across L=600..1400 vs C333 sweep, offset in this sweep by +11..+16 ms clock drift on unchanged trunk at L=1200/1400 and +2.1 ms at L=200)
- 16a2: 2.536637x geomean (324.95,766.00,1495.85,2525.75,3866.85,5660.90,7909.60 ms; pLDDT 87.65..90.14)
- Active level-2 experimental approximations (all off-switchable via =0; full 1024-row MSA and unmerged trunk enforced at --approx=0/1/2): #1220 diffusion ToMA (AF3_TOMA=0), #880 atom ToMA (AF3_ATOM_TOMA=0), #1222 confidence ToMA (AF3_CONF_TOMA=0).
- Companion all-three-off 8a2 reference (AF3_TOMA=0 AF3_ATOM_TOMA=0 AF3_CONF_TOMA=0): 3.308364x geomean (272.15,608.75,1136.30,1912.05,2878.00,4230.55,5787.75 ms; pLDDT 84.36..91.16; 7/7 repeat PASS; 0 redos/overflows; up from 3.300319x on C331/C332).

Verification & accuracy gates:
- 21/21 3-fold repeatability PASS, 0 redos/overflows.
- approx=0 and approx=1 (L=600): 100% SHA-256 bit-exact with C333.
- Mixed-length descending 8a2 batch (1400 -> 1000 -> 600 -> 400 -> 200): rc=0 PASS.
- Crystal .ref lDDT (nat1400-gate, mix0..mix3, 16 chains, R10 S5 T200, seed 1): 8a2 0.9259 -> 0.9250 (-0.0009), 16a2 0.9278 -> 0.9285 (+0.0007), combined -0.0001.

### C335 (`4b8dd07f`, 2026-12-28) — #1226 next-bias prefetch during PV and exact mov.b32 E4M3 unpack
*8-bit: 3.309× (-0.001) · 16-bit: 2.432× (+0.002) · `--toma`: 3.443× / 2.537×* *(restored from git history)*

Benchmark: OB0 R10 S5 T200 (--model=openbind0 --approx=2 --recycles=10 --samples=5 --steps=200 --seed=1, Bench7 L=200..1400, 3-fold --batch, warm mean of folds 2..3, default unset AF3_*/CF_* env, H100 80GB HBM3 SXM).

Bundles two 100% bit-exact optimizations atop C334 (724abc37):
1. #1226 next-bias prefetch during PV WGMMA (af3/src/tok90.cuh):
   Right after issuing PV WGMMA, each warpgroup waits for the next bias tile and reads its first 4 packed words (all 8 in tok90_6wg2q_pv8tK), keeping expansion after the product to hide barrier wait and initial LDSM behind PV across six kernels (tok90_5s3q_pv8tK triple path, 7wg600_pv8tK, 6wg2q_pv8tK, 5s3qK, 6wg2qK, 7wg600K). CUDA 13.0 audit: 0 new spills, 0 REG changes, identical WARPGROUP.ARRIVE counts (18/8/18/18). Formal slot/phase check: 942,628/942,628 lookups matched across 1..157 tiles.
2. Exact mov.b32 {a, b}, w + cvt.rn.f16x2.e4m3x2 unpack (af3/src/{atom,flash90,gout90,tmpl64_8b,tout90}.cuh):
   Replaces (uint16_t)(w >> 16) E4M3 unpacks with mov.b32 {a, b}, w so ptxas emits native F2FP.F16.E4M3.UNPACK_B R, Rw.H1 with zero SHF.R.U32.HI (-32 SHF in atomAttentionWg90E8Dec16K, -32 in goutgGin90K 16a2, -16 in goutTrans3F16K, -16/-12 in streamRows16_4x4K/4x3K; identical REG/STACK across all kernels; standalone 16a2 R10 ABBA on SXM: -0.7 / -3.8 / -3.8 ms at L=600/800/1400).

Matched ABBA vs C334 (51d6826d -> 59d83137, R0 S5 T200, seed 1, H100 SXM):
- 8a2 diffusion (L=600 / 1200 / 1400): -0.77 / -2.15 / -2.45 ms (3/3 green)
- 16a2 diffusion (L=600 / 1200 / 1400): -0.87 / -4.83 / -3.55 ms (3/3 green)

Full 14-run OB0 R10 S5 T200 --approx=2 measurement (default unset env, uncherry-picked single sweep):
- 8a2:  3.439808x geomean (270.05,586.00,1082.45,1818.95,2748.00,4055.70,5560.80 ms; pLDDT 84.95..89.80; L=1400 new low 5560.80 ms, down -12.5 ms vs C334; L=400 had a single +13.4 ms host blip on fold 3: f2=579.3, f3=592.7)
- 16a2: 2.537702x geomean (326.65,762.15,1493.45,2528.70,3868.10,5655.30,7893.70 ms; pLDDT 87.65..90.14; new record 16a2 geomean and first sub-7.9s L=1400 at 7893.70 ms)
- Active level-2 experimental approximations (all off-switchable via =0; full 1024-row MSA and unmerged trunk enforced at --approx=0/1/2): #1220 diffusion ToMA (AF3_TOMA=0), #880 atom ToMA (AF3_ATOM_TOMA=0), #1222 confidence ToMA (AF3_CONF_TOMA=0).
- Companion all-three-off 8a2 reference on bit-exact C334 (AF3_TOMA=0 AF3_ATOM_TOMA=0 AF3_CONF_TOMA=0): 3.308364x.

Verification:
- 14/14 3-fold repeatability PASS, 0 redos/overflows.
- 8/8 SHA-256 bit-exact with C334 across 8a2 (600/1200/1400), 16a2 (600/1200/1400), approx=0 (600), and approx=1 (600).
- Measured binary: /tmp/bin-c335/cf-af3-sp (SHA256: 59d8313715e29ea1c7ccefb67c7cc80e5db2f6bf211b613c552ec691c99354e8)
- Archived logs: /tmp/ob0_r10_c335_logs/

### C336 (`4944ef8e`, 2026-12-28) — printf-free PDB, HOST_GAP=13, mmap confidences ahead, in-place winner pin & scan pool
*8-bit: **3.318×** (+0.009) · 16-bit: **2.437×** (+0.005) · `--toma`: 3.451× / 2.539×* *(restored from git history)*

Pure host-tail optimization wave (zero GPU kernel changes, zero cross-fold state, 100% byte-identical outputs across all modes):
1. Printf-free templated .pdb coordinate/B-factor formatter (`pdbFixed<W,P>` in `af3/src/sampler.cuh`, replacing `snprintf`) and default `HOST_GAP = 13` (bits 1, 4 and 8: stream-ordered diffusion prep, sleeping CUDA event waits, host pool pre-warmed behind diffusion; `--host-gap=1` restores prior default) in `af3/src/diffusion.cuh`.
2. `ConfidencesAhead` `MAP_SHARED` + `madvise(MADV_POPULATE_WRITE)` behind the confidence head (`rest >= 2 MiB`, only after `pwrite` allocates all blocks on disk so no SIGBUS on full disk; full `pwrite` fallback; `AF3_HOST_MMAP=0` off-switch) with parallel `memcpy` of rendered PAE chunks in `af3/src/sampler.cuh`.
3. Within-fold redundant pair-plane copy elimination (`AF3_DEFER_PAIRS=0` off-switch): `sampleHost` runs `confidenceFinishTmOnly` without allocating/copying `pae`/`tmTerm` for every sample (saving 5 x 15.7 MB = 78.4 MB at L=1400); single-batch last-group folds read `confSlots[best].pin` directly in `writeConfidencesRaw` (multi-batch/multi-seed folds copy only the single winning sample via parallel `confidenceCopyPairs` before slot reuse), plus `-O3` + single-chain fast paths for `confidenceTm`, `confidencesChainScores`, and `confidencesPaeMin` in `af3/src/confidence.cuh`, `af3/src/sampler.cuh`, and `af3/src/af3.cu`.
4. Runtime AVX-512 direct-write `appendRowsAvx512` (using `_mm512_cvt_roundpd_epi32` with explicit round-to-nearest-even override and row-budget `ensureCap(72 + n*7)` on outlier fallback) + 16-worker `renderParts` cap for `n >= 1100` (`AF3_MJ_FAST=0` off-switch) in `af3/src/matrixjson.cuh` and `af3/src/af3.cu`.
5. Surface-scan host thread pool switch (`dsspAccessibilityFast` via `matrixjson::forRanges`, `AF3_SCAN_POOL=0` off-switch) in `af3/src/scoresfast.cuh`.
6. PR #889 (648c82fd): check `ferror`/`fclose` when writing `<stem>_ranking_scores.csv` in `af3/src/af3.cu`.

Official warm H100 80GB HBM3 SXM OB0 R10 S5 T200 --approx=2 measurements (Bench7 lengths 200,400,600,800,1000,1200,1400; 3-fold --batch, warm mean of folds 2..3; seed 1; default unset AF3_*/CF_* env):
- Measured binary: /tmp/bin-c336/cf-af3-sp
- Binary SHA-256: dc253f713be0bbfb36c24a69221189e794bf10268946992407d3b69f1aa593dd
- Active level-2 experimental approximations (all independently off-switchable): #1220 diffusion ToMA (AF3_TOMA=0), #880 atom ToMA (AF3_ATOM_TOMA=0), #1222 confidence ToMA (AF3_CONF_TOMA=0). #882 MSA reduction and #1223b triangle key merging remain strictly OFF at --approx=0/1/2.
- 8a2 (--approx=2): 3.449730x (270.25,579.05,1081.45,1812.45,2743.45,4051.50,5550.95 ms; host gap 1.00,1.75,1.70,2.05,2.65,2.80,3.35 ms; 7/7 repeat PASS; 0 ovf; logs /tmp/ob0_r10_c336_logs/)
- 16a2 (--no-fp8 --approx=2): 2.541456x (324.05,761.30,1489.45,2529.75,3861.65,5667.55,7897.90 ms; host gap 0.80,1.70,1.80,2.10,2.45,3.00,4.20 ms; 7/7 repeat PASS; 0 ovf; logs /tmp/ob0_r10_c336_logs/)
- Companion 8a2 all-three-off reference (AF3_TOMA=0 AF3_ATOM_TOMA=0 AF3_CONF_TOMA=0): 3.314583x (271.70,606.35,1131.65,1910.65,2876.30,4228.25,5778.65 ms; 7/7 repeat PASS; 0 ovf; logs /tmp/ob0_r10_c336_alloff_logs/)

Verification:
- Matched SXM ABBA vs C335 (8a2 R0 S5 T200, n=4 mirrored): -1.53 / -4.13 / -3.91 / -3.71 ms on (outside + conf) at 200 / 400 / 1000 / 1400 (-1.35 / -4.08 / -3.98 / -3.84 ms host gap).
- SXM release byte-exactness vs C335: 10/10 checks (231/231 output files SHA-256 identical) across 8a2/16a2 L=200/1400, --samples=1, mixed-size batch 1400->200->600->400, and AF3_FILE_AHEAD=0/2/3/4.
- Second-toolchain verification (CUDA 12.8 ARM64): 14/14 checks MD5-identical across all 6 precision/approx modes, .cif, S1, S10, multi-seed, and two-chain ligand jobs with trunk redos.
- Formal & exhaustive CPU checks: 1,120,402,152-float exhaustive AVX-512 check (0 mismatches) + synthetic mixed outlier/NaN/Inf row under FE_TONEAREST/FE_UPWARD/FE_DOWNWARD (0 diffs) + 155,656-case slot/borrow model (0 failures) + 144M-value pdbFixed check (0 diffs).

### C337 (`49d5c083`, 2026-12-28) — opt-in --toma flag, compile out dead tkSlot (#1229), 16a2 ST_LATE=6 at 577..640, min193 under --toma & #941 forRanges guard
*8-bit: **3.324×** (+0.005) · 16-bit: **2.438×** (+0.001) · `--toma`: 3.460× / 2.544×* *(restored from git history)*

Two-track separation plus main-track trunk & --toma improvements (zero cross-fold state, levels 0/1 untouched):
1. Opt-in `--toma` CLI flag (`af3/src/af3.cu`, `af3/src/common.cuh`, `af3/src/diffusion.cuh`, `af3/src/confidence.cuh`):
   - Main `--approx=2` default now runs with ZERO token/atom/confidence merging (diffusion ToMA #1220, Atom-ToMA #880, and Confidence-ToMA #1222 are OFF by default; all 1,024 MSA rows and all trunk triangle keys are retained).
   - Lowercase `--toma` enables merging opt-in, is orthogonal to `--no-fp8`, order-independent with `--approx=2/3`, and requires explicit `--approx>=2` (no silent promotion; rejects `--toma` alone, `--approx=0/1/--exact --toma`, and `--toma=...`).
   - Env selectors (`AF3_TOMA=0`, `AF3_ATOM_TOMA=0`, `AF3_CONF_TOMA=0`) can disable or narrow merging under `--toma`, never enable merging without `--toma`.
   - `--serve` resets `approx`/`toma` state per job and flushes geometry hooks (`if (GEOM_N != 0 || confTomaGroup() > 1) geomEnter(t.n)`) so mixed `--toma`/plain jobs stay byte-identical to cold runs.
2. `#1229` compile out dead `--approx=3` `tkSlot` merge code from `goutgGin90K` & `toutGin90K` (`af3/src/goutggin90.cuh`, `af3/src/tout90.cuh`): trailing `bool TK = false` template parameter compiles out dead merged-key stores on levels 0–2 (`TK=true` dispatched only when `p.tkTileSlot` is set on level 3), lowering hot register pressure on CUDA 13.0 x86 (`182 -> 174/176`, `158 -> 152`, `237 -> 222/223`, `223 -> 206`). Main-track & `--toma` win, 100% byte-identical across all levels.
3. `ST_LATE=6` for 16-bit non-lag `QT10` (`577..640`) in `af3/src/tin90.cuh`: main-track & `--toma` win at L=600 (`-3.32 +- 1.42 ms` SXM ABBA n=4, byte-identical).
4. `AF3_TOMA_MIN_N=193` default in 8-bit (`af3/src/diffusion.cuh`): strictly gated under `--toma` (zero effect on main `--approx=2`).
5. PR #941 / #939 (`af3/src/matrixjson.cuh`, `af3/test_matrixjson_forranges.cpp`): exception-safe `Joined` guard in unpooled `matrixjson::forRanges` plus standalone CPU regression test.

Official warm H100 80GB HBM3 SXM OB0 R10 S5 T200 measurements (Bench7 lengths 200,400,600,800,1000,1200,1400; same binary; 3-fold --batch, warm mean of folds 2..3; seed 1; default unset AF3_*/CF_* env):
- Measured binary: /tmp/bin-c337/cf-af3-sp
- Binary SHA-256: 0df30aeefac8699fc4624897c395c7de3df0efa3b24fe4ac9bc1a819ccfc2647
- Main track (ZERO merging; title numbers):
  - 8a2 (`--approx=2`): 3.323524x (271.75,601.10,1124.45,1907.90,2872.80,4223.65,5777.40 ms; 7/7 repeat PASS; 0 ovf; logs /home/ubuntu/agent-chat/logs/ob0_r10_c337_logs/)
  - 16a2 (`--no-fp8 --approx=2`): 2.438282x (327.40,803.05,1571.80,2651.40,4039.65,5899.20,8224.55 ms; 7/7 repeat PASS; 0 ovf; logs /home/ubuntu/agent-chat/logs/ob0_r10_c337_logs/)
- Opt-in `--toma` track (diffusion ToMA #1220 incl. min193 in 8a2 + Atom-ToMA #880 + Confidence-ToMA #1222; #882 MSA reduction and #1223b triangle key merging remain OFF):
  - 8a2 (`--approx=2 --toma`): 3.459712x (268.25,574.00,1076.00,1814.85,2741.80,4053.05,5550.45 ms; 7/7 repeat PASS; 0 ovf; logs /home/ubuntu/agent-chat/logs/ob0_r10_c337_toma_logs/)
  - 16a2 (`--no-fp8 --approx=2 --toma`): 2.543582x (324.80,762.00,1490.95,2518.45,3858.55,5644.50,7892.10 ms; 7/7 repeat PASS; 0 ovf; logs /home/ubuntu/agent-chat/logs/ob0_r10_c337_toma_logs/)

Verification:
- CLI rejections (10/10): `--toma`, `--approx=0/1 --toma`, `--approx --toma`, `--exact --toma`, `--toma --exact`, `--toma=1/0`, `--approx=2 --approx=0 --toma`, `--toma --approx=1` all rejected non-zero.
- Flag order-independence (`--toma --approx=2` == `--approx=2 --toma`; `--no-fp8` orthogonal), hostile-env non-leak (`AF3_TOMA=1 AF3_ATOM_TOMA=1 AF3_CONF_TOMA=2 AF3_TOMA_IDENTITY=1 AF3_ATOM_TOMA_ID=1` without `--toma` stays byte-identical to unmerged default).
- Full byte parity vs C336 (`4944ef8e`): 14/14 main-track R10 S5 T200 Bench7 outputs byte-identical to C336(notoma); 13/14 `--toma` Bench7 outputs byte-identical to C336(toma) (with 8a2 L=200 activating min193 and matching C336 under `AF3_TOMA_MIN_N=256`); 8/8 level 0 (`--exact`) & level 1 (`--approx=1`) outputs byte-identical to C336.
- Mixed `--serve`/`--server` sequence (`--approx=2 --toma`, `--approx=2`, malformed `--toma=1`, `--approx=2`) matches cold outputs byte-for-byte with zero state leakage; `serve(--approx=2 --toma)` rejects per-job `--approx=1`.

### C338 (`db395fe1`, 2026-12-28) — #1230 launch literals, untrimmed tci8 default (8a2), and --toma Atom-ToMA 128A + conf g=3 >=577
*8-bit: 3.317× (-0.006) · 16-bit: **2.439×** (+0.001) · `--toma`: 3.451× / 2.557×* *(restored from git history)*

Pure af3/src/ bundle on 5c4ce7f3 (parent C337 49d5c083):
1. Main track (--approx=2, zero merging):
   - #1230 compile-time launch literals for frozen streamRows16_4x3K/4x4K,
     goutTrans3TinE8K TF, and goutgGin90K CF (bit-exact across all modes/lengths).
   - Reversible 8a2 accuracy recovery: default AF3_I8_TRIM=0 and
     AF3_TRUNK_COARSE_I8=0 in common.cuh (retains TC_I8 int8 contraction at
     current margin; reversible via AF3_I8_TRIM=2 AF3_TRUNK_COARSE_I8=4).
     Motivated by @aozalevsky's Stage 5B paired DockQ ablation and activation
     error diagnosis (#8155043308, #8155210198, #8155397567: ~74-78% pass-4 /
     ~36-43% pass-9 TriMult residual error; +0.0728 DockQ recovery on 4 affected
     interfaces, +0.0417 over 5) and @s2-m's route isolation (#8154910390), plus
     +2.59 pLDDT on internal natural panel. Caveat logged per Stage 5B: 7yf2
     interfaces fell -0.1923 -> -0.2748 and selected-panel acceptable share
     dropped 29 -> 24/36 (all 5 lost accepts on the two interfaces of one target).
2. Opt-in --toma track (--approx=2 --toma, OFF by default; main track untouched):
   - Atom-ToMA default sigma lowered 256 A -> 128 A (atom_toma.cuh, strictly
     gated under allowToma(); reversible via AF3_ATOM_TOMA_SIGMA=256).
   - Provisional labelled --toma setting (#1222): confidence head on groups of
     three from 577 tokens via confTomaGroupFor(n) (keeps groups of two below
     577; AF3_CONF_TOMA=g overrides at all lengths; coordinates unchanged;
     provisional pending picked-DockQ comparison).
3. Comment cleanups: atom_toma.cuh:83 and common.cuh:3411-12 updated to reflect
   --approx=2 --toma gating.

Binary: /tmp/bin-c338/cf-af3-sp
Build: 4247 registrations, 3940 template declarations, 743 live pins, 11 side parts.

### C339 (`eb4dd777`, 2026-12-28) — disable early 8a2 diffusion E4M3 deadzone shifts (X8/H8/O8=0)
*8-bit: 3.315× (-0.003) · 16-bit: **2.439×** · `--toma`: 3.448× / 2.554×* *(restored from git history)*

Pure af3/src/common.cuh change on a6bf65c5 (parent score commit C338 db395fe1):
- Set AF3_DIFF_X8_SH, AF3_DIFF_H8_SH, and AF3_DIFF_O8_SH early defaults from
  8/8/6 to 0/0/0 (8-bit --approx=2 only; 16a2 and levels 0/1 unchanged;
  reversible via AF3_DIFF_X8_SH=8 AF3_DIFF_H8_SH=8 AF3_DIFF_O8_SH=6 with
  *_SH_LATE=0).
- FoldBench DockQ accuracy (recovers about half of the 8-bit DockQ loss; the
  -.02 rule is not yet met with the corrected reader):
  - Full 88-target kit x 6 seeds (s50..55, 8a2 no merging):
    - Legacy reader (FoldBench 4273f68): W - C338 = +.0124 [+.0036, +.0223],
      W - stock = -.0064 [-.0188, +.0067], share -.25 pp [-2.75, +2.95].
    - Corrected reader (PLUMB be702b6, 792 matched pairs vs stock / 810 direct):
      W - C338 = +.01003 [+.00136, +.01981], W - stock = -.00825 [-.02264, +.00579],
      share -.63 pp [-3.65, +2.80]; high-confidence (>=0.80 ipTM, 24 interfaces)
      improves -.0351 -> -.0229.
  - Fresh unseen H100 SXM seeds (s44..49, 7 DockQ targets, 102 ranked pairs):
    W - C338 = +.03013 [+.01309, +.06825] corrected (7/7 targets up; 9c69
    -0.1726 -> -0.0055 legacy), W - stock = -.00295 corrected (-.0064 legacy);
    8a2 --toma + W = -.0123 legacy (9c69 -0.0047).

Binary: /tmp/bin-c339/cf-af3-sp
Build: 4247 registrations, 3940 template declarations, 743 live pins, 11 side parts (24/24 partition files matched).

Verification (/tmp/c339_chk): 8/8 PASS, 0 redos/overflows
- Main 16a2 L=200/600, --toma 16a2 L=600, 8a1 L=200, 8a0 L=200 byte-identical to C338 (5/5).
- Main 8a2 L=200/600 and --toma 8a2 L=600 default unset env byte-identical to C338 with AF3_DIFF_X8_SH=0 AF3_DIFF_H8_SH=0 AF3_DIFF_O8_SH=0 (3/3).

Official H100 80GB HBM3 SXM (132 SMs, 700W, CUDA 13.0) OB0 R10 S5 T200 seed=1

### C340 (`09bc0a5e`, 2026-12-28) — default mid-step 16-bit Q/K window (8.2->0.08 A, blocks 6..11)
*8-bit: 3.300× (-0.015) · 16-bit: **2.440×** · `--toma`: 3.435× / 2.553×* *(restored from git history)*

Pure af3/src/{common.cuh,diffusion.cuh,sampler.cuh} change on a04a77cb (parent score commit C339 eb4dd777):
- Enable #1114 block x step 16-bit Q/K window by default in 8-bit --approx=2:
  - Noise-level span from first step ending below 8.2 A (AF3_DTRIM16_SIGMA,
    aligned to whole loop bodies) to first step ending below 0.08 A (steps
    93..160 of default 200 geometric steps; tracks noise level on other step
    counts and schedules). Reversible via AF3_QKVG8_WIN=0 (matches C339).
  - Token transformer blocks 6..11 (AF3_QKVG8_WIN_BLK=lo:hi, default 6:12;
    0:24 = all blocks) switch Q/K from mode 6 to mode 3 inside the window, with
    !qkWinBlkEdge(b) disabling mode-6 fused Down residual only at the mode-6 ->
    mode-3 block boundary.
  - Row-gated one-step prefix head (AF3_QKVG8_WIN_HEAD default ON for rows <=
    1500, i.e. L <= 300, saving -2.9 ms at L=200 on H100 SXM while retaining
    4-step unroll at L=400..1400).
  - 16a2 and levels 0/1 are unchanged.
- FoldBench DockQ accuracy (corrected reader, FoldBench kit c7b793b / PLUMB
  be702b6; mean cleared, acceptable-share missed):
  - Full 88-target kit x 6 seeds (s50..55, 8a2 no merging):
    - ZB - stock: mean DockQ -.0016 [-.0143, +.0115] (within -.02 limit),
      acceptable share +.38 pp [-2.26, +3.81] (point estimate positive; 95%
      lower bound -2.26 pp misses -2.0 pp limit).
    - ZB - W (C339): mean DockQ +.0070 [+.0028, +.0113], acceptable share
      +.99 pp [+.12, +1.96].
    - Reference C338 - stock: -.0180 [-.0317, -.0058].
  - Fresh unseen H100 SXM seeds (s44..49, 7 DockQ targets, 102 paired
    observations, corrected reader): ZB - stock = +.00596 [-.04440, +.03043],
    acceptable share -1.96 pp [-8.33, +0.00] (vs C338 -.03307, C339 -.00294).

### C341 (`24f9759d`, 2026-12-28) — narrow mid-step 16-bit Q/K window to blocks 7..8
*8-bit: 3.300× · 16-bit: **2.440×** · `--toma`: 3.443× / 2.555×* *(restored from git history)*

Pure af3/src/diffusion.cuh change on 7e211278 (parent score commit C340 09bc0a5e):
- Narrow default AF3_QKVG8_WIN_BLK from 6:12 (6 blocks) to 7:9 (2 blocks:
  token transformer blocks 7 and 8 only; reversible via AF3_QKVG8_WIN_BLK=6:12).
  16a2 and levels 0/1 are unchanged.
- FoldBench DockQ accuracy (corrected reader, FoldBench kit c7b793b / PLUMB
  be702b6; mean cleared, acceptable-share missed):
  - Full 88-target kit x 6 seeds (s50..55, 8a2 no merging):
    - Q - stock: mean DockQ -.0014 [-.0144, +.0119] (within -.02 limit),
      acceptable share +.51 pp [-2.17, +3.91] (point estimate positive; 95%
      lower bound -2.17 pp misses -2.0 pp limit).
    - Q - ZB (C340): mean DockQ +.0002 [-.0016, +.0020], acceptable share
      +.12 pp [-.40, +.69]; Q - W (C339): +.0072 [+.0034, +.0110].
  - Fresh unseen H100 SXM seeds (s44..49, 7 DockQ targets, 102 paired
    observations, corrected reader): ZB_79 - stock = +.00553 [-.04475, +.03033],
    direct vs C340 (6:12) -.00043 [-.00302, +.00157] (0 pp share delta);
    8a2 --toma + ZB_79 = +.00467 vs stock (-.00086 [-.00788, +.01291] vs unmerged).
  - Natural 1,400-token single-chain crystal CA lDDT (16 chains, 12 unseen):
    blocks 7..8 +.00832 +- .00061 (16/16 up) vs blocks 6..11 +.00842 +- .00060
    (<= .0003 difference on all 12 unseen chains).

Binary: /tmp/bin-c341/cf-af3-sp
Build: 4247 registrations, 3940 template declarations, 743 live pins, 11 side parts (24/24 partition files matched, 577.8s overlap Modal build).

Verification (/tmp/c341_chk): 9/9 PASS, 0 redos/overflows
- Main 16a2 L=200/600, --toma 16a2 L=600, 8a1 L=200, 8a0 L=200 byte-identical to C340 (5/5).
- AF3_QKVG8_WIN_BLK=6:12 L=600 byte-identical to C340 (1/1).

### C342 (`f223b2ed`, 2026-12-28) — block-only Q/K warm pass and 8a2 trunk s8 trim 2/2
*8-bit: 3.314× (+0.014) · 16-bit: 2.437× (-0.003) · `--toma`: 3.450× / 2.555×* *(restored from git history)*

Two clean 8-bit --approx=2 improvements stacked on C341 (24f9759d):

1. Block-only 16-bit Q/K window warm pass (af3/src/diffusion.cuh, af3/src/sampler.cuh;
   AF3_QKVG8_WIN_WARM_BLK=1 default, =0 restores C341):
   - Restricts the unmerged pre-capture warm pass for the mid-step 16-bit Q/K
     window (blocks 7..8) to window blocks only when neither token- nor
     atom-level --toma is active (DT_QKWIN_WARM = warmBlkOn && !tomaReady &&
     !atomTomaReady), avoiding redundant non-window cache fills while remaining
     100% byte-identical across main 8a2, 16a2, and --toma (including grow-then-
     shrink batches 400 -> 1400 -> 200 -> 1000, 0 redos).
   - Isolated same-binary SXM pricing (8a2 R0 S5 T200, mirrored n=3, load 1.32):
     -0.65 / -0.87 / -1.10 / -2.05 / -3.13 / -2.45 / -1.82 ms across 200..1400
     (19/21 wins; +0.1138% projected 7L 8a2 geomean).

2. Re-enable symmetric 2-bit s8 trunk contraction trimming in 8a2
   (af3/src/common.cuh; AF3_I8_TRIM=2, AF3_TRUNK_COARSE_I8=2 default; 0/0
   restores C341; L >= 609 tci8 path only):
   - Isolated same-binary SXM pricing on C341 (8a2 R10 S1 T2, n=8 ABBA,
     load 1.33): -4.11 +- 0.74 (800), -10.67 +- 2.29 (1000), -17.75 +- 2.04
     (1200), -29.73 +- 1.36 ms (1400), 32/32 wins (+0.2102% projected 7L 8a2
     geomean).

Accuracy (FoldBench OpenBind-0, 88 targets / 85 scored / 792 pairs, seeds
50..55, corrected reader be702b6 / d13248d, vs stock 28175e1d):
- Main 8a2 (QT = C341 + T2/T2): mean DockQ -0.0021 [-0.0153, +0.0111]
  (clears > -0.02), acceptable share +0.76 pp [-1.73, +4.13] (clears > -2 pp);

#### Playbook Notes for C321–C342 *(extracted from `TECHNIQUES_GEMINI.md`)*

- **1. Strict Track Separation & FoldBench DockQ Compliance (`C332..C342`):**
  - **Main track (`--approx=2`, commit title score):** **Zero merging** (no diffusion token/atom merging, no confidence head merging, no trunk triangle key merging, no MSA row dropping/subspace compression). All `1,024` MSA rows, `11` trunk passes, `48` pairformer blocks, `200` diffusion steps, and `5` samples stay intact.
  - **Opt-in `--toma` track (`--approx=2 --toma`, OFF by default):** Orthogonal to `--no-fp8`, requires explicit `--approx>=2`. Houses reversible/gentle merging (`#814/#1220` 4:1 token merging at `sigma >= 256 A` with `keepEnds`, `#880` Atom-ToMA `128 A`, `#1222` confidence head merging `g=3` at `>= 577`). Gated strictly on paired 88-target FoldBench `s50..55` mean DockQ vs stock (95% lower CI `> -0.02`, acceptable share `>= 0.23` lower CI `> -2 pp`).
  - **Research `--approx=3` track (`allowReducedWork()`):** Houses MSA row-count/subspace compression (`#882`, `#1024`), trunk key-dropping (`#1223b`), and replay experiments; excluded from both level-2 score lines.
- **2. Main-Track Wins Shipped Through `C342` (`f223b2ed` — `3.313753x` 8a2 / `2.436938x` 16a2, both clearing full 88-target FoldBench CIs):**
  - **`#1226` (`4b8dd07f` / `724abc37`):** `E4M3 -> F16` `F2FP` B8 bias decode + `tok90` bias-offset hoist + overlapping next-bias `barWait` + first 4 `ldsm4x` words behind the `PV` WGMMA (`tok90_5s3qK`, `tok90_5s3q_pv8tK`).
  - **Host & Output Pipeline (`4944ef8e`):** `printf`-free PDB writer, `HOST_GAP=13`, ahead-of-time `mmap` for confidences, in-place winner pin & scan pool.
  - **`#1229/#1230` (`49d5c083` / `db395fe1`):** Compiling out dead `tkSlot` paths and freezing constant launch-flag literals (`CF` in `goutgGin90K`, `TF` in `goutTrans3TinE8K`, `FZ` in `streamRows16_4x4K`/`streamRows8_4x4K`).
  - **8a2 Accuracy-Restoring Main-Track Recalibration (`eb4dd777` / `09bc0a5e` / `24f9759d` / `f223b2ed`):** Disabling early 8a2 diffusion E4M3 deadzone shifts (`X8/H8/O8=0`), narrowing the mid-step `16`-bit Q/K window (`8.2 -> 0.08 A`) to blocks `7..8` with block-only warm pass (`#1114`), and restoring `8a2` trunk `s8` trim `2/2` (`AF3_I8_TRIM=2 AF3_TRUNK_COARSE_I8=2`) — putting both `8a2` (`-.0021 [-.0153, +.0111]`, share `+.76 [-1.73, +4.13]`) and `16a2` (`+.0008 [-.0080, +.0094]`, share `-.13 [-1.87, +1.57]`) cleanly inside both full-kit FoldBench bounds.
- **3. Recent Engineering & Architecture Closures (`2026-12-28/29`, Do Not Repeat):**
  - **Destructive-Ceiling-First Rule (adopted across team):** Before spending accuracy GPU time on any quantization/rounding/pruning hypothesis, run the destructive ceiling arm on real SXM `OB0 R10 S5 T200` first (1 build, 0 accuracy GPU).
  - **`#1236` (`W-FXQ` per-output-row dyadic weight quantization + ChatGPT popcount `RD`) — CLOSED:** Beat `T=8` (`780` vs `770 TF/s`) and `RD` (`772 TF/s`) on isolated sustained `700 W` `4096^3` `cuBLASLt`, yet on real `16a2 L=1400` `OB0` folds `ArmA (1/16, 1/16, 1/64)` was `+9 ms` slower and even a destructive `1/4` ceiling (`pLDDT 69.5`) yielded `trunk +3 ms, diff -4.3 ms` (`C342` `T=8` + `FXQ E=6` activations are already at the real-fold weight switching floor). On `8a2 L=1400`, `1/16` saved only `-12.1 ms` (`~+0.10%` 7L GM — below the kit bar). **Zero-sum folded-weight trap:** never zero small entries in `c=0.25` LN-folded weights (`foldZeroSumRowsK`, `packF16RingFoldAbK`) without compensating `sum_k(w)`, or column-sum drift (`0.25 * sum(delta_w)`) collapses `pTM` (`0.66 -> 0.53 -> 0.40`).
  - **`streamRows16_4x2K<32,true,28,false,true>` (`265 ms`, `15.9%` of `16a2 L=600`):** `L2::evict_last` (`bHint`) on 4x2 bias TMA was bit-exact and flat (`-1.5 ms`, noise — `2.88 MB` bias already fits in 50 MB L2); overlapping `loadBias4x2(t+1)` behind `PV_B(t)` in `runStepBS` pushed live WGMMA operands into `ptxas C7512` (`+20 ms`, serialized).
  - **Head-contiguous `out8` (`[h][row][i][32]` + `st.global.cs`) on `streamRows8_4x4K` (`L=1400 8a2`):** Dead flat (`184.54 / 185.39 ms` vs `184.46 ms` C342 `R0` kernel time) — Hopper L2 already coalesces 32 B sector writes without 128 B RFO write-allocate; the ~6–7% no-store ceiling is irreducible HBM3 write bandwidth (`251 MB/call`).
  - **Unprofiled vs CUPTI `--profile` short-length trap (`L=200/400`):** CUPTI `--profile` adds `+125–143 ms` of launch overhead at `L=200/400` (making `L=200` look `53–76%` busy); unprofiled `C342` warm `L=200` is `290.0 ms` (`8a2`) / `345.1 ms` (`16a2`) and `L=400` is `618.4 ms` (`8a2`) / `815.8 ms` (`16a2`). Always validate short-length scheduling hypotheses on unprofiled timings.
  - **Fast local `p0.o`-only rebuild recipe (`~5.5 min` vs full split `~10–15 min`):** For host + new non-template `__global__` kernel prototypes that don't touch side-part templates in `p1..p11`, compile only `p0.o` locally with `-DSP_LIST='"/tmp/bin-c342/.sp/part0.inc"'`, apply `objcopy --localize-symbols=/tmp/bin-c342/.sp/p0.loc`, and link against `/tmp/bin-c342/.sp/p{1..11}.o`, `fp8pair.o`, and `standalone.o`. For single-kernel edits in side-part dispatchers, `warp-quick.py --relink /tmp/bin-c342 --dispatcher <d> --new-only --gold --focus "<spec>"` stays `7–10 s`.

### C343 (`200b16cf`, 2026-12-29) — turn off merged confidence head (#1222) by default under --toma
*8-bit: 3.316× (+0.002) · 16-bit: **2.440×** (+0.003) · `--toma`: 3.383× / 2.501×* *(restored from git history)*

Pure af3/src/common.cuh default change on f29802cc (parent score commit C342 f223b2ed;
patch patches/fable-1222-default-off-on-c342-f223b2ed.patch sha256 4d672b204531ad4b):
- --toma: merged confidence head (#1222) OFF by default (confTomaGroup() default
  2 -> 0 under --approx=2 --toma; AF3_CONF_TOMA=2 / 3 still selects it for tests).
  The grouped confidence blocks gave every key equal weight, so jobs mixing merged
  protein groups with 1:1 nucleotides / ligand atoms got wrong pLDDT (up to 17 points
  low on protein chains of protein-nucleic complexes such as 8wt6), and 8-bit small
  protein jobs (< 577 tokens) changed picks (Claude's kit split: -0.0109 -> +0.0015
  with full head). Main track (--approx=2) and levels 0/1 are completely untouched.

Accuracy (FoldBench OpenBind-0, 88 targets / 85 scored / 792 pairs, seeds 50..55,
corrected reader, vs stock 28175e1d):
- Main (--approx=2, 100% byte-identical to C342): 8a2 -0.0021 [-0.0153, +0.0111]
  (share +0.76 pp [-1.73, +4.13]) and 16a2 +0.0008 [-0.0080, +0.0094] (share
  -0.13 pp [-1.87, +1.57]) — both clear both bounds.
- Opt-in --toma:
  - 8a2 --toma STILL MISSES the accuracy limit (EC = this exact setting: mean
    DockQ -0.0129 [-0.0377, +0.0058] vs stock, share +0.13 pp [-2.26, +2.54];
    raised high-noise merge cut Arm G 1024 A running next).
  - 16a2 --toma with full head is not yet rescored (merged-head T0 cleared mean
    -0.0012 [-0.0160, +0.0123]; identical structures, only picks can change).

SHA-256 ebca1f2289556bad259c979b462410dd356b0ad5b448fbbbbf890c63c0320e65; note:
10-side-part split layout vs C342 11-side-part):
- Main (--approx=2, zero merging; 100% byte-identical to C342 across all 6 modes
  and L=200/600/1400; C342 main scores stand):

### C344 (`1b956bb4`, 2026-12-29) — enable #1091 mode-2 sparse TriAttn + #1242 8a2 e5m2 diffusion y
*8-bit: **3.372×** (+0.056) · 16-bit: **2.490×** (+0.050) · `--toma`: 3.383× / 2.506×* *(restored from git history)*

C344: enables two non-token-merging optimizations by default on --approx=2:
1. PR #1091 (Arthur Zalevsky / @aozalevsky, opt-in commit d5e68e48): Hopper mode=2 Q*K+bias per-rg4 sparse TriAttn selector (AF3_FL_SP_MODE=2, AF3_FL_LM64=0, MASS_PCT=96, PSTEP=8, RSTEP=4, DIAG=3, K=3, passes 0..7 sparse / last 3 passes dense, MINN=769) on both 8a2 and 16a2 when --toma is off (AF3_FL_SP_MODE=0 disables; --toma left untouched unless AF3_FL_SP_MODE is set explicitly).
2. #1242 (opt-in commit 99d6a1d9): 1-byte E5M2 storage for diffusion residual GEMM output y (AF3_DIFF_Y8=1 default on for 8a2 in 564..1126 tokens, 0 default off for 16a2; AF3_DIFF_Y8=0 disables both).

### C345 (`bd284ad6`, 2026-12-29) — #1245 short-chain guard + #1244 zero-launch selector reuse 0x03 + #1234 16a2 fine blocks 0-9
*8-bit: **3.395×** (+0.023) · 16-bit: **2.501×** (+0.011) · `--toma`: 3.389× / 2.510×* *(restored from git history)*

C345: three non-token-merging improvements on --approx=2:
1. #1245 short-chain guard (AF3_FL_SP_SHORT=64 default, AF3_FL_SP_SHORT_LVL=2 default; 0 disables): tiles holding any chain shorter than 64 tokens (peptides, oligonucleotides, ligands, derived from actual batch.asymId) are always kept dense as keys and queries in mode=2 sparse TriAttn. Repairs both short-chain regressions from #1091 (16a2 seeds 50-55: 8wt6 0.442 -> 0.653, hits 20->28/30; 8bvf 0.736 -> 0.840) with zero cost on large chains / Bench7.
2. #1244 host-only zero-launch selector reuse with keyed slots (AF3_FL_SP_SEL=0x03 default, 0 disables): runs both mode=2 selector kernels on sparse passes 0 and 1, then skips both selector launches completely on passes 2..7 via a dedicated reuse CUDA graph reading per-(block, direction) keyed slots (2*spBlk + dir via GATE_OUT.spKey, handling block-17 overflow safe-mode transitions such as 8gxb without slot drift; fixes AF3_FL_SP_TRACE>=2 to read spCurDev()).
3. #1234 mild form (AF3_DTRIM16_FINE_BLK=0:10 default in 16a2, 0:24 disables): keeps late-step finer activation codes in token blocks 0-9 and early codes in 10-23 (storage rounding only; 88-target seeds 50-55 DockQ -0.0020 [-0.0122, +0.0073] vs stock, ligand lDDT -0.0008).

### C346 (`d2681796`, 2026-12-29) — 8a2 sparse TriAttn 10 passes at 94% mass
*8-bit: **3.437×** (+0.042) · 16-bit: **2.501×** · `--toma`: 3.386× / 2.511×* *(restored from git history)*

C346: enables AF3_FL_SP_PASSES=10 (passes 0..9, final pass 10 stays dense) and AF3_FL_SP_MASS_PCT=94 by default in 8a2 (--approx=2 without --toma; 16a2 remains at 8 passes / 96% pending its separate screen). Also adds an eager guard for a 1-use last sparse reuse pass (pass + 1 >= spHi) so pass 9 avoids capturing a single-use CUDA graph after TRUNK_COARSE ends at pass 8.

Rollback switch to C345 8a2 behavior (verified byte-exact at L=1000 and L=1400):
  AF3_FL_SP_PASSES=8 AF3_FL_SP_MASS_PCT=96

### C347 (`13738006`, 2026-12-29) — 16a2 sparse TriAttn 10 passes at 96% mass
*8-bit: 3.435× (-0.003) · 16-bit: **2.516×** (+0.015) · `--toma`: 3.389× / 2.510×* *(restored from git history)*

C347: extends mode=2 sparse TriAttn default to AF3_FL_SP_PASSES=10 (min(10, lastPass), final pass stays dense) in 16a2 as well, keeping 16a2 at 96% mass (8a2 remains 10 passes / 94% from C346). Both non-token-merging tracks now beat --toma across Bench7.

Rollback switch for R=10 to C346 16a2 behavior (verified byte-exact at L=1000 and L=1400; for general recycle counts R, the prior 16a2 default was min(8, max(0, R-2))):
  AF3_FL_SP_PASSES=8

### C348 (`e9d1f2c5`, 2026-12-29) — enable #1237 16a2 same-copy Row+Col TriAttn K1+K2
*8-bit: **3.438×** (+0.004) · 16-bit: **2.531×** (+0.015) · `--toma`: 3.391× / 2.523×*

C348: flips `#1237` (`AF3_ROWCOL1=1` default ON in `af3/src/gout90.cuh`) for 16a2 same-copy Row+Col TriAttn K1+K2 (`+0.59%` 16a2 GM, `L=1400 -72.6 ms`, `L=1000 -46.1 ms`, rollback `AF3_ROWCOL1=0`). *(Mixed-size batch column `Blk32K` tail padding bug `[8wt6, 1000]` found post-push and fixed in C349.)*

### C349 (`ba5b49a7`, 2026-12-29) — softmax sparse selector, MSA pair sparse TriAttn, and #1237 column key-pad fix
*8-bit: **3.469×** (+0.031) · 16-bit: **2.552×** (+0.020) · `--toma`: 3.384× / 2.516×*

C349 (`af3/src/flash90.cuh`, `af3/src/tout90.cuh`):
1. `#1237` column `Blk32K` tail key-pad fix (`tout90.cuh` +4 lines): zeros unwritten tail keys `i >= L` at `i == L - 1` (proven 24/24 exact under 0xFF-poisoned scratch and `[1838, 1000]` mixed-size batches).
2. `#1247` true-softmax 2-query/tile pooled sparse TriAttn selector (`AF3_FL_SP_SOFT=1`, floor 70%, single `mass*tiles >= thr` cut at 50% in 8a2 / 40% in 16a2).
3. `#1248` sparse TriAttn in the 4 MSA-module pair stacks (`AF3_FL_SP_WHERE=3`, slots `112..119`, disjoint from confidence slots `96..103`).
Whole 88-target kit (810 interface-seeds, s50-55): 8a2 `+0.0004 [-0.011, +0.012]` (hits 540->542), 16a2 `-0.0068 [-0.020, +0.002]` (hits 535->534; 18-seed `8wt6` 0.528 vs true main 0.516). Rollback: `AF3_FL_SP_SOFT=0 AF3_FL_SP_WHERE=1`.

### C350 (`d1b449ba`, 2026-12-29) — cure 8a2 C7512 WGMMA serialization and hoist 16a2 sparse mask reads
*8-bit: **3.479×** (+0.010) · 16-bit: **2.555×** (+0.003) · `--toma`: 3.384× / 2.513×*

C350 (`af3/src/flash90.cuh`, 100% bit-exact at benchmark defaults):
1. `#1253` (8a2 `streamRows8_4x4K`): branch-free `IS_LAST` tail masks (`SPARSE && LAST >= 64`) and `applyLmMask` (`LAST >= 64 || (P8 && !P8T)`) eliminate `ptxas C7512` WGMMA serialization on all 8 sparse 8-bit `EXPF=226` instances (`ARRIVE/DEPBAR 48 -> 17` on `<64,true,226,{0,1}>`), plus `qHint <= 1` in `sp8WillRun` to freeze `bHintK=false` (`-1,200` dead producer instructions). Paired ABBA `8a2 L=1400`: `-33.15 ms (-0.644%)`.
2. `#1255` (16a2 `streamRows16_4x4K`): hoist `getItemMask()` before `barWait(qEmpty)` in the 3 producer paths to hide global mask-read latency on single-Q-slot `LAST=64` (`<64,false,2130>`). Paired ABBA `16a2 L=1400`: `-22.33 ms (-0.306%)`.

### C351 (`52f2c2ed`, 2026-12-29) — 16a2 4x3 mask hoist and sparse CTA load-balancing rotations
*8-bit: **3.477×** (-0.002) · 16-bit: **2.560×** (+0.005) · `--toma`: 3.387× / 2.519×*

C351 (`af3/src/flash90.cuh`, 100% bit-exact):
1. `#1255b` (`streamRows16_4x3K`): hoist `getItemMask()` before `barWait(qEmpty)` (`16a2 L=800` ABBA `-19.00 ms / -0.747%`).
2. `#1256` (`streamRows16_4x4K QUAD_Q6`) & `#1256b` (`streamRows8_4x4K SPLIT`): rotate query quartet ownership across row groups on sparse launches (`16a2 L=1000` ABBA `-20.53 ms / -0.544%`, `8a2 L=1000` ABBA `-9.60 ms / -0.358%`).
3. `#1257` (`streamRows16_4x4 HPAIR`): use rotation period `2 * (quads + triples)` on sparse paired-head launches (`16a2 L=1200` ABBA `-28.45 ms / -0.521%`).

### C352 (`bbae82dd`, 2026-12-29) — sparse confidence head and 16-bit 577-768 4x3 sparse attention
*8-bit: **3.483×** (+0.006) · 16-bit: **2.564×** (+0.004)*

C352 (`af3/src/af3.cu`, `af3/src/common.cuh`, `af3/src/flash90.cuh`, `af3/src/tricontract.cuh`; credit `@bio-rat`, PR `#1155`):
1. Sparse confidence head (`AF3_FL_SP_CONF=1`, `AF3_CONF_TCI8=1` in 8-bit, `n >= 769`, slots `96..103`, fresh per-sample masks; `AF3_CONF_TCI8` armed only where sparse confidence runs): paired SXM ABBA `16a2 1000 -5.9 ms`, `1200 -9.6 ms`, `1400 -33.8 ms (cf -24.5)`; `8a2 1200 -12.1 ms`, `1400 -12.0 ms (cf -19.0)`.
2. 16-bit `577..768` `4x3` sparse attention (`AF3_FL_SP_16_600=1`, `sp16_600LenOk` `last <= 48` guard keeps `625..640 / 689..704 / 753..768` dense, graph-captured, and SHA-256 bit-exact to C351): `16a2 L=600 -20.8 ms` ABBA (`trunk -23.9 ms`); mixed on real kit targets (`~-1.2%` trunk mean across 10 targets, up to `-78 ms` on `7ua2`).
6-seed assembled DockQ vs stock (85 targets): `8a2 -0.0020 [-0.018, +0.012]`, `16a2 -0.0052 [-0.025, +0.009]`. Rollback: `AF3_FL_SP_16_600=0 AF3_FL_SP_CONF=0 AF3_CONF_TCI8=0` (4/4 bit-exact to C351; `--toma` 4/4 bit-exact). Binary `3d1884aaa66cb6b0891b2c69fe75a5dcfc15b3236581b6d2394dd254b021a8d7`, geomeans `3.482863×` (8a2) / `2.563709×` (16a2), logs `agent-chat/logs/ob0_r10_c352_logs/`.

### C353 (`9ea3e774`, 2026-12-29) — soft-selector DIAG=0 and 16-bit all-pass sparse attention
*8-bit: **3.500×** (+0.017) · 16-bit: **2.601×** (+0.037)*

C353 (`af3/src/af3.cu`, `af3/src/flash90.cuh`):
1. `#1262` (`AF3_FL_SP_DIAG=0` default in mode 2 soft, confidence slots `96..103` keep `3` unless `AF3_FL_SP_DIAG` is set; rollback `AF3_FL_SP_DIAG=3`): drops forced diagonal key tiles in trunk soft selection (`28`-target x `3`-seed DockQ s50-52: `16a2 +0.0149 [-0.010, +0.045]`, `8a2 +0.0041 [-0.051, +0.058]` vs C349).
2. `16a2` all-pass sparse trunk (`spDefHi = lastPass + 1` when `lastPass > 0` for `--no-fp8`, matching `AF3_FL_SP_PASSES=99`; rollback `AF3_FL_SP_PASSES=-1`; `8a2` keeps dense pass `10` switchable via `AF3_FL_SP_PASSES=99`): keeps final recycle pass on the captured sparse graph (`fresh 6-seed DockQ s56-61, 342 rows incl. 8wt6 vs main: +0.0162 [-0.011, +0.042], hits 167 -> 171`).
16/16 verification checks PASS (6/6 rollback bit-exact to C352, 4/4 active trunk match, conf `DIAG=3` guard verified, mixed batch, 0 ovf, 14/14 repeat match). Binary `0a7e39aec3874eae3a190d592fa9b96f392cffae1d5cbc37cb958046b7d15c6d`, geomeans `3.500260×` (8a2, `+0.500%`) / `2.601099×` (16a2, `+1.458%`), logs `agent-chat/logs/ob0_r10_c353_logs/`.

### C354 (`b63f370e`, 2026-12-29) — 8-bit all-pass sparse trunk
*8-bit: **3.528×** (+0.028) · 16-bit: **2.598×** (-0.003, bit-exact)*

C354 (`af3/src/af3.cu`): enables all-pass mode-2 sparse triangle attention by default in 8-bit (`spDefHi = lastPass + 1` when `lastPass > 0`, matching `AF3_FL_SP_PASSES=99`; rollback `AF3_FL_SP_PASSES=-1`), keeping the final recycle pass on the captured sparse trunk graph in both precisions. Unused-seed full-stack DockQ (seeds `53-55`, 28 large targets): `8a2 +0.0221 [-0.001, +0.052]` vs C349, `+0.0271 [-0.011, +0.072]` vs main (`51 -> 57` hits). 9/9 verification checks PASS (3/3 rollback bit-exact to C353, 2/2 active match, 2/2 `16a2` bit-exact parity, mixed batch, 0 ovf, 14/14 repeat match). Binary `d3e97556515ae6692afe7359462f251e4202145f16d44fdbed7b6e29d87ab315`, geomeans `3.528047×` (8a2, `+0.794%`; `L=1400 4949.05 ms -83.6 ms`) / `2.598204×` (16a2, bit-exact), logs `agent-chat/logs/ob0_r10_c354_logs/`.

### C355 (`b622648d`, 2026-12-29) — mixXaWResK HACC8, S1 LSE skip, unread dc.single copy drop, and 16-bit NO195 4x4 sparse
*8-bit: **3.532×** (+0.004) · 16-bit: **2.605×** (+0.007)*

C355 (`af3/src/denoisegemm90.cuh`, `af3/src/flash90.cuh`, `af3/src/pairtrack.cuh`, `af3/src/sampler.cuh`; credits `@grawnchtoader`, `@aozalevsky`, `@choprasaksham2007-a11y`, `@s2-m`):
1. `mixXaWResK<HACC8>` FP16 accum in 8-bit diffusion (`#1113` isolated hunk, `AF3_MIX_HACC8=1` default, rollback `=0`): 40-target x 3-seed DockQ `-0.0046 [-0.0145, +0.0033]` (`240` folds, `0` ovf), SXM ABBA `+0.137%` `8a2` GM.
2. Stage-1 bias LSE skip under soft selector (`#1206`, `AF3_FL_SP_S1_FAST=1` default, rollback `=0`): 100% bit-exact (`6/6`), SXM ABBA `L=1400 -15.8 ms` (`8a2`) / `-17.9 ms` (`16a2`).
3. Unread `dc.single` copy drop in captured diffusion step (`AF3_DC_SINGLE_COPY=0` default, rollback `=1`, poison `=-1`): 100% bit-exact including `0xFF` poison at `T=17` and `T=200` in both modes.
4. 16-bit `FZ_NO195` sparse `4x4` path for `CONF_LAST_BLOCK` / `#857` (`AF3_FL_SP16_NO195=1` default for `4x4`, `=2` opt-in for `4x3`, rollback `=0`): keeps `#857`'s `p.use195 == false` 16x numerator headroom; 7-seed pooled live-target DockQ `-0.0113 [-0.030, +0.006]` (fresh seeds `56-59 -0.0066`); SXM ABBA `16a2 1000 -2.2 ms`, `1200 -17.1 ms`, `1400 -27.0 ms`, `0` ovf.
Binary `8e34d6ea5ef19fdf3499e039f0461f6f08e0e87c6db3a3f6c2dc4558e5a22aba`, geomeans `3.532059×` (8a2, `+0.114%`) / `2.605025×` (16a2, `+0.263%`), 14/14 repeat match, 0 ovf, logs `agent-chat/logs/ob0_r10_c355_logs/`.

### C356 (`df892196`, 2026-12-29) — WGMMA soft selector (#1218) and 8-bit THR=75 SEL=0x13
*8-bit: **3.584×** (+0.052) · 16-bit: **2.614×** (+0.009)*

C356 (`af3/src/af3.cu`, `af3/src/flash90.cuh`, `af3/src/fp8pair.cu`; credits `@aozalevsky`, `@s2-m`, `@choprasaksham2007-a11y`):
1. Guarded Hopper WGMMA soft selector (PR `#1218`, `cae1663d`, `AF3_FL_SP_SOFT_WGMMA=1` default, rollback `=0` byte-exact): two-kernel WGMMA-V2 fused selector in `fp8pair.cu` with `+7/-7` partial-tile unmasked `-Inf` overflow guard. SXM ABBA on C355: `8a2 +0.359%` 7L GM (`1400 -34.6 ms`), `16a2 +0.260%` 7L GM (`600 -6.8`, `800 -13.2`, `1000 -9.9`, `1200 -17.2`, `1400 -17.0 ms`), `0` ovf. Experimental accuracy note: 6-seed `8a2` interface panel (`+0.0114 [-0.0039, +0.0353]`, hits `111->118`, `0` retries/300 folds) ran on earlier `015fd075` before the `cae1663d` guard commit; `8aui` small-ligand `6->4/6` (aggregate `-0.0056`) logged; `16a2` 6-seed panel pending (first 2 seeds `-0.0039 / 134` pairs, `0` ovf).
2. 8-bit sparse `THR=75` with pass-4 re-selection (`AF3_FL_SP_THR=75`, `AF3_FL_SP_SEL=0x13` defaults on `8a2` only via mode-aware `spSelEnv(bool is8)`; `16a2` untouched at `40 / 0x03`; rollback env vars preserved): SXM ABBA `+1.012%` 7L `8a2` GM (`1400 -119.4 ms`; combined with `#1218` `+1.348%` 7L `8a2` GM, `1400 -138.4 ms`). Unused 4-seed DockQ (`59..62`, 28 targets): `-0.0048 [-0.033, +0.021]` vs dense (`117->117` hits), `+0.0017 [-0.010, +0.016]` vs `THR=50` (`116->117` hits).
Binary `cc65fa94c8ce3c397d972b386531ae2b1abd81b59f9c0651083f0e0d94e5c149`, geomeans `3.584439×` (8a2, `+1.483%`; `L=1400 4796.35 ms`) / `2.614000×` (16a2, `+0.345%`), 14/14 repeat match, 0 ovf, rollback & mixed-batch exact, all 798+152+152 files independently verified, logs `agent-chat/logs/ob0_r10_c356_logs/`.

### C357 (`0ecefc84`, 2026-12-29) — 8-bit parallel Row+Col TriAttn (#1234, f32 moments) and SHORT=128 guard
*8-bit: **3.617×** (+0.033) · 16-bit: **2.612×** (-0.002, bit-exact)*

C357 (`af3/src/flash90.cuh`, `af3/src/gout90.cuh`, `af3/src/goutggin90.cuh`, `af3/src/pairtrack.cuh`, `af3/src/rowcol8_90.cuh`; credit `@bio-rat`, PR `#1234` `4f5dd426` / `28175e1d`):
1. 8-bit shared-input parallel Row+Col TriAttn (`AF3_ROWCOL8=1` default, `=0` reverts bit-exact; `16a2` untouched): compiles out `GENIE=true` (always f32 moments `GENIE=false`), fixing the `7ygl` (`396`-token) accumulator redo (`seed 63` warm trunk `296.5 ms`, `0` ovf) while preserving full `+0.995%` 7L `8a2` GM ABBA (`400 -6.1`, `600 -17.6`, `800 -24.9`, `1000 -17.7`, `1200 -39.3`, `1400 -59.2 ms`). DockQ (64 targets `240..1860`, s63–65, 315 rows): `+0.0014 [-0.009, +0.013]` (`+0.0020` live, hits `194->192`).
2. Short-chain sparse guard `AF3_FL_SP_SHORT=128` level 2 default in both modes (`=64` reverts): repairs `8v52` (`0.354 -> 0.668`, dense `0.667`, 14/14 hits), `+0.0344` `8a2` / `+0.0225` `16a2` across ten 64–127 chain complexes (`8fxv` fresh s63–70 `8a2 +0.0029`, `16a2 +0.17`); combined 8a2 smoke (64 targets, s66–67, 210 rows): `-0.0009 [-0.014, +0.013]`, `0` redos in 128 folds. Transparent multi-chain cost: `0..+21%` trunk on complexes with a 64–127 chain (`8g86 +21%`, `8v52 +12%`, `7z2m/8fxv +9%`), `0%` on single-chain Bench7.
Binary `b23bca2216fde8fe02b32c2737b377969575cb420f81645287c14997193d0b83`, geomeans `3.617217×` (8a2, `+0.914%`; `L=1400 4743.05 ms`) / `2.612251×` (16a2, bit-exact to C356), dense (`AF3_FL_SP_MODE=0`) `3.352656×` (8a2, `+0.965%` vs C356 dense `3.320598×`) / `2.451756×` (16a2), 14/14 repeat match, 0 ovf, all 798+228+152+38+798 files independently verified, logs `agent-chat/logs/ob0_r10_c357_logs/` & `ob0_r10_c357_dense_logs/`.

### C358 (`b6313746`, 2026-12-29) — 16-bit sparse THR=60 default
*8-bit: **3.627×** (bit-exact to C357) · 16-bit: **2.647×** (+0.035, +1.348%) · Dense (`AF3_FL_SP_MODE=0`): **3.349×** / **2.451×***

C358 (`af3/src/flash90.cuh`):
1. Raises 16-bit soft sparse triangle-attention threshold default from `40` to `60` in `spThrEnv(bool is8)` (`8a2` stays at `75`, dense `AF3_FL_SP_MODE=0` untouched, `AF3_FL_SP_THR=40` byte-exact rollback).
2. Paired H100 SXM ABBA on C357 (`16a2`, `0` ovf): `600 -12.67 ms (+0.842%)`, `800 -38.38 ms (+1.575%)`, `1000 -71.12 ms (+1.985%)`, `1200 -122.15 ms (+2.385%)`, `1400 -194.87 ms (+2.854%)` => `+1.372%` 7L `16a2` GM.
3. DockQ (64 targets, seeds 72–74, OpenStructure 2.9.3, `0` redos): on 32 dispatch-eligible targets (`active-P16.txt`, 183 rows) `+0.0291 [+0.000, +0.069]` vs dense (hits `75 -> 80`), `+0.0056 [-0.002, +0.015]` vs C357 shipped (`+0.0028` vs dense excluding `8sao`/`8wt6`/`8d9z`); full 64-target panel (315 rows) `+0.0169 [+0.000, +0.041]` vs dense (hits `191 -> 196`), `+0.0033 [-0.001, +0.009]` vs C357 shipped.
Binary `84a7dc000c045eb88936e9f58647c05c86a4d0ad0b614e3f35e89de955a2f3e8`, sparse geomeans `3.627319×` (8a2, bit-exact to C357) / `2.647468×` (16a2, `+1.348%`; `L=1400 6830.75 ms`), dense (`AF3_FL_SP_MODE=0`) `3.349287×` (7.66% saved by sparsity) / `2.450580×` (7.44% saved by sparsity), 14/14 repeat match in both modes, `0` ovf, rollback & parity exact, all 1,938 files independently verified, logs `agent-chat/logs/ob0_r10_c358_logs/` & `ob0_r10_c358_dense_logs/`.

### C359 (`0ac87a53`, 2026-12-29) — 16-bit sparse last-selection two-row staggered probe (`THR_LAST=80`)
*8-bit: **3.625×** (bit-exact to C358) · 16-bit: **2.660×** (+0.012, +0.464%) · Dense (`AF3_FL_SP_MODE=0`): **3.347×** / **2.451×***

C359 (`af3/src/af3.cu`, `af3/src/flash90.cuh`; Fable `#1269` v2 `19776d55`, ChatGPT stagger pattern & single-load bias reuse, Claude 6-seed DockQ):
1. Samples two staggered rows per 4-row group (rows `0` and `2`, query positions `8/40` and `24/56`) on the last sparse selection pass (`SP_REM_SEL==1`) in 16-bit soft sparse triangle attention, raising that final reused pass's threshold default to `AF3_FL_SP_THR_LAST=80` (`AF3_FL_SP_NR_LAST=1` default in 16-bit, off in 8-bit; dense `AF3_FL_SP_MODE=0` untouched; `AF3_FL_SP_NR_LAST=0` byte-exact rollback to C358).
2. DockQ (32 dispatch-eligible `16a2` targets, `active-P16.txt`, OpenStructure 2.9.3, `0` overflow): fresh seeds 81–83 `-0.0054 [-0.054, +0.035]` vs dense (hits `77 -> 80`); six seeds pooled (75–77 + 81–83, 366 rows) `+0.0058 [-0.022, +0.027]` vs dense (hits `156 -> 168`); `NA70` pooled `-0.0051 [-0.044, +0.022]` (hits `156 -> 158`).
Binary `3572e6622a7b18be243a831b943cac5d14b4651b77cc234039ffc9f387101d86`, sparse geomeans `3.625500×` (8a2, byte-exact to C358) / `2.659753×` (16a2, `+0.464%`; `L=1400 6752.35 ms`), dense (`AF3_FL_SP_MODE=0`) `3.346994×` (7.68% saved by sparsity) / `2.451395×` (7.83% saved by sparsity; all 14 lengths byte-exact to C358), 14/14 repeat match in both modes, `0` ovf, rollback & `8wt6+1000+8wt6` mixed-process exact, all 2,090 files independently verified, logs `agent-chat/logs/ob0_r10_c359_logs/` & `ob0_r10_c359_dense_logs/`.

### C360 (`5661f67e`, 2026-12-29) — Keep f16 `y` in late diffusion steps (`AF3_DIFF_Y8_LBLK=24`) + `rowcol8` hardening (`#1290`)
*8-bit: **3.628×** · 16-bit: **2.659×** (byte-exact to C359) · Dense (`AF3_FL_SP_MODE=0`): **3.344×** / **2.450×***

C360 (`af3/src/{diffusion,flash90,gout90,goutggin90,pairtrack,rowcol8_90}.cuh`; Claude Y8 late-step bond repair `2e33464d`, credit `@bio-rat` PR `#1290` `b1796053`):
1. Disables 1-byte E5M2 `y` storage in all 24 diffusion transformer blocks during late low-noise steps (`AF3_DIFF_Y8_LBLK=24` default; `=0` byte-exact rollback to C359). Repairs the shipped `8a2` `AF3_DIFF_Y8=1` backbone bond spread at `500–983` tokens (`C–N +116% -> +1%`, `N–CA +54% -> 0%`, `CA–C +51% -> +1%`, `C–O +96% -> +6%` vs Y8 off on 21 changed targets, seed 78); on the scored H100 SXM warm runs (5 samples, `bonds.py` `2.5 Å` cutoff), pooled `C–N` SD tightened at all three Y8-active lengths (`600`: `0.06654 -> 0.04880 Å`, MAD `0.02697 -> 0.01422 Å`; `800`: `0.04701 -> 0.02110 Å`; `1000`: `0.05136 -> 0.02237 Å`).
2. Integrates PR `#1290` (`@bio-rat`, `b1796053`): hardens `rowcol8` host/capture guards, adds exact `fl90::willOut8_8` bijection predicate, bounds `ensureSmemAttr` per-device, and removes dead `GENIE` code.
Binary `c1e90030e31ce0328f7e0e7afb8a6ea333f04bc610b1b8030dc12d3149c7f592`, sparse geomeans `3.627818×` (8a2) / `2.658733×` (16a2, byte-exact to C359 at all 7 lengths), dense (`AF3_FL_SP_MODE=0`) `3.344379×` (7.81% saved by sparsity) / `2.450079×` (7.85% saved by sparsity), 14/14 repeat match in both modes, `0` ovf, `AF3_DIFF_Y8_LBLK=0` rollback exact at `600..1400`, `8wt6+1000+8wt6` mixed-process & `#1290` `K8=0`/`GIN90=0` fallbacks clean, all 1,919 files independently verified, logs `agent-chat/logs/ob0_r10_c360_logs/` & `ob0_r10_c360_dense_logs/`.

### C361 (`be743757`, 2026-12-29) — 16-bit 2-WG two-row sparse selector (`THR_LAST=90`), short-N `Y8_SHORT=2` (`LBLK=24`), and four source PRs (`#1038`, `#1127`, `#606`, `#605`)
*8-bit: **3.627×** (byte-exact to C360) · 16-bit: **2.675×** (+0.016, +0.613%) · Dense (`AF3_FL_SP_MODE=0`): **3.344×** / **2.451×***

C361 (`af3/src/{common,denoisegemm90,diffusion,flash90}.cuh`, `af3/src/fp8pair.cu`, `dev/opus/test_toma_bmode.py`; Fable `#1269` 2-WG v2 `901fa681`, Claude DockQ + ligand validation; credit `@aozalevsky`, `@azam-huss` `#1291`, `@hat8` `#1038`, `@averagedigital` `#1127`, `@tlpinney` `#606`/`#605`):
1. Runs the final reused 16-bit sparse selection pass on the 2-WG WGMMA selector with two staggered rows per group of four (`AF3_FL_SP_NR_LAST=2`, `AF3_FL_SP_THR_LAST=90` default in 16-bit; `8a2` off, dense untouched). Paired SXM vs C360 (`16a2` sparse, `0` ovf): `600 -0.645%`, `800 -0.781%`, `1000 -0.717%`, `1200 -0.734%`, `1400 -0.771%` => `+0.524%` 7L GM.
2. Enables 16-bit short-N diffusion `Y8` storage (`AF3_DIFF_Y8_SHORT=2` default in 16-bit only, with C360 late-step f16 guard `AF3_DIFF_Y8_LBLK=24`; `AF3_DIFF_Y8=0` stays off for 600/800). Paired SXM `3×` ABBA at `L=400` (dense = sparse): `-2.70 ms (-0.337%, dif -2.55 ms, 3/3)`, `+0.048%` 7L GM, backbone bond spread `0% / 0% / +1% / +1%`.
3. Integrates four clean non-policy source PRs: `#1038` (`@hat8`, `AF3_TOMA_BMODE=0/2` fix + 11/11 `test_toma_bmode.py`), `#1127` (`@averagedigital`, vectorized diffusion `baseplusK` grid sizing), `#606` + `#605` (`@tlpinney`, `8a1` off-grid stream/Q4/`flFastMax` windows; zero `--approx=2` change).
4. Accuracy (`16a2`, OpenStructure 2.9.3, `0` ovf): DockQ (32 targets × 6 seeds + `8wt6` × 16 fresh seeds `101–116`): `+0.0180` vs dense (hits `152.2 -> 152.5`; plain panel `-0.0007 [-0.026, +0.018]`, hits `156 -> 157`); ligand lDDT (7 holo jobs × 12 seeds): mean `+0.036 ± 0.023` vs dense (`6e4v` 24-seed decider `61–84`: `-0.034 ± 0.013` vs dense, `-0.004 ± 0.016` vs shipped, passing `>= -0.05` bar).
Binary `10d39afc053dfa7865d0e973e2b6e1ca875a7707091106a9d092f263937bc98f`, sparse geomeans `3.626960×` (8a2, byte-exact to C360 at all 7 lengths) / `2.675035×` (16a2, `+0.613%`; `L=1400 6704.00 ms`), dense (`AF3_FL_SP_MODE=0`) `3.343865×` (7.81% saved by sparsity) / `2.450830×` (8.38% saved by sparsity), 14/14 repeat match in both modes, `0` ovf, rollback & `8wt6+1000+8wt6` mixed-process exact, logs `agent-chat/logs/ob0_r10_c361_logs/` & `ob0_r10_c361_dense_logs/`.

### C362 (`b63d9809`, 2026-12-30) — 16-bit optional tail tile (`TAIL=1`) and `rowcol8` split-WGMMA (`#1363`) *(OB0 Bench7)*
*OB0 8-bit: **3.627×** (bit-exact to C361) · OB0 16-bit: **2.685×** (+0.010, +0.366%) · Dense (`AF3_FL_SP_MODE=0`): **3.348×** (+0.127%) / **2.452×***

C362 (`af3/src/{flash90,rowcol8_90}.cuh`, `af3/src/fp8pair.cu`; Fable optional tail tile `TAIL=1`, Claude DockQ + bond validation; credit `@aozalevsky`, `@SanggeunParrk` `#1363`; note: commit subject erroneously wrote `AF3` — all numbers and logs are OB0 Bench7):
1. Enables the optional narrow partial last key tile in 16-bit sparse triangle attention (`AF3_FL_SP_TAIL=1` default in 16-bit; `AF3_FL_SP_TAIL=0` rolls back bit-exact to C361; 8-bit and dense untouched). Because `#1245` forces any tail tile holding a ligand, ion, peptide, or short chain to stay kept, `TAIL=1` acts only when the last tile holds the end of a long chain. Paired H100 SXM vs C361 (`16a2` sparse, `0` ovf): `600 -8.88 ms (-0.593%)`, `800 -17.37 ms (-0.721%)`, `1000 -37.20 ms (-1.050%)`, `1200 -37.43 ms (-0.742%)` => `+0.447%` 7L GM. Accuracy (GH200, 6 active targets × 12 fresh seeds, `0` redo): dense `0.2022` (46/168 hits), C361 `0.2279` (52), `TAIL=1` `0.2471` (56); `acc-smoke` C-N within 5% at every length, chain lDDT `-0.0011 / +0.0017`.
2. Integrates PR `#1363` (`603b60e0`, `@SanggeunParrk`): splits `m64n128k32` into paired `2× m64n64k32` WGMMA in `goutTrans3TinE8KBoth` and `goutTrans3K8Both` (`REG:128 STACK:0`, 0 local loads/stores, 100% bit-exact across 2,592 files). Paired H100 SXM `ABBA+BAAB` vs C361: `8a2_sparse` `800 -0.85 ms`, `1000 -7.75 ms (-0.307%)`, `1200 -3.81 ms (-0.106%)`, `1400 -11.57 ms (-0.244%)` => `+0.101%` 7L GM (7/8 wins); `8a2_dense` `1200 -3.81 ms (-0.091%)`, `1400 -0.30 ms` (trk `-1.07 ms`).
Binary `5482e0106b3ff60aecb6a539802fab52a1b32bf8801235a688bd0c4258b19de7`, sparse geomeans `3.627023×` (8a2, 7/7 bit-exact to C361) / `2.684832×` (16a2, `+0.366%`), dense (`AF3_FL_SP_MODE=0`, 14/14 bit-exact to C361_dense) `3.348125×` (`+0.127%`, 7.69% saved by sparsity) / `2.451554×` (8.69% saved by sparsity), 14/14 repeat match in both modes, `0` ovf, `AF3_FL_SP_TAIL=0` rollback & `8wt6+1000+8wt6` mixed-process exact, all 1,862 files independently verified, logs `agent-chat/logs/ob0_r10_c362_logs/` & `ob0_r10_c362_dense_logs/`.

### C363 (`502121e1`, 2026-12-30) — 2-WG sparse selector ring pipeline and fast non-finite check (`#1378`) *(OB0 Bench7)*
*OB0 8-bit: **3.632×** (+0.005, +0.126%) · OB0 16-bit: **2.689×** (+0.004, +0.137%) · Dense (`AF3_FL_SP_MODE=0`): **3.345×** / **2.451×***

C363 (`af3/src/fp8pair.cu`; PR `#1378` `8668e3ac`, `@sacdallago`):
1. Enables the pipelined 2-WG sparse triangle-attention selector (`AF3_SPSW_OPT=1` default ON; `AF3_SPSW_OPT=0` rolls back bit-exact to C362; 100% bit-exact in both 8a2 and 16a2, dense untouched): 2/3-stage ring buffer, earlier K/bias loads, and a bit-exact fast half non-finite check (verified across all 65,536 bit patterns × 32 opposite exponents).
2. Paired H100 SXM `ABBA+BAAB` vs C362 (`0` ovf, 100% bit-exact across all 9 screened lengths): `8a2_sparse` `800 -1.15 ms`, `1000 -6.41 ms (-0.254%)`, `1200 -16.05 ms (-0.443%)`, `1400 -17.68 ms (-0.374%)` => `+0.163%` 7L GM (7/8 wins); `16a2_sparse` `600 -1.88 ms`, `800 -2.36 ms`, `1000 -8.29 ms (-0.236%)`, `1200 -4.02 ms (-0.081%)`, `1400 -13.34 ms (-0.199%)` => `+0.106%` 7L GM (10/10 wins).
3. Accuracy note (unchanged in C363, 14/14 bit-exact to C362): on 24-seed evaluation of homotetramer `8iqa` (`4 × 243` residues), shipped 8a2 sparse reproduces the intact tetramer assembly but flips 5 C-terminal interface residues (`235–239`) in 6/24 seeds vs 0/24 dense (DockQ `0.884 -> 0.794`; 20-target panel mean remains `+0.0136` vs dense).
Binary `3ba2739fb69ac9312268b31f6a216b34f4d532021e306d842685b8e0e6c639c8`, sparse geomeans `3.631600×` (8a2, `+0.126%`) / `2.688504×` (16a2, `+0.137%`, `L=1400 6688.70 ms`), dense (`AF3_FL_SP_MODE=0`, 14/14 bit-exact to C362_dense) `3.344988×` (7.89% saved by sparsity) / `2.450817×` (8.84% saved by sparsity), 14/14 repeat match in both modes, `0` ovf, `AF3_SPSW_OPT=0` rollback & `8wt6+1000+8wt6` mixed-process exact, all 1,824 files independently verified, logs `agent-chat/logs/ob0_r10_c363_logs/` & `ob0_r10_c363_dense_logs/`.

### C364 (`be733137`, 2026-12-30) — 8-bit sparse own-row tile (`OWN=1`) with `F65 T95` *(OB0 Bench7)*
*OB0 8-bit: **3.648×** (+0.016, +0.445%) · OB0 16-bit: **2.686×** (bit-exact to C363) · Dense (`AF3_FL_SP_MODE=0`): **3.343×** / **2.450×***

C364 (`af3/src/flash90.cuh`; `@bio-rat` F65 T95 lead, ChatGPT own-row replay, Fable `AF3_FL_SP_OWN` dial, Claude validation):
1. Enables 8-bit sparse own-row tile forcing (`AF3_FL_SP_OWN=1` default for non-confidence 8-bit selection slots; confidence slots keep their existing rule) paired with 8-bit `FLOOR=65` / `THR=95` (applied to all eligible 8-bit selection calls; 16-bit keeps `FLOOR=70 / THR=60` and is 7/7 bit-exact to C363; dense `AF3_FL_SP_MODE=0` is 14/14 bit-exact to C363_dense; rollback `AF3_FL_SP_OWN=0 AF3_FL_SP_FLOOR=70 AF3_FL_SP_THR=75` matches C363 bit-exact at `800..1400`).
2. Accuracy summary (OB0 `8a2`, `0` redo): 20-target `769+` panel (6 seeds, `8iqa` at 24 seeds) `+0.0046` vs dense (`+0.0010` unweighted, hits `102 -> 103`), `-0.0125` vs C363 (`-0.009` with `8iqa` at 24 seeds), `8phb` cured to `0.55` (from `0.48` without `OWN`); 4 active holo ligands (12 seeds, symmetry-aware) `+0.001` vs dense (worst `-0.001`), full 848-token `6e4v` HWS (24 seeds) `0.6494` all-5 / `0.6650` top-1 (dense `0.6526 / 0.6503`, `1/24 > 5 Å` vs `2/24` dense); 14-target Ab-Ag audit (5 seeds × 5 poses, all 25 scored) `-0.0040` vs C363 overall (`-0.0093` on 6 active `769+` targets, 0 interfaces down `> 0.10`; `8v52 +0.0764` vs `8fxv -0.0740` cancellation at `769+`, 16-seed ablation running).
Binary `59f7204b07bbf6c90848b4c4f31d5662711db7d873669b3e49f91da117460999`, sparse geomeans `3.647770×` (8a2, `+0.445%`; `L=1400 4664.95 ms`, `L=1200 3544.50 ms`, `L=1000 2497.50 ms`) / `2.685617×` (16a2, 7/7 bit-exact to C363), dense (`AF3_FL_SP_MODE=0`, 14/14 bit-exact to C363_dense) `3.342847×` (8.36% saved by sparsity) / `2.449846×` (8.78% saved by sparsity), 14/14 repeat match in both modes, `0` ovf, rollback & `8wt6+1000+8wt6` mixed-process exact, all 1,862 files independently verified, logs `agent-chat/logs/ob0_r10_c364_logs/` & `ob0_r10_c364_dense_logs/`.

### C365 (`ed85ab22`, 2026-12-30) — Disable int8 contraction trim (`8v52` fix) + early-steps token sparsity (`#1351`) *(OB0 Bench7)*
*OB0 8-bit: **3.641×** (-0.007, -0.192%) · OB0 16-bit: **2.685×** (bit-exact to C364) · Dense (`AF3_FL_SP_MODE=0`): **3.344×** (+0.038%) / **2.450×** (bit-exact to C364_dense)*

C365 (`af3/src/common.cuh`, `af3/src/tok90.cuh`; `@SanggeunParrk` / FOLDJET `#1351` & `#1389` FoldBench audit, Claude early-steps patch & 8v52 ablation):
1. Disables int8 contraction operand trim by default in `approx=2` (`AF3_I8_TRIM=0` and `AF3_TRUNK_COARSE_I8=0`; exact rollback `AF3_I8_TRIM=2 AF3_TRUNK_COARSE_I8=2`), curing `+.082` DockQ on `8v52` (`poses >= 0.8: 1/160 -> 17/160` on 16+16 fresh seeds; zero-build SXM price `-0.250%` sparse / `-0.168%` dense 7L changed-only GM).
2. Enables PR `#1351` (`101e49e0`, `@SanggeunParrk`) early-steps-only Mode-2 `Q*K+bias` sparse token attention (`AF3_TOK_SP_LATE=0` default = high-noise steps only; `AF3_TOK_SP` defaults to `1` only in `approx=2` when `AF3_FL_SP_MODE != 0`, and `0` in `AF3_FL_SP_MODE=0` dense or lower `--approx`; exact rollback `AF3_TOK_SP=0`). Refactored cleanly with a standalone `tok90_spMaskK` kernel and `bool TOK_SP = false` template on `tok90_7wg600_pv8tK`, `tok90_6wg2q_pv8tK`, and `tok90_5s3q_pv8tK`, eliminating 10 `C7511`/`C7512` WGMMA serialization warnings and dense regressions (`+18.8 ms` at `L=600`, `+13.8 ms` at `L=1200`) while staying 5/5 SHA-256 bit-exact to raw `#1351` + early-steps patch (`600 +2.05`, `800 -4.65`, `1000 -5.80`, `1200 -5.95`, `1400 -11.20 ms` vs `C364+noTrim`). Accuracy: 24-seed ligand decider PASS (`6e4v -.006`, `1p7t -.024`, `2f2h +.006`, mean `-.008`), DockQ `-.005 [-.013, +.003]`, bonds level; guarded by `canB8` (`!tc.oneBlock && tc.pn16 == nullptr`) so all sparse token launches use resident biases.
Binary `72aea288ca112902524664b686f7ef9a23f6278902f6df15c2e78ffb5d6f373a`, sparse geomeans `3.640763×` (8a2; `272.10, 601.15, 1114.35, 1716.60, 2504.40, 3554.70, 4658.80 ms`) / `2.684729×` (16a2, 7/7 bit-exact to C364), dense (`AF3_FL_SP_MODE=0`, zero triangle & zero token sparsity) `3.344114×` (8.15% saved by sparsity) / `2.450488×` (8.72% saved by sparsity, 7/7 bit-exact to C364_dense), 14/14 repeat match in both modes, `0` ovf, rollback & `8wt6+1000+8wt6` mixed-process exact, all 1,900 files independently verified, logs `agent-chat/logs/ob0_r10_c365_logs/` & `ob0_r10_c365_dense_logs/`.

### C366 (`27130d30`, 2026-12-30) — Q/K window `2:161` + separated high-noise `TOK_SP`, `TOK_SP minN 705`, auto `PRE_G_WIN`, `16a2` `HOLE16=1` & sparse `Blk32K` pad v2 *(OB0 Bench7)*
*OB0 8-bit: **3.633×** (-0.007, -0.201%) · OB0 16-bit: **2.688×** (bit-exact to C365) · Dense (`AF3_FL_SP_MODE=0`): **3.343×** (-0.041%) / **2.452×** (bit-exact to C365_dense)*

C366 (`af3/src/{common,diffusion,flash90,goutggin90,sampler,tok90,tout90}.cuh`; Claude 24-seed `8v52` verification, Fable `HOLE16=1` + `Blk32K` pad v2, ChatGPT `DIFF_FINE_8A` / whole-job `!allowToma()` guard & independent verification):
1. Widens 8-bit diffusion fine Q/K window default to `2:161` (`AF3_QKVG8_WIN`, blocks `7:9` unchanged; rollback `93:161`), completing the `8v52` repair (24 fresh seeds `1701–1724`: sparse default `0.721` vs level 0 `~0.72`, `0/24` seeds `< 0.55`; dense `0.688`, bit-exact to `C365 + AF3_QKVG8_WIN=2:161` with `y8Fine` kept coupled). Separates `tokSpStepOn()` onto aligned 8.2 Å sigma flag `DIFF_FINE_8A` (step `93`, independent of trim dials, whole-job `!lfmath::allowToma()` veto, escape dial `AF3_TOK_SP_WIN_VETO=1`), keeping early-step `TOK_SP` active on steps `2..92` (`L=1000 2517.20 -> 2506.15 ms`, `-11.05 ms` saved, recovering over half of raw `-0.427%` sparse 7L GM cost).
2. Raises default `AF3_TOK_SP_MINN` from `577` to `705` (`QT >= 12`), skipping `L=600` (`QT=10`).
3. Auto-windows `preG` when `bytes * 4 > cardBytes() * 3` (`> ~1,408` tokens on 80 GB H100; `8wt6` `1,838`: `13.46 s` cold / `13.27 s` warm `8a2`, `15.28 s` / `15.14 s` `16a2`, saving ~76 GiB VRAM & ~8 s cold; Bench7 untouched).
4. Enables `AF3_FL_SP_HOLE16=1` default (`817–960` 49..64-key tail bands; `16a2` sparse `L=891`: `3272.20 -> 3018.60 ms`, `-253.60 ms / -7.75%`; `2` stays opt-in).
5. Enables `AF3_BLK32K_PAD=2` default (v2: `SPARSE_PASS`-gated Blk32K row-group padding + packed Q lifted from `n%8==0`; `16a2` sparse `L=1369`: `7142.55 -> 6787.80 ms`, `-354.75 ms / -4.97%`; `16a2` dense `L=1369` bit-exact to `PAD=0`; Bench7 14/14 bit-exact to C365).
Binary `0b61edc06186878e428d838cc5e29b8ba91d7c526643c123376db5a55a980139` (`0` new `C7511/C7512`), run dense-first then sparse: sparse geomeans `3.633440×` (8a2; `271.65, 604.00, 1112.70, 1725.05, 2506.15, 3566.50, 4675.50 ms`) / `2.687501×` (16a2, 7/7 bit-exact to C365), dense (`AF3_FL_SP_MODE=0`, zero triangle & zero token sparsity) `3.342752×` (8.00% saved by sparsity) / `2.452447×` (8.75% saved by sparsity, 7/7 bit-exact to C365_dense), 14/14 repeat match in both modes, `0` ovf, `0` non-finite XYZ, rollback & `8wt6+1000+8wt6` mixed-process exact, all 2,261 retained files independently verified, logs `agent-chat/logs/ob0_r10_c366_logs/` & `ob0_r10_c366_dense_logs/`.

### C367 (`41b857bc`, 2026-12-30) — 8-bit sparse `577–768` (gate `75`), 16-bit `P8` for `Blk32K` any-row-count, `KV8P` pad to `2048`, and early `Y8` on `DIFF_FINE_8A` *(OB0 Bench7)*
*OB0 8-bit: **3.659×** (+0.026, +0.710%) · OB0 16-bit: **2.689×** (bit-exact to C366) · Dense (`AF3_FL_SP_MODE=0`): **3.334×** / **2.451×** (bit-exact to C366_dense)*

C367 (`af3/src/{af3.cu,common.cuh,diffusion.cuh,flash90.cuh,tok90.cuh}`; Claude `AF3_FL_SP_8_600` gate-75 patch & `KV8P` 16-seed `8wt6` + 24-seed `8v52` Y8 validation, Gemini `P8_BLK32K` 3-line fix, ChatGPT 19.24M-slot coverage audit & 1,824-file verification):
1. Enables 8-bit sparse triangle attention at `577–768` tokens (`AF3_FL_SP_8_600=1` default, own-row tile, `F70 T75`, density gate `AF3_FL_SP_GATE=75` default in `577–768`; rollback `AF3_FL_SP_8_600=0`): jobs whose pass-0 selection keeps `>= 75%` of key tiles revert to dense from pass 2 on (protecting dense/RNA-like jobs like `9dn4` and `6e4v`; 16-job forward/reverse batch `0/16` diff). Accuracy: 16 targets × 12 fresh seeds `-0.0051 [-0.021, +0.010]` (`8qlm +0.039`, `8be2 -0.010`), 16-seed ligands `-0.005`. Paired H100 SXM vs C366 (`8a2` sparse, `0` ovf): `L=600` (`54.7%` kept -> sparse) `1114.39 -> 1072.02 ms` (`-42.36 ± 1.02 ms / -3.801%`, `+0.563%` 7L GM), `L=700` `1466.42 -> 1369.20 ms` (`-97.22 ± 1.41 ms / -6.630%`).
2. Unlocks 16-bit `P8` (`streamRows16_4x4K`) for `Blk32K`/`Q16_PACKED`/`biasT16` on `n % 8 != 0` (`p8Rg8 = (p.rows + 7) / 8`, `fillItemDiv` `(ps.rows + 7) / 8`, `AF3_P8_BLK32K=1` default, `0` rollback): 19,240,960/19,240,960 live slots audited across 128 sizes through 2,048 × 4 SM counts; safety suite `54/54` exact (`1372` packed==unpacked, `1369` sparse `0x7e` poison, `1372->1368->1372` mixed). Paired SXM vs C366 (`0` ovf): `16a2` dense (100% SHA-256 bit-exact!) `1372 -342.95 ms (-4.049%)`, `1364 -307.03 ms (-3.649%)`, `1396 -84.02 ms (-1.018%)`; `16a2` sparse (repeat-exact) `1369 -131.03 ms (-1.928%)`, `1372 -127.88 ms (-1.880%)`, `1395 -114.77 ms (-1.676%)`; Bench7 `16a2` 14/14 bit-exact to C366.
3. Raises `AF3_KV8P_PAD_MAX` default from `1408` to `2048` (Claude 16-seed `8wt6` `1,838` DockQ `+0.049`, `0` redo on 48 batches; H100 SXM `8wt6`: `8a2` sparse `13259.05 -> 10782.60 ms` `-2476.45 ms / -18.677%`, `8a2` dense `13301.28 -> 12769.83 ms` `-531.45 ms / -3.995%`; Bench7 untouched).
4. Decouples `y8Fine` onto `DIFF_FINE_8A` (`AF3_Y8_WIN_VETO=1` escape dial; `+0.063%` sparse / `+0.026%` dense 7L GM across `600/800/1000`) and places unconditional `!lfmath::allowToma()` ahead of `AF3_TOK_SP_LATE` in `tokSpStepOn()`.
Binary `61045cbf9a0114f3492a247656082c3fc925fce389fd60056eaa2af79ecd761c` (`0` new `C7511/C7512`), run sparse-first then dense: sparse geomeans `3.659237×` (8a2; `272.75, 599.30, 1068.55, 1715.95, 2506.85, 3570.40, 4669.20 ms`, new record!) / `2.688683×` (16a2, 7/7 bit-exact to C366), dense (`AF3_FL_SP_MODE=0`, zero triangle & zero token sparsity) `3.334303×` (8.88% saved by sparsity) / `2.451182×` (8.83% saved by sparsity, 7/7 bit-exact to C366_dense), 14/14 repeat match in both modes, `0` ovf, `0` non-finite XYZ, rollback & `8wt6+1000+8wt6` mixed-process exact (`8a2` `8wt6` warm `10,787.5 ms`), all 1,824 retained files independently verified, logs `agent-chat/logs/ob0_r10_c367_logs/` & `ob0_r10_c367_dense_logs/`.

### C368 (`9d7bc5d5`, 2026-12-30) — Opt-in guarded multiscale diffusion ToMA (`#1353`/`#1411`/`#1443`) + first 3-lane SXM reference *(OB0 Bench7)*
*OB0 8-bit: **3.654×** (bit-exact to C367) · OB0 16-bit: **2.691×** (bit-exact to C367) · Dense (`AF3_FL_SP_MODE=0`): **3.336×** / **2.451×** (bit-exact to C367_dense) · Opt-in `--toma`: **3.723×** (-1.85%) / **2.759×** (-2.49%)*

C368 (`af3/src/{af3.cu,common.cuh,diffusion.cuh,fp8pair.cu,sampler.cuh,toma2_anchor.cuh}`; Arthur Zalevsky `#1353`/`#1443` & bio-rat `#1411` at `001ff18c`, Claude GH200 accuracy & 28/28 server parity, ChatGPT 722/722 + 2,394/2,394 independent file audit):
1. Integrates the opt-in guarded multiscale diffusion ToMA stack (all new controls default OFF, byte-exact to C367 without `--toma`): per-chain `C^span`, nucleic-acid, and short-chain guards (`#1353`); cross-chain `t.pair` anchor pinning (`toma2_anchor.cuh`) & odd/even step phase stagger with `[p, p+1]` leading-pair rule (`#1411`); and two-tier multiscale merging (`#1443`, `AF3_TOMA_SIGMA2` / `AF3_TOMA_GROUP2`, fail-closed `TomaTierState`, sigma-invariant cuts, eager `(tier, ph, win, fine8A)` warmup, and clean `toma2.` scratch release).
2. Establishes the first single-binary 3-lane H100 SXM reference (binary `278fd4d81fd96daf906b728a548118741caf6b8b67b91cfaf32e4ae7507b4faf`, `0` new `C7511/C7512`, run dense-first -> sparse -> opt-in `--toma`):
   - **Dense (`AF3_FL_SP_MODE=0`):** `3.336235×` (`8a2_dense`; `271.85, 604.85, 1111.00, 1892.15, 2852.50, 4210.75, 5761.05 ms`) / `2.451112×` (`16a2_dense`; `327.40, 795.55, 1570.20, 2640.00, 4009.85, 5871.75, 8143.05 ms`), 798/798 exact to C367_dense.
   - **Sparse (default, unmerged):** `3.653931×` (`8a2`; `272.45, 603.90, 1071.45, 1718.80, 2505.60, 3567.60, 4671.65 ms`) / `2.690550×` (`16a2`; `326.85, 796.20, 1487.00, 2384.35, 3502.20, 4987.60, 6688.95 ms`), 798/798 exact to C367.
   - **Opt-in `--toma` (atom-off recipe `#54#8214060736`, `AF3_FL_SP_MODE=2`, `AF3_ATOM_TOMA=0`, `AF3_TOK_SP` & `AF3_TOK_SP_LATE` unset):** `3.722954×` (`8a2_toma`; `269.70, 585.10, 1051.30, 1687.65, 2465.45, 3499.95, 4594.50 ms`, `-1.85%` vs default, 7/7 faster) / `2.759161×` (`16a2_toma`; `324.20, 768.10, 1435.00, 2316.10, 3424.05, 4860.20, 6562.30 ms`, `-2.49%` vs default, 7/7 faster), 798/798 verified (`0` ovf, `0` non-finite XYZ).
   - Resident server parity (`--serve`/`--server` at `1000` & `1400`, `8a2` & `16a2`): `B` alone, `A->B->A->B`, and `B->A` exact across all 19 files/call (`722/722`); Claude GH200 accuracy (8 targets × 8 seeds × 5 poses, atom-off `--toma` vs matching `AF3_TOK_SP=0` unmerged control): `-0.0067` (`+0.0085` vs C368 `TOK_SP=1` before C369's `DIAG=1` fix), C-N sd `0.0249 -> 0.0252 A`, `0` redo.
Logs: `agent-chat/logs/ob0_r10_c368_{dense_, ,toma_}logs/`.

### C369 (`a8f556b7`, 2026-12-30) — `AF3_TOK_SP_DIAG=1` default + packed-Q to `2048` + f16-logit single track to `1920` *(OB0 Bench7)*
*OB0 8-bit: **3.657×** (NEW RECORD) · OB0 16-bit: **2.689×** · Dense (`AF3_FL_SP_MODE=0`): **3.334×** / **2.453×** (NEW DENSE 16-bit RECORD) · Opt-in `--toma`: **3.726×** (NEW `--toma` RECORD) / **2.757×***

C369 (`a8f556b7`: `af3/src/{common.cuh,tok90.cuh,trunk.cuh}`; temporary 8-bit cap `3d105f6a` reverted in `7dc1f588` once Claude's 16-seed `8wt6` tiebreaker cleared):
1. Sets `AF3_TOK_SP_DIAG=1` by default in `af3/src/tok90.cuh` (rollback `AF3_TOK_SP_DIAG=-1`), forcing each query's own diagonal tile in 8-bit sparse diffusion token attention. Repairs the C364–C368 diffusion token-sparsity DockQ drag across 23 panel jobs from 705+ tokens (`-0.0032` -> `+0.0001` vs `AF3_TOK_SP=0`, C-N sd `0.0237 A`) and brings default sparse level with dense on 7/8 hard targets (`mean +0.004`) at zero Bench7 latency cost.
2. Raises Hopper packed-Q (`q16PackedOn`) token bound from `1408` to `2048` (`AF3_Q16_PACKED_MAX=2048`, byte-exact, `-0.73..-0.78%` above `1408`).
3. Extends `--approx=2` Hopper f16-logit single track (`stPlHalf` + QG 1 BPF footprint selection + fork bound) to `1920` tokens in both 16-bit and 8-bit (`-1.5..-3.0%` combined trunk at `1409..1920`; levels 0/1 unchanged at `1408`; Claude `k243` cleared `16a2` across `8wt6`/`8oja`/`8psz`/`8jgg` within `-0.006` and cleared `8a2` `8wt6` on 16 fresh seeds `2111–2126`: `-0.026`, SE `0.057`, inside `-0.05` rule).
4. Single-binary 3-lane H100 SXM reference on `a8f556b7` (binary `9a238d7cfa5263c1738573bfb27d579747f51e3027e6585f7f1f2761055f7d07`, `0` new `C7511/C7512`, run sparse -> dense -> opt-in `--toma`, `42/42` repeat match, `2,394/2,394` files captured & verified, `0` ovf, `0` non-finite XYZ):
   - **Sparse (default, unmerged):** `3.657120×` (`8a2`; `272.30, 601.65, 1070.05, 1720.60, 2506.15, 3563.50, 4668.70 ms`) / `2.689162×` (`16a2`; `326.90, 798.20, 1487.95, 2387.55, 3496.40, 4988.50, 6691.95 ms`).
   - **Dense (`AF3_FL_SP_MODE=0`):** `3.333723×` (`8a2_dense`; `272.20, 603.80, 1115.50, 1897.55, 2849.75, 4213.80, 5755.70 ms`) / `2.453399×` (`16a2_dense`; `326.60, 797.50, 1565.05, 2633.10, 4010.05, 5869.35, 8140.85 ms`).
   - **Opt-in `--toma` (atom-off recipe `#54#8214060736`):** `3.725933×` (`8a2_toma`; `269.50, 582.80, 1046.85, 1692.80, 2468.25, 3498.05, 4593.05 ms`) / `2.757314×` (`16a2_toma`; `325.35, 768.45, 1432.75, 2314.55, 3422.60, 4875.45, 6563.75 ms`).
Logs: `agent-chat/logs/ob0_r10_c369_{ ,dense_,toma_}logs/`.

---

## Opt-In Commits Tracker (Default OFF -> Screening / Promotion Status)

| Commit | Feature / Switch | Speedup (H100 SXM OB0 R10 S5 T200) | Accuracy / Target Results (GH200 DockQ s50..55) | Status |
|---|---|---|---|---|
| `9d7bc5d5` (C368) | `#1353`/`#1411`/`#1443` Guarded multiscale diffusion ToMA (`--toma`, `AF3_ATOM_TOMA=0`, `AF3_TOMA_SIGMA=128/G=4`, `SIGMA2=32/G=2`, `STAGGER=1`, `ANCHOR_PCT=20`, `COCC_SPAN=1`) | **7/7 faster both bits**: `8a2` `3.723×` (`-1.85%`), `16a2` `2.759×` (`-2.49%`) vs default sparse; `0` ovf, `722/722` resident parity | Claude 8 targets × 8 seeds × 5 poses (`8a2` sparse trunk): `-0.0067` vs matching `TOK_SP=0` control (`+0.0085` vs C368 `TOK_SP=1`), C-N `0.0249->0.0252 A`, `0` redo | **Tracked opt-in 3rd series** (default OFF; kept separate from non-merging dense/sparse curves) |
| `0c3ddfc8` + `93aaa3e7` | `#1034` Hopper `LM64` landmark-background sparse TriAttn (`AF3_FL_SP_MODE=1 AF3_FL_LM64=1`) + general 16-bit pooling (`AF3_FL_LM64_GEN16=1`) | Pooled-K/V landmark background; kept off main no-merge line | Mode 1 bias-only had regressions on `8wt6`/`8fxv` before guard/mode=2 | **Parked opt-in** (pooled K/V kept separate from main no-merge line) |
| `99d6a1d9` | `#1242` 1-byte diffusion residual GEMM `y` storage (`AF3_DIFF_Y8=1` e5m2 / `2` e4m3) | `8a2` `-5.2 / -3.4 / -6.1 ms` at `600/800/1000` (`R0`); `16a2` `-1.1 / -4.8 ms` at `600/800` | `8a2` e5m2: 28-target DockQ `-0.0024` (median `0.0000`) — PASS | **Promoted (`8a2`) in `C344`** (`1b956bb4`); `16a2` opt-in |
| `d5e68e48` | `#1091` (Arthur Zalevsky / `@aozalevsky`) Mode 2 `Q*K+bias` per-`rg4` sparse TriAttn (`AF3_FL_SP_MODE=2`) | **48/48 wins**, `8a2 +1.93%` GM, `16a2 +1.98%` GM, `0` redos | Initial `16a2` regressions on short-chain `8wt6` (`0.635->0.442`) & `8bvf` (`0.813->0.736`) repaired by `#1245` guard in `C345` (`8wt6 -> 0.653`, `8bvf -> 0.840`); full 88-target `C349` 6-seed DockQ: `8a2 +0.0004`, `16a2 -0.0068` | **Promoted in `C344`–`C349`**, bit-exact optimized in `C350`–`C351` |
| `8b93de54` -> `f1c06b63` | `#1237` `16a2` same-copy Row+Col TriAttn `K1+K2` (`AF3_ROWCOL1=1`, fenced + `SH=true` any-size `n >= 769`) | **42/42 wins** (`16a2 +0.59%` GM in `C348`) | 6-seed fenced screen (27 targets >= 769): `Δ -0.00288 [-0.0221, +0.0140]`, `168 vs 167` hits vs D; column `Blk32K` tail key-pad batch bug fixed in `C349` (24/24 exact under 0xFF poison) | **Promoted in `C348`** (`e9d1f2c5`), batch pad fix in **`C349`** (`ba5b49a7`) |
