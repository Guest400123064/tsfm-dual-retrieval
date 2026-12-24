# Audit & Decision Log (Gaps Found & Fixes Applied)

A running record of methodological gaps, code bugs, falsified branches, and
design pivots encountered while building `tsfm-dual-retrieval`. Intended as a
walkthrough reference before final paper drafting.

---

## 1. Exp 00 — Copy-Band Paradox Replication (`experiments/00_copy_bands/`)

- **Initial setup:** Replicated the pure-tone 60-band probe (`b ∈ {0.25..15}`,
  16 phases, `L=16`, `P=32`) on `Timestral-209M` vs `ci-proto`.
- **Gap caught (batch leakage in `ci-proto`):** `ci-proto` has cross-variate
  TTA/joint attention enabled by default, which would leak information across
  independent rows of a batch.
- **Fix:** Disabled cross-series sharing in `src/retrieval/backends.py`
  (`tta_overrides={"static_groups": 0, "joint_neighbours": 0, "chunk_joint": 0}`).
- **Outcome:** Clean replication — Timestral fails exclusively on integer copy
  bands (median `0.117`, worst `b=15` at `0.98`) vs rotation (`0.0014`);
  `ci-proto` shows no integer-band notch (`0.0030` vs `0.0057`).

## 2. Exp 01 — Single-Token Equivalence & Diagonal Mask (`experiments/01_single_token/`)

- **Gap 1 (causal normalization confound):** Timestral computes causal
  per-patch `asinh` running statistics. Therefore, comparing raw `L=1` vs
  `L=16` is confounded on fractional rotation bands (different running mean/std),
  and even the `diag` attention mask at fixed `L=16` still leaks earlier-patch
  normalization statistics into the last token.
- **Gap 2 (pre-registered threshold misses caught by clean-context audit #1):**
  - `R² > 0.95` vs `L16` held on **9/15** copy bands (median `0.968/0.967`,
    min `0.83`), not all 15/15; `b=1` and `b=6` degraded ~10× under `diag`.
  - Rotation-band `L1`/`diag` floor was `~0.15` (parametric single-patch map),
    not the pre-registered `≥ 0.8`.
  - No `L ∈ {1,2,4,8,16}` sweep was run for Timestral (only endpoints `L1` and
    `L16`), so "flat vs charging" could not be claimed strictly.
  - 4/960 `L=1` contexts at `b=0.25` were strictly non-negative, triggering
    Timestral's `clip_nonnegative` artifact.
- **Fix:** Softened `01_single_token/README.md` to state exact counts (9/15,
  ~84× per-band median / 93–122× raw median ratio), framed the causal `asinh`
  leak as an open diagnostic hypothesis (rather than claiming exact `L=1`
  equality), and documented `ci-proto` differencing TTA triggers (18/960 at
  `L=1`, never on copy bands).

## 3. Exp 02 — Double Dissociation on OOV Motifs (`experiments/02_double_dissociation/`)

- **Gap 1 (bug in `walk` motif caught by clean-context audit #1):** Original
  `walk` construction took cumulative sums without linear detrending, leaving a
  random ramp that inflated Timestral `K=1` NMSE to `1.82` for the wrong reason.
- **Fix:** Added OLS linear detrending in `src/retrieval/motifs.py` + unit test
  `test_walk_is_detrended`, and re-swept `walk` (corrected `K=1`: `1.108`).
- **Gap 2 (context-length & cycle-count confounds):** In the main sweep,
  context length grows as `3K` patches, confounding `K` with long-context decay
  for `ci-proto`; and `K=1` had only 3 cycles.
- **Fix:** Added two dedicated controls (`scripts/controls.py`):
  - **Control A (`fixed_length = 96` patches, white):** `ci-proto` still rises
    monotonically `0.036 → 0.990` across `K=1..32`, ruling out long-context
    decay. (Audit #2 caught that our prose omitted Timestral's `K=1 = 0.980`
    before stating `0.002–0.004` for `K ≥ 2`; fixed in both READMEs.)
  - **Control B (`K=1`, 3/16/64 cycles):** Timestral improved partially on
    `smooth` (`0.620 → 0.183`) and `walk` (`1.108 → 0.788`) while staying
    deadlocked on `white` (`1.001 → 0.982`), qualifying strict length-invariance
    and aligning with Exp 01's causal normalization leak.
- **Gap 3 (overclaim on `ci-proto` state capacity & padding):**
  - Audit #1 found `ci-proto` pads contexts internally to power-of-two patch
    counts with leading NaNs (documented in caveats).
  - Audit #1 & #2 flagged that large-`K` failure in `ci-proto` is forecast
    **amplitude collapse toward zero** (not waveform blur) and removed an
    uncited `~10^5` state-entry claim, attributing it conservatively to
    pretrained long-lag decay/retrieval dynamics.

## 4. Exp 03 & Exp 04 — Falsification of Pure-Tone / LCM Cliffs & Pivot to Motif Arm

- **Major falsification (scientific pivot):** Original plan predicted sharp
  `L = M + 1` cliffs on slow-rotating pure tones (`03a`) and `L = LCM + 1`
  cliffs on two-tone superpositions (`04`). **Both were completely falsified:**
  Timestral extrapolates single tones to `0.0030–0.0120` by `L = 2` and two
  tones to `0.007–0.017` by `L = 4 ≪ LCM`. Even `04`'s "oov" arms used
  fractional bands, which still sat inside the 2-token parametric extrapolator.
- **Pivot & fix:** Reframed `03a` and `04` honestly as **Diagnostic A** (ruling
  out the strawman "literal whole-patch parrot" hypothesis and establishing a
  fast 2–4-patch local spectral extrapolator). Added **`03b` (white `M`-patch
  motif cycles, `M ∈ {6,8,10,12}`)** where no parametric continuation exists —
  which immediately revealed the exact `L = M + 1` repetition-triggered
  successor-copying cliff (`L = M = 1.000` across all `M`, single-step 13–25×
  drop at `L = M + 1`). The original interpretation as proof of content-based
  rather than positional copying was **invalid and is superseded by Section 12**.
- **Numbers audit fix (audit #2, C4):** Corrected `03a` tone-arm summary ranges
  in `03_recall_cliff/README.md` and `docs/README.md` to exact JSON values
  (`L=2: 0.0030–0.0120`, `L=20: 0.0005–0.0021`, `ci-proto` `b8/b7` short-`L`
  ratio up to `37.3×` at `M8, L3`, not `~18×`).

## 5. Exp 05 — Cold-Start Basin, Harmonic Contagion & Parity-Carrier Dithering (`experiments/05_cold_start_basin_and_dither/`)

- **Scope pivot:** Pruned premature scaffolding (`05_toy_pretraining`,
  `06_alignment_backfire`, `model.py`, `corpus.py`, `alignment.py` — preserved
  in commit `a064e87` for later reuse) after exploratory probes revealed finite
  cold-start basin escape and training-free `DC (+1/-1)` parity-carrier
  dithering.
- **Gaps caught by external feedback & clean-context audit #2 (C1–C3, M2–M7):**
  1. **Arithmetic anchor confound (`b = 0.37`):** Over 16 patches, `8 × 0.37 =
     2.96 ≈ 3` creates a near-in-phase `ΔL = 8` match anchor.
     - *Fix:* Added anchor-free `iid` noise, strictly monotone `linear_ramp`,
       `slow(b=0.02)`, plus a context-length sweep `L ∈ {2..16}` on `b=0.37`
       (recovers by `L = 5`, plateaus `L = 6–8` well before `L = 9`).
  2. **Confounded `vs_clean` & redundant `pert_copy` in harmonic contagion (C1):**
     Scoring total prediction `pred` against `0.7·b4` conflated error in `b4`
     with the orthogonal `0.3·b15` signal (even a perfect oracle has `vs_clean
     = 0.1837`). `pert_copy` was just `vs_total` times a constant.
     - *Fix:* Replaced with exact 32-point **orthogonal subspace projections**
       (`b1_err`, `b2_err`, amplitude retention `b1_amp`/`b2_amp`) + separate
       `0.7·b4` / `0.3·b7` / `0.3·b15` baselines, confirming true 223–329×
       contamination of the orthogonal `b4` subspace (`0.0003 → 0.0670/0.0988`).
  3. **Misleading "~2%–5% dead zone" wording & mixed metrics (C2, M5):**
     Different perturbation shapes had 5× different amplitude thresholds.
     - *Fix:* Parameterized the basin by **adjacent-patch RMS divergence
       `d = RMS(p_{k+1} - p_k) / std(x)`**, collapsing coherent drifts onto
       `d ≈ 0.02–0.06` and incoherent `iid` onto `d ≈ 0.07–0.14`; separated
       metrics cleanly in `plot.py`.
  4. **Dithering overclaims & missing controls (C3, M4, M7):**
     Original sweep lacked `scale_by_std=True`, averaged `rand` over only one
     seed-0 pattern, lacked `no_subtract` / `wrong_sign` ablations, and claimed
     exact "algebraic reversibility" despite nonlinear `asinh` normalization.
     - *Fix:* Enabled `scale_by_std=True`, per-row independent `rand` patterns,
       `phase_grid(16)` alignment with Exp 00–03, stationary `ar1_0.95` with
       500-step burn-in (reported honestly instead of omitted), model-level
       `no_subtract`/`wrong_sign` ablations + measured DC pass-through gain
       (`0.901–0.986`), and expanded `tests/test_dither.py` to 20 tests.

## 6. Multi-Model Discovery & Exp 06 (`experiments/06_multimodel_replication/`)

- **Pivot from TimesFM 2.5 to `google/timesfm-3.0-pytorch` (2026-08) +
  `amazon/chronos-2` (`P=16`):**
  - `TimesFM 3.0` (`P=32`, 20L causal RoPE, no value-stream pos/sink) replicates
    the full `K=1` deadlock (`1.043`) vs `K=2..32` (`0.0096–0.0152`)
    dissociation and has a wider cold-start basin than Timestral (~5–8× `iid`,
    ~5–10× `slow b=0.37`, ~2.5–5× `linear_ramp`; still deadlocked at 50% `iid`
    noise). Per-row zero-mean `rand(1.0)` parity dithering cuts `b=15` from
    `1.7062 → 0.0269` (63×) and `repK1` from `1.0806 → 0.0197` (55×).
  - `Chronos-2` (native `P=16`, RoPE) is immune to `K=1` zero-IDF
    (`0.0019–0.0032`) while retaining the exact `L = M + 1` 1-gram motif cliff
    (`L=8: 1.002 → L=9: 0.0123`). Source inspection & ablation caught an initial
    wrong assumption: zeroing `context_time_enc` alone does NOT break `K=1`
    (`0.0023 → 0.0025`), whereas masking `reg_token` degrades **both** `K=1`
    (85×, `0.196`) and `K=2` (58×, `0.133`) — global routing degradation in a
    bidirectional T5 encoder rather than a `K=1`-specific effect.
- **Audit #3 (`agent-8`) fixes applied to Exp 06:**
  - Clarified `forecast_timesfm3_diagonal` blocks attention routing only (while
    cumulative RevIN / linear detrending remain active).
  - Fixed pass-through gain estimator from `(pred_dither - y)` to unbiased
    `(pred_dither - pred_bare)` (`rand` gain `0.876–0.922`, `DC` `0.958–1.001`).
  - Corrected exact orthogonal contagion ratios from rounded 25×/18× to exact
    **20.5× / 14.4×**, and qualified `Chronos-2` as native `P=16` grid.

## 7. Exp 07 Controlled Pretraining — Early Smoke-Test Catch

- **Gap caught in 2000-step GPU smoke test (`motif_ks=(1,2,4,8)`):** Including
  `K=1` white-noise cycles in the training mixture taught even bare `2L-RoPE` a
  single-patch identity shortcut (`K=1 = 0.0395`), leaking onto OOV `K=1`.
- **Final 8000-step × 2-seed outcome & honest caveat:** All 16 runs confirm
  exact zero-confound double dissociation (`2L-RoPE` `K=1: 0.83/0.92 → K=8:
  0.026/0.028` vs `2L-SSM` `K=1: 0.019–0.021 → K=8: 0.34/0.40`), causal notch
  relocation (`b=7.0: 1.266 → 0.0015`, `b=8.0: 0.0013 → 1.084`), and zero-data
  cures (`2L-RoPE+<BOS>` cuts `K=1` 330–380× and `b=7.0` 29×; `2L-Hybrid` cuts
  `b=8.0` 22×, wins `K=8` at `0.0046–0.0070`, and uniquely extrapolates to 3×
  training length `K=16` at `0.095–0.150`). Caveat logged explicitly: in this
  small 2-layer `D=128` model, OOV rotation bands (`b=7.25`/`8.25`) also stay
  elevated for `2L-RoPE` (`1.24`/`1.39`) due to limited encoder spectral
  generalization, so we do not claim `<0.01` rotation generalization at 2L
  scale.

## 8. Exp 08 Real-World ECG & Denoising Backfire — Two Design Catches

- **Catch 1 (Global vs beat-aligned ECG):** On globally resampled MIT-BIH
  sinus ECG (`s=28..36`), natural heart-rate variability (HRV) jitter shifts
  beat phase across patches (`adj_cos = 0.11–0.39`), so global resampling alone
  does not lock into zero-IDF (and our similarity gate `threshold=0.85`
  correctly stays silent). In contrast, standard **beat-by-beat alignment**
  warping each cycle to `s=32` hits `adj_cos = 0.974`, triggering a **50×**
  collapse in `TimesFM 3.0` (`0.0213 → 1.0652`, R-peak ratio `0.95 → 0.48`)
  and a 2.6× bump in `Timestral` (`0.0121 → 0.0320`), both rescued by the
  similarity-gated wrapper (`TimesFM 3.0 → 0.0510`, R-peak `0.91`; `Timestral
  → 0.0161`) with zero triggers at `s ∈ {28, 30, 34, 36}`. The exploratory
  unaligned cosine range above is superseded by Section 13's checked-in sweep
  and must not be cited as a current result.
- **Catch 2 (Moving-average blur confound vs distortion-free denoising):** An
  initial moving-average pre-smoothing test (`w = 3, 5, 7`) blunted the sharp
  spike in the input itself, confounding waveform distortion with zero-IDF
  deadlock when scored against unsmoothed targets.
## 9. Clean-Context Audit #3 (`agent-8`) & Fixes to Exp 07 v2 + Exp 08

- **Exp 07 v1 critical gaps caught by `agent-8`:**
  1. Training `n_patches=16` and eval `n_ctx = max(16, 3K)` were divisible by
     `K ∈ {1,2,4,8,16}`, making the target always `cyc[0]` and always at
     relative lag 15; train normalized whole cycles while eval normalized per
     32-sample patch; `K=8, 16` evaluated beyond training context length 16.
  2. `ComplexLinearSSM` had ~2× fewer params/layer than `CausalRoPEAttention`
     and lacked input-dependent gating (fixed LTI).
- **Fixes shipped in Exp 07 v2 (`src/retrieval/toy.py`, `experiments/07_controlled_pretraining/`):**
  - Replaced `ComplexLinearSSM` with parameter-matched `GatedComplexSSM`
    (`437,408` vs `436,896` params, 0.12% diff; input-dependent gate).
  - Added 5th mixer `hybrid_bos` (`1L GatedComplexSSM + 1L RoPE + <BOS>`) and
    expanded to 4 carved notches (`notch5 / 7 / 8 / 11`) × 3 seeds.
  - Unified per-patch normalization in train & eval, non-divisor random-phase
    training motifs `K ∈ {2..7}`, and fixed `L = 16` evaluation across
    `K ∈ {1..7}` (zero `cyc[0]`, lag-15, or length-extrapolation confounds).
  - Aligned Makefile defaults (`STEPS=3000`, `BATCH=128`, `SEEDS="0 1 2"`) with
    the run artifact.
  - Final 60-run v2 outcome: exact fixed-`L=16` double dissociation (`rope`
    `K=1: 1.003 → K=7: 0.0019` vs `ssm` `K=1: 0.0234 → K=7: 0.6013`), `rope`
    fails all 4/4 carved copy bands (`0.974–1.258`) while generalizing
    2.9–9.1× better to OOV rotation neighbors (`0.126–0.438`), and
    `hybrid_bos` ranks #1 on all 4/4 notches (`0.029–0.046`, 24–42× lower,
    non-overlapping seed ranges) while holding `K=1..7` at `0.0012–0.0017`.
- **Exp 08 critical gaps caught by `agent-8` & fixed:**
  - Switched MIT-BIH `med_rr` to normal-beat annotations only and stratified 4
    windows across each full record; sliced all `s ∈ {28, 30, 32, 34, 36}` from
    canonical beat boundary 0 (plus half-beat phase control `s32_shift16`, where
    `TimesFM 3.0` collapses even harder to `1.1238 → 0.0506`), unifying the
    exact `s=32` dataset across Parts A/B/C.
  - Renamed `_peak_ratio` honestly to `ptp_ratio` (peak-to-peak range ratio).
  - Fixed `gated_dither_forecast` (`src/retrieval/dither.py`) to draw true
    independent per-row `rand` patterns + added unit test.
  - Reported **both** denoising arms (`pulse_comb_s32` and `ecg_beat_s32`):
    clinical ECG does not trigger Timestral backfire (`0.054 → 0.032`) while
    wide-basin `TimesFM 3.0` stays trapped (`0.90–1.00`); added narrow-basin
    `threshold = 0.985` check showing how matching gate threshold to basin width
    eliminates early-trigger regret on noisy periodic series.

## 10. Exp 09 — Circle Map Ceiling (`experiments/09_circle_map_ceiling/`)

- **Falsification of original H3 prediction:** On a near-iso-spectral Circle
  Map (`b = 2.37`, `m ∈ {0,1,2,3}`, `beta ∈ {0.15, 0.30, 0.45}`, `96.3–99.998%`
  carrier power, ~37 observed orbits over 512 samples), all four models beat the
  `local_const_freq` baseline in 35/36 cells (up to **123×**, Timestral
  `2.38e-4` vs `2.94e-2`), while remaining 8–700× above the `harmonic_oracle`.
- **Diagnosis & framing:** Over 37 complete orbits, a 1D Circle Map waveform is
  a fixed-period wave with 0.1–3.6% 2nd/3rd harmonic distortion, which all four
  TSFMs capture via multi-harmonic extrapolation (consistent with Exp 04).
  Logged honestly in `docs/README.md` Diagnostic G as a positive capability
  boundary contrasting with `K=1` / large-`K` routing pathologies.

## 11. Official Inference Setup Check (`agent-10`) & 1-Patch Prefix Anchor (`[-p_1]`)

- **Official BOS / inference parity verified (`agent-10`):**
  - `Timestral-209M` (`timestral/model.py:35-54, 204-230`, HF README) has no
    BOS / sink / prefix token; `backends.py` matches the official API and
    defaults (`symmetric_averaging=True, clip_nonnegative=True`).
  - `TimesFM 3.0` (`timesfm3/torch/model.py:400-446, 589-595`) has no BOS /
    sink / prefix token. `TimesFM3Evaluator` enables
    `use_symmetric_averaging=True, make_positive=True` above base defaults;
    verified directly that enabling both leaves zero-IDF collapse untouched
    (`repK1: 1.040 → 1.036`, `b=7: 0.295 → 0.326`, `b=15: 1.777 → 1.775`).
- **Subtraction-free 1-patch anti-phase prefix anchor (`[-p_1] = 2μ - p_1`,
  `src/retrieval/dither.py:prefix_anchor_forecast`):**
  - Prepending one mean-reflected first patch at `t = 0` (touching zero real
    observations, zero subtraction, zero hyperparameters) acts as an inference-
    time `<BOS>` token: cuts `TimesFM 3.0` real ECG `s=32` 22–30× (`0.913 →
    0.0419`, `s32_shift16: 1.124 → 0.0379`) and `H=128` 17× (`1.021 → 0.0591`)
    — ~2× cleaner than parity dithering — while `[zero]` fails (`0.910`).
  - Complementary long-context boundary (`L=4..128` patches): single-patch
    `[-p_1]` shows zero dilution on `Timestral` through `L=128` (`repK1:
    0.0023`, `b=15: 0.0106`), holds on `TimesFM 3.0` through `L=64` (`0.019 /
    0.055`), and dilutes at `L=128` (`0.047 / 0.209`). Keeping prefix count
    proportional (`ratio = 1/32` or `1/16`, i.e., `m = 4` or `8` copies of
    `[-p_1]` at `L=128`) completely eliminates dilution (`repK1: 0.0112 /
    0.0080`; `b=15: 0.0202 / 0.0112`, 159× recovery). This is consistent with
    Softmax count dilution `m / (L + m)`, but the original design also shifts
    RoPE positions. Section 15 supersedes this historical interim wording with
    the position-matched and NoPE controls.


## 12. Exp 03 Non-Periodic Induction Audit — Content vs Position and Early-Context Gate

- **Fatal identification gap in the original reading:** At `L=M+1`, the first
  query successor and first evidence of global period `M` arrive together. A
  periodic-position baseline exactly reproduced every archived cliff boundary,
  so `L=M` failure plus `L=M+1` success could not prove content-based KV
  retrieval. The numerical cliff remained valid; its mechanism label did not.
- **Repair design:** Added `induction_sweep.py` using fixed-`L=16`, non-periodic
  OOV bigrams among otherwise unique white motifs. Base `[A,B]…[A]→[B]` cases
  are paired with query swaps (`[C]` requests `[D]`) and successor swaps (`B`
  is replaced by `Q`). A nearest-content oracle is exact in every cell.
- **First implementation gap caught by its own baseline:** Query-swap secondary
  bigrams initially occupied mostly fixed positions, allowing a fixed lag-3
  rule to achieve zero aggregate median error. The arm was redesigned to hold
  the unused primary bigram at patch 8 and independently sweep the queried
  secondary bigram. In v2, best fixed-position/fixed-lag rules score
  `1.85–1.89` across all three arms.
- **Main v2 result:** Timestral base/query/successor arms reach
  `0.0557/0.0485/0.0598` at lag 15 but `0.9916/0.9976/0.9964` at lag 2;
  `ci-proto` stays near 1 throughout. Content tracking is real in favorable
  layouts but position-general **one-shot** induction is falsified.
- **Second confound and orthogonal repair:** At fixed `L`, bigram position and
  query lag are coupled. `position_lag_sweep.py` therefore (1) anchors the
  bigram at patch 0 while varying lag and (2) fixes lag 7 while moving its
  position. Early-anchor errors remain `0.026–0.152` across lags 5–15, while
  fixed-lag errors rise `0.048 → 0.147 → 0.359 → 0.386 → 0.490` at positions
  `0,2,4,6,8`. This rejects a long-distance advantage and exposes an
  early-context gate. Absolute position and preceding-context count remain
  coupled, so no stronger circuit-level cause is claimed.
- **Historical wording, superseded by Section 14:**
  “early-context-gated, content-sensitive successor copying” was appropriate for
  the sparse one-shot battery only. The original periodic cliff and the scoped
  K=1 coverage-dependent fallback remain valid; the general early-gate reading
  does not.


## 13. Exp 08 Real-Clock Falsification and Patient-Disjoint Gate Validation

- **First implementation gap:** The initial `raw_native` arm used 512 samples of
  context and a 32-sample horizon (about two beats and 0.09 seconds), whereas
  global grids covered 16 beats and one beat. That made raw/global error
  comparisons physically meaningless. The raw arm now uses native 360 Hz with
  `4928/308` samples, approximately 16/1 dataset-median RR intervals. A unit
  test locks the cycle-duration construction.
- **Checked-in design:** `real_clock_sweep.py` evaluates the same 20 windows
  across raw and global `s=28,30,32,34,36` clocks. Global resampling uses one
  affine time axis per window and only RR annotations before the window. It
  archives persistence, recursive seasonal-naive, bare, prefix, dither, all
  per-window errors, and per-record median/max errors. Gate threshold and
  epsilon are selected by leave-one-record-out CV on the other four patients at
  `global_s32`, using the mean of per-record validation medians.
- **Negative real-clock result:** Native-clock adjacent cosine is `0.2746`;
  Timestral/TimesFM3 bare NMSE is `0.6755/0.8079`, versus persistence `0.9853`
  and seasonal-naive `1.6736`. Prefix gives `0.6965/0.7933`, not a consistent
  recovery. Global median cosine spans `0.077–0.285`; `global_s32` has cosine
  `0.285` and is the lowest-error grid for both models (`0.4343/0.5186`), not a
  spike. Seasonal-naive there is `1.2586`. All 10 held-out folds select `bare`.
- **Heterogeneity retained:** Raw record-121 medians are `0.2412/0.2433`, while
  record 100 reaches `0.9821/0.8919`; global-s32 record-121 medians are
  `0.3326/0.5186`. The JSON exposes every window and worst case, and
  `real_clock_validation.png` shows per-patient held-out results rather than
  hiding them in the pooled median.
- **Narrative consequence:** The annotation-based per-beat warp remains a valid
  preprocessing stress test with strong recovery, but the claim of an observed
  industrial sampling failure is withdrawn. PTB-XL and Traffic are optional
  independent-device/generalization and zero-regression extensions; neither
  should be used to fish for a positive real-clock result after this negative
  control. No additional dataset was downloaded for P0.2.


## 14. Exp 03 Supported-Transition Control — Sparse Gate Is Not a General Ceiling

- **Motivation:** The sparse battery supplies only one `A→B` example. A TSFM is
  not instructed to perform language-model induction, so near-zero output under
  sparse evidence is not by itself an incorrect forecasting behavior. A
  `DABCDA→B` control would not fix identification: it is also an exact period-4
  cycle. The clean repair repeats `A→B` locally without adding one global cycle.
- **First support design rejected before results were used:** Pairing every
  primary with one deterministic secondary put the second bigram at patch 12 in
  most cells, allowing fixed patch-13 copying to solve the aggregate median. The
  run was stopped. The final grid independently pairs primary positions
  `{0,8,13}` with six legal secondary positions each (18 layouts, 32 seeds).
- **Final construction and acceptance:** Sparse and supported arms use identical
  random tokens. Supported contexts contain two `A→B` examples and end in `A`;
  the matched successor arm replaces both `B` values with the same OOV `Q`.
  Nearest-content retrieval is exact. Best fixed-position/lag median NMSE is
  `1.7471 / 1.5508 / 1.5000` for sparse/supported/successor arms. The script
  fails before model loading if a fixed rule scores below `0.5`.
- **Timestral result:** At primary positions `0 / 8 / 13`, sparse medians are
  `0.0490 / 0.5121 / 0.9951`; supported medians fall to
  **`0.0147 / 0.0224 / 0.0250`**. Dual successor swaps give
  `0.0158 / 0.0213 / 0.0251`. Every individual supported layout is below `0.05`
  (range `0.0109–0.0413`; successor range `0.0102–0.0449`), so the result is not
  driven by one favorable secondary position or a fixed answer `B`.
- **`ci-proto`:** Supported primary medians remain `0.9694 / 0.9776 / 0.9782`;
  successor medians are `0.9731 / 0.9797 / 0.9766`. Repeating the local rule
  does not rescue arbitrary successor retrieval.
- **Corrected narrative:** The early-context advantage belongs to sparse
  one-shot evidence. The current functional claim is **repetition-supported
  successor copying**, not a general early-context architectural ceiling. The
  supported battery repeats the successor but not the query intervention;
  query sensitivity comes from the sparse matched-pair arm, and no unique
  internal attention circuit is identified.
- **Artifacts:** `outputs/induction_support_sweep.json` and
  `figs/induction_support.png`; generation and layout controls are tested in
  `tests/test_motifs.py`.


## 15. Exp 08 P0.3 — Prefix Count vs RoPE Position

- **Gap and discriminating control:** Proportional prefixes changed effective
  anchor count, token count, prefix/query RoPE geometry, and input statistics
  together. `position_placebo` now holds total length and the nearest anti-phase
  anchor position fixed: earlier prefix slots contain ordinary first-patch
  fillers, leaving only one effective anchor. Unit tests lock this layout.
- **TimesFM 3.0 result (`L=128`, unchanged Part D inputs):** Single/proportional/
  placebo NMSE is `0.0465 / 0.0112 / 0.0240` on `repK1` and
  `0.2085 / 0.0202 / 0.4416` on `b=15`. The placebo partly helps `repK1` but
  worsens `b=15`; position and total token count alone do not reproduce the
  proportional-anchor recovery.
- **Paired controlled toys:** `CausalRoPEAttention` has an optional RoPE switch
  with unchanged default behavior and identical `436,896` parameters. Paired
  RoPE/NoPE models use Exp 07's `notch7` samples and initialization, three seeds,
  `3000` steps, and evaluate unseen `repK1` plus carved `b=7` at `L=16..128`.
  Each model/seed is checkpointed under `outputs/nope_cells/`.
- **NoPE result at `L=128`:** Median single/proportional/placebo NMSE is
  `0.7485 / 0.4447 / 1.3878` on `repK1` and `1.2035 / 1.0123 / 1.5729` on
  carved `b=7`. RoPE gives `0.9913 / 0.9299 / 1.1307` and
  `1.2200 / 1.1952 / 1.2446`, respectively. All 12 seed/probe paired comparisons
  favor multiple effective anchors, and all 12 placebos are worse than one
  anchor. Archived assertions verify both directions.
- **Scoped interpretation:** The directional count contribution survives without
  RoPE and is not reproduced by positioning alone. However, toy absolute errors
  remain high, and the RoPE toy does not reproduce flagship-level prefix rescue.
  The evidence supports an **effective-anchor-count contribution**, not literal
  Softmax `m/(L+m)` attention weights, a unique internal mechanism, or a
  sufficient universal cure. No further toy arm is added to chase a cleaner
  positive result.
- **Artifacts:** `outputs/sweep.json`, `outputs/nope_prefix_sweep.json`, and the
  updated `figs/prefix_vs_dither.png`; default Exp 08 `make` regenerates all.


## 16. Exp 10 TimesFM 3.0 Circuit Anatomy — Readout Engagement, Not Induction Reactivation

- **Architecture and instrumentation:** TimesFM 3.0 was selected as the first
  canonical causal-RoPE target (20 layers × 16 heads, head dimension 80), while
  retaining its cumulative RevIN/detrending caveat. Manual attention and the
  official SDPA path differ by only `2.3e-6` maximum absolute forecast error;
  identity head patching differs by `1.5e-6`. Every hook, SDPA flag, functional
  monkeypatch, and batch setting is restored in `finally`.
- **Discovery design:** NLP repeated-random-token methodology was adapted to
  exact `K=4`, `L=16` random waveform cycles. Base and all-successor `Q` swap
  forecasts are both solved (discovery medians `0.0084/0.0091`). All 320 heads
  receive full-sequence zero-output ablation on eight seeds; each cell is
  checkpointed. Head selection is frozen before 16 held-out seeds.
- **First identification gap and repair:** Ranking only by causal copy effect
  mixed successor, duplicate, and previous-token heads. The final design keeps
  two disjoint discovery sets—top-eight causal-copy and top-eight input
  successor-attention heads—plus layer-matched random controls excluding both.
  `L1H7` (successor) and `L18H0` (previous-token readout) were frozen on
  discovery for single-head held-out tests. Attention is treated only as a
  candidate score, not as a circuit explanation.
- **Periodic held-out result:** Clean base/swap NMSE is `0.0099/0.0097`.
  `L1H7` ablation gives `0.0579/0.0486`; `L18H0` gives `0.8603/0.8437`.
  `L18H0` bidirectional patches reach `1.7399/1.7199`, close to directly
  evaluating the opposite condition's forecast (`1.9248/1.9201`). `L1H7`
  patches remain at `0.0105/0.0103`, so successor activity alone is not
  sufficient to transfer the value.
- **Content-addressing boundary:** The non-periodic two-support `A→B/A→Q`
  battery remains unsolved (`0.6017/0.6657`). Consequently the experiment does
  not identify position-general content-addressed induction in TimesFM 3.0.
  Periodic successor copying and readout localization are the strongest allowed
  claims. The non-periodic attention diagnostic was initially archived as an
  eight-head sum rather than a mean; explicit scalar calculations and a
  `[0,1]` mass assertion now fix that table without affecting any NMSE or
  intervention result.
- **Prefix rescue and single-head mediation:** Bare/anti-phase/zero `repK1`
  NMSE is `1.0423/0.0120/0.6117`. Under anti-phase, `L18H0` ablation gives
  `0.7345`; prefix→bare patching partially rescues to `0.6616`, and
  bare→prefix patching removes rescue (`1.0135`). `L1H7` gives
  `0.0517` under ablation but its two patches give `1.0612/0.0125`, showing no
  corresponding transfer. The eight-head successor set gives `0.0918`, versus
  `0.1485` for controls, so selective successor-set necessity is not supported.
  Multi-head patches can be strongly out of distribution and are not used as
  sufficient-circuit evidence.
- **Historical routing diagnostic, superseded by Section 17:** Bare→anti-phase
  changes `L18H0` forecast-query previous-token attention from `0.335` to
  `0.652` and entropy from `2.268` to `1.087`; zero remains `0.333/2.119`.
  These forecast queries are not read by `H=32` stitching, so their attention
  cannot support an output-causal mechanism claim. The rejection of the
  stronger “prefix reactivates the successor-induction circuit” hypothesis is
  retained, but the readout localization and attention values are replaced by
  the position-specific follow-up below.
- **Artifacts and checks:** `experiments/10_timesfm3_circuit/outputs/sweep.json`,
  per-head `outputs/cells/`, and `figs/circuit_evidence.png`; offset, head
  slicing, suffix alignment, and invalid-patch tests live in
  `tests/test_timesfm3_circuit.py`.


## 17. Exp 10 Position-Specific Follow-Up — The Forecast Queries Were Not the Readout

- **Identification gap:** The original suffix intervention mixed the last input
  token with two forecast queries, and the routing diagnostic measured attention
  at a forecast query. Source inspection of `timesfm3.torch.model` shows that
  `H=32` stitching sets `forecast_indices = num_context_patches - 1`: it reads
  logits at the last context token. Forecast-query attention can therefore look
  structured without having any output causal effect.
- **Repair:** Head interventions now distinguish `all`, mixed `suffix`,
  `last_input`, `forecast`, and individual `input:k` positions. Residual tracing
  captures every layer output and patches only the last context token. Alignment
  and position-ablation tests cover prefix-shifted lengths and invalid indices.
  All 16 held-out cycle and `repK1` seeds are unchanged.
- **Readout result:** Forecast-query ablation/patching is an identity up to
  floating-point error. Last-context `L18H0` patching exactly reproduces the old
  suffix effects (`1.7399/1.7199` on base/swap and `0.6616/1.0135` for
  prefix→bare/bare→prefix). Last-context ablation gives `0.9323/0.9150` on
  base/swap and `1.1904` under anti-phase. At this output-causal query,
  previous-token attention changes `0.1312 → 0.4084` and entropy
  `2.6168 → 1.3909` from bare to anti-phase. These replace Section 16's
  forecast-query values.
- **Upstream successor result:** Full `L1H7` ablation gives `0.0579/0.0486`, but
  all 16 single-input-site ablations remain within `0.0094–0.0122` and all
  single-site patches within `0.0097–0.0105`. Its contribution is distributed
  across positions; the experiment does not identify a classical localized
  previous-token → induction-head pathway.
- **Residual result:** Prefix→bare / bare→prefix last-context full-residual
  patching gives `0.1498/0.8730` at layer 3, `0.0638/1.5109` at layer 10, and
  exactly clean `0.0120/1.0423` at layer 19. Prefix information is increasingly
  transferable at the causal readout position. Intermediate reverse patches can
  exceed both clean errors, so full-vector out-of-distribution effects are not
  interpreted as sufficient-circuit evidence.
- **Conceptual boundary for `K=1`:** If every value vector is identical, any
  normalized attention weighting returns that same value. Loss of QK
  discrimination alone cannot explain copy failure. The narrower interpretation
  is collapse to a coverage-dependent one-patch predictor without a universal
  identity-copy decoding fallback. Prefix breaks that degeneracy, but the
  current evidence supports last-context continuation/readout engagement, not
  reactivation of content-addressed retrieval.
- **Artifacts:** `outputs/path_sweep.json`, checkpointed `outputs/path_cells/`,
  and `figs/path_evidence.png`; default Exp 10 `make` rebuilds both the original
  screen and the position/residual follow-up.


## 18. Exp 10 Per-Position Readout — A Charge-Like Output Transient

- **Simpler screening hypothesis:** Instead of starting with distributed
  activation patching, decode the next random patch `A` at every input token.
  Bare `A...A` should remain at one error if it is exactly at the `L=1` fixed
  point; a prefix may produce gradual recovery as more `A` patches arrive.
- **Implementation gap and repair:** `TimesFM3Torch.decode` calls
  `self.forward` directly, so a normal module forward hook captures nothing.
  The screening temporarily wraps `core.forward` and restores it in `finally`.
  It reads the official median output head's first 32 points at every context
  token and checks the last position against the official forecast.
- **Causality control:** Every full-sequence position readout was compared with
  an independently truncated official forecast at the same length. Maximum
  absolute differences are `2.9e-6`, `6.9e-6`, and `2.8e-5` for bare,
  anti-phase, and zero, respectively. The curves are not an artifact of
  full-context preprocessing leaking into early positions.
- **Bare fixed point:** Median NMSE is `1.0423` at all 16 positions; the maximum
  within-seed range across positions is `1.1e-6`. This directly demonstrates
  that adding identical patches does not change the functional forecast.
- **Anti-phase transient:** At `A1/A2/A3/A4`, median NMSE is
  `1.0605/0.9674/0.2401/0.0324`; it then stabilizes around `0.012`. All 16
  seeds first cross `<0.05` at `A3–A5` (1/12/3 seeds, respectively). This is a
  gradual output-level equilibration rather than a last-token-only jump.
- **Zero-prefix discriminating control:** Zero reaches
  `0.0470/0.0152/0.0147` at `A2/A3/A4` but subsequently deteriorates to
  `0.6117` at `A16`; 4/16 seeds never cross `<0.05`. A generic one-time
  symmetry break is therefore insufficient to explain persistent anti-phase
  recovery. The next mechanism question must explain both accumulation and
  anti-phase persistence versus zero-prefix decay.
- **Claim boundary:** These curves support a **charge-like output transient**
  and an exact bare functional fixed point. They do not yet identify an
  internal charge variable, counting code, QK/V geometry, or literal SSM-like
  recurrence.
- **Artifacts:** `outputs/position_readout_controls.json`, cached
  full/truncated cells, and `figs/position_readout_controls.png`; default Exp 10
  `make` rebuilds the screening.


## 19. Exp 10 Geometry Atlas — A Shared-Trajectory Candidate, Not an Identified Code

- **Descriptive question:** The output transient does not reveal what changes
  internally. The atlas therefore traces residual streams and pre-RoPE Q/K/V,
  plus post-RoPE Q/K after QK RMSNorm, for 16 independently sampled white-noise
  `A` patches under bare, anti-phase, zero, and independent random prefixes.
  It measures RMS, position deviation, cross-`A` shared state/step fractions,
  step size/coherence, and participation-ratio effective rank. Shared metrics
  use the independent-direction baseline `1/16 = 0.0625`.
- **Alignment gap and repair:** The first position plot exposed 17 positions in
  prefixed arms despite the JSON design saying that prefixes had been removed.
  The collector originally sliced `0:n_context`, retaining the prefix. It now
  slices `n_prefix:n_context` for every representation before computing raw or
  difference metrics, checks that every arm has exactly the 16 bare `A`
  positions, and was rerun end to end. No earlier position-readout or causal
  patch result depends on this atlas.
- **Bare geometry:** Maximum position deviation across layers is `2.38e-12`
  for residual, `1.59e-13` for Q, `3.82e-14` for K, and `4.91e-13` for V.
  Thus the bare pre-RoPE representations are position-invariant up to numerical
  precision. Post-RoPE Q/K vary strongly (maxima `0.6251/0.3933`), but this
  variation primarily encodes the known position rotation and is not promoted
  to a content-geometry result.
- **Prefix trajectories are not unique to anti-phase:** Maximum layer-mean
  residual shared-step fractions are `0.5060`, `0.6551`, and `0.6326` for
  anti-phase, zero, and random, respectively. All three prefixes therefore
  induce updates with a substantial component shared across different `A`.
  Their final NMSE values are nevertheless distinct: `0.0120`, `0.6117`, and
  `0.0681`, versus bare `1.0423`. A shared trajectory by itself cannot explain
  persistent rescue.
- **Candidate anti-phase geometry:** At layer 18, anti-phase residual effective
  rank rises from `2.53` at `A1` to `10.55` at `A5`, then remains approximately
  `10.5–10.7`; zero and random end at `1.09/1.12`. Anti-phase thus combines a
  shared update with retained `A`-specific degrees of freedom in this layer,
  consistent with—but not proving—a common continuation trajectory carrying
  value information. Layer-10/18 RMS reaches a steady scale rather than growing
  monotonically, so literal norm charging is not supported.
- **Discriminating controls:** Random also largely rescues despite low layer-18
  rank, and bare layer-19 effective rank is high (`10.08`) despite complete
  copy failure. Zero has the largest peak shared-step fraction but its output
  rescue decays. Rank, shared updates, and norm are consequently insufficient
  individually or as a post-hoc rescue rule. The atlas generates a candidate
  subspace/trajectory for future causal intervention; it does not identify a
  charge variable, counting code, copy manifold, or SSM-like recurrence.
- **Artifacts:** `outputs/geometry_sweep.json`, `figs/geometry_depth.png`, and
  `figs/geometry_position.png`; four `figs/geometry_time_*.png` heatmaps retain
  every layer/position cell for position deviation, shared step/state, and
  effective rank. Default Exp 10 `make` rebuilds the atlas and all 300-dpi
  figures.


## 20. Exp 10 Zero Controls and Common-Offset Transfer — Partial Mechanism Evidence

- **Zero-prefix 2x2:** The control separates adding a reference patch from the
  post-RevIN amplitude transient produced by zero. `bare_zero_gain` applies the
  zero arm's normalized gain `sqrt((t+1)/t)` directly after RevIN without adding
  a prefix; multiplying the raw input would be absorbed by running statistics.
  `zero_frozen` keeps the zero patch but freezes TimesFM's native running
  statistics after the first real `A`, leaving normalized `A` RMS at `sqrt(2)`.
  Bare, gained-bare, zero, frozen-zero, random, and anti-phase form the six-arm
  position readout.
- **Amplitude alone is insufficient:** Bare median NMSE is `1.0423` at every
  position. Gained-bare remains around `1.07–1.13` (`1.0089/1.1273/1.0750` at
  `A1/A2/A16`). A reference patch is therefore necessary; the zero-induced gain
  by itself does not unlock copying.
- **Running statistics explain late zero decay:** Zero reaches
  `0.0470/0.0152/0.0147` at `A2/A3/A4`, then rises to `0.6117` at `A16`.
  Frozen-zero starts at `0.2861/0.0380/0.0286` and ends at `0.0567`. Anti-phase
  ends at `0.0120`; random ends at `0.0681` on this training batch. Freezing
  removes most late degradation, but does not justify attributing all early
  rescue to gain. Full-position readouts match independently truncated official
  forecasts within `2.8e-5` maximum absolute error across all six arms.
- **Common-offset design:** On disjoint batches of 16 white-noise `A` patches
  (training seeds `91000..91015`, evaluation seeds `92000..92015`), the offset
  is the layer/position-wise mean of aligned random-prefix minus bare residuals.
  Each layer is intervened on separately at all 16 bare context positions. A
  fixed Gaussian direction with the same per-cell RMS is the perturbation
  control. Direction diagnostics include training pairwise cosine, common-energy
  fraction, and held-out delta-to-training-offset cosine.
- **The direction is shared:** Training pairwise cosine has mean/median
  `0.9129/0.9748`, common-energy fraction averages `0.8427`, and held-out
  alignment has mean/median `0.9455/0.9862`. Layers 0 and 19 are weaker, so this
  is not a uniform claim for every layer.
- **Transfer is real but incomplete:** Held-out bare median NMSE is `1.0548`.
  The best single-layer common-offset intervention is layer 5 at `0.5182`
  (IQR `0.3808–0.7097`); its matched random-direction control is `3.9338`, and
  several other random controls catastrophically increase error. The common
  direction therefore carries causal remediation information, but does not
  restore anti-phase-level copying or identify a complete copy circuit.
- **Random-prefix rescue is not stable across batches:** Actual random-prefix
  median NMSE changes from `0.0681` on seeds `91000..91015` to `0.4964` on the
  held-out batch (IQR `0.0304–1.3655`). The common-offset median must not be
  described as reproducing actual random-prefix behavior sample by sample.
  Trace versus unhooked official forecast maximum absolute differences are
  `2.50e-6` (bare) and `6.02e-6` (random), excluding tracing hooks as the cause.
- **Artifacts:** `outputs/position_readout_controls.json`,
  `figs/position_readout_controls.png`, `outputs/remediation_offset.json`,
  `figs/remediation_offset.png`, and per-cell checkpoints under
  `outputs/offset_cells/`. Default Exp 10 `make` rebuilds both follow-ups.


## 21. Exp 10 Anti-Derived Offset — A Shared Exit Direction with a Magnitude Profile

- **Hypothesis:** Bare uncertainty may push representations toward a common cold
  state `c_cold`; a mismatched prefix activates an opposing exit pressure. Under
  this hypothesis, `prefix - bare` estimates the **exit** direction, roughly
  `-c_cold`, rather than the dumping direction itself. Random and anti prefixes
  should then estimate nearly the same direction but with different magnitudes
  and positional profiles.
- **Design:** Anti-derived offsets repeat the random-offset procedure exactly:
  16 training and 16 disjoint held-out white-noise `A` patches, prefix-aligned
  residuals, one layer intervened at a time across all 16 bare context positions.
  The random-derived L5 offset is scanned at `0.5/1/2/4x`. A decisive magnitude
  control rescales the random-derived common direction per layer/position to the
  anti-derived offset RMS; Gaussian directions at the same RMS remain controls.
- **Nearly identical directions:** Random/anti mean-offset cosine has mean
  `0.9881`, median `0.9977`, and mean `0.9977` over layers 2–18. Anti is more
  concentrated: middle-layer common-energy fraction averages `0.9811` versus
  random `0.8940`; held-out alignment averages `0.9933` versus `0.9876`.
  Middle-layer median offset RMS is `19.00` for anti versus `12.02` for random.
  This supports an approximately rank-1 shared component within each
  layer/position cell, not a single global vector across the whole network.
- **Uniform L5 amplification is not enough:** Random-derived L5 median NMSE is
  `1.0349/0.5182/0.5076/0.9219` at `0.5/1/2/4x`, versus bare `1.0548`.
  Doubling gives almost no improvement over `1x`, and `4x` overshoots. The anti
  RMS ratio also varies by position (at L5, median layer ratio `1.713`, ranging
  from `1.124` at `A1` to `2.173` at `A16`), so a single scalar cannot reproduce
  its profile.
- **Anti-derived transfer is stronger:** Actual held-out anti-prefix median NMSE
  is `0.00975`. The best anti-derived common offset is L1 at `0.2131`
  (IQR `0.1813–0.2521`), compared with random-derived L5 at `0.5182`. This is
  substantially better but still far from actual anti-phase copying.
- **Magnitude explains most of the difference:** Random direction rescaled to
  anti RMS reaches `0.2325` at L1, close to anti-derived `0.2131`; its Gaussian
  control at the same RMS is `1.3167`. The rescaled random direction also tracks
  the anti-derived layer profile through the middle layers. Thus the causal
  evidence supports a shared remediation/exit direction plus its magnitude and
  position profile, not a special random-versus-anti semantic direction.
- **Claim boundary:** These interventions do not observe a literal cold
  attractor, mismatch detector, exit-pressure computation, or sufficient copy
  circuit. They are consistent with the proposed `c_cold` interpretation but do
  not uniquely identify it. Actual random-prefix rescue remains batch-dependent
  (held-out median `0.4964`, IQR `0.0304–1.3655`), whereas deterministic anti is
  stable on this batch. Trace/official maximum absolute error is `2.98e-6` for
  anti and at most `6.02e-6` across all three baselines.
- **Artifacts:** The extended `outputs/remediation_offset.json`, per-cell
  `outputs/offset_cells/`, and six-panel `figs/remediation_offset.png`; default
  Exp 10 `make` rebuilds them.
