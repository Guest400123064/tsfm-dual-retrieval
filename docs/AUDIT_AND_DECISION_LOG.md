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
  which immediately revealed the exact `L = M + 1` 1-gram KV recall cliff
  (`L = M` discriminator = `1.000` across all `M`, single-step 13–25× drop at
  `L = M + 1`, proving content-based successor matching rather than positional
  cyclic copy).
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
  → 0.0161`) with zero triggers at `s ∈ {28, 30, 34, 36}`.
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
    0.0080`; `b=15: 0.0202 / 0.0112`, 159× recovery), proving Softmax count
    dilution `m / (L + m)` rather than RoPE distance decay.
