# Experiment 08 — real-world ECG alignment, denoising sweep, and similarity-gated dithering

## TLDR

**Role in main thesis:** Must-Do 3 real-world stress test (`docs/README.md`)
using stratified MIT-BIH clinical ECG (20 windows across 5 patients, beat-only
`med_rr`, canonical beat-boundary slicing), a distortion-free denoising sweep,
multi-patch horizons (`H=32..128`), and non-periodic zero-regression controls:

- **Real-clock falsification:** Global affine resampling with rates estimated
  only from prior RR annotations does **not** reproduce the beat-warp collapse.
  Global median adjacent cosine is `0.077–0.285`; `s=32` is the lowest-error
  grid for both models (`Timestral 0.4343`, `TimesFM 3.0 0.5186`). On the
  duration-matched native 360 Hz arm, errors are `0.6755/0.8079` versus
  seasonal-naive `1.6736`. Every leave-one-record-out fold selects `bare`. The
  beat-aligned result below is
  therefore a preprocessing stress test, not evidence of an ordinary sampling
  failure.
- **Real MIT-BIH ECG `s = 32` backfire (phase-invariant) & 1-patch `[-p_1]`
  prefix anchor:** Across `s ∈ {28, 30, 34, 36}`, `TimesFM 3.0` stays at
  `0.025–0.054` (`ptp_ratio = 0.90–0.97`). At `s = 32` (`adj_cos = 0.978`),
  `TimesFM 3.0` jumps **17–36×** to **`0.9125`** (`ptp_ratio = 0.51`) — and
  **41×** to **`1.1238`** (`ptp_ratio = 0.36`) under a half-beat phase-shift
  control (`s32_shift16`). Prepending a single anti-phase prefix patch
  (`[-p_1] = 2μ - p_1`, zero modification to real data, zero subtraction, and no
  fitted parameters in the prefix transform itself; deployment gating still has
  a threshold) recovers `TimesFM 3.0` **22–30×** to **`0.0419 / 0.0379`**
  (`ptp_ratio = 0.90 / 0.86`), outperforming gated per-row `rand` dithering
  (`0.0812 / 0.0506`) by ~1.3–2×. Narrow-basin `Timestral` shows only mild
  `s = 32` elevation (`0.0323 → 0.0251`; `0.0156 → 0.0149` at `s32_shift16`)
  because ~2% beat-to-beat morphological variance keeps it near its basin edge.
- **Distortion-free denoising sweep (both arms reported):** On exact-periodic
  `pulse_comb_s32`, removing additive noise (`σ: 0.15 → 0.00`, zero waveform
  blur) pushes `Timestral` into its cold-start basin and degrades bare NMSE
  **123×** (`0.0084 → 1.0324`; **90×** from `σ = 0.30`). On clinical
  `ecg_beat_s32`, `Timestral` shows **no** denoising backfire (`0.054 →
  0.032`), whereas wide-basin `TimesFM 3.0` stays trapped across all noise
  levels (`0.90–1.00`) and drops to `0.081–0.113` under gated `rand`. Matching
  the gate threshold to basin width (`0.985` for narrow-basin `Timestral`,
  `0.85` for wide-basin `TimesFM 3.0`) eliminates noisy-periodic early-trigger
  regret (`0.0084 → 0.0107` at `0.85` vs `0.0084 → 0.0084` at `0.985`).
- **Multi-patch horizons (`H = 32..128`), long-context dilution (`L = 4..128`),
  & non-aligned zero regression:** Across 4 full future patches (`H = 128`),
  the subtraction-free `[-p_1]` prefix anchor beats parity dithering by ~2–3×
  everywhere (`repK1`: `Timestral` `0.998 → 0.0033` **302×** vs dither
  `0.0093`; `TimesFM 3.0` `1.051 → 0.0203` **52×** vs dither `0.0418`; real
  ECG `TimesFM 3.0` `1.021 → 0.0591` **17×** vs dither `0.1241`). Over long
  contexts up to `L = 128` patches (4,096 samples), `[-p_1]` shows zero
  dilution on `Timestral` (`repK1: 0.0023`, `b=15: 0.0106`), holds on
  `TimesFM 3.0` through `L = 64` (`repK1: 0.0193`, `b=15: 0.0546`), and begins
  diluting on `TimesFM 3.0` `b=15` at `L = 128` (`0.2085`), whereas a `[zero]`
  prefix fails on `TimesFM 3.0` by `L = 16` (`1.061`). Gated dithering records
  **0.0% trigger rate (`max_abs_diff = 0.0`)** on 24 real NAB windows
  (`cos_max = 0.575`) and 16 stationary `AR(1)` windows (`cos_max = 0.441`);
  gated prefixing uses the same measured gate, so its zero trigger rate follows
  directly, although its forecasts were not separately rerun in this control.
- **P0.3 count/position control:** Position-matched placebo does not reproduce
  TimesFM 3.0's proportional-prefix recovery. NoPE retains directional count
  gains in all three seeds, but absolute toy errors stay high; this supports an
  effective-anchor-count contribution, not a literal Softmax weight law.

## What it does

- **Data (`scripts/fetch_data.py`, git-ignored `data/`):** 5 MIT-BIH sinus
  ECG records (`100, 103, 112, 115, 121`), normal-beat annotations only for
  `med_rr`, 4 stratified windows per record (20 windows total) sliced from
  canonical beat boundary `0` across all `s ∈ {28, 30, 32, 34, 36}` plus a
  half-beat phase control `s32_shift16`. The exact same canonical `s = 32`
  context (`512` samples) is shared across Parts A, B, and C.
- **Wrapper (`src/retrieval/dither.py:gated_dither_forecast`):** Context-
  centered adjacent-patch cosine gate (`threshold = 0.85`, plus `0.985`
  narrow-basin check on `Timestral` in Part B); `DC (+1/-1)` at `eps/std =
  0.25` for `Timestral` and true per-row independent `rand` at `eps/std =
  1.00` for `TimesFM 3.0`.
- **P0.3 mechanism controls:** The positional placebo matches the proportional
  arm's total length and nearest-anchor position but replaces all earlier
  anti-phase anchors with ordinary first-patch fillers. `nope_prefix_sweep.py`
  trains paired parameter-identical 2L RoPE/NoPE models on Exp 07's `notch7`
  corpus (3 seeds), evaluating unseen `repK1` and carved `b=7` at `L=16..128`.
- **Metrics:** Median NMSE (IQR in `outputs/sweep.json`), peak-to-peak range
  ratio (`ptp_ratio = median(ptp(pred) / ptp(target))`), trigger rate, and
  `max_abs_diff`.

## Results

### A0 — Real-clock/global-resampling control (20 windows)

Global grids use one affine time axis per window, with the rate estimated from
RR annotations before that window. They cover 16 patches of context and one
future beat, without per-beat warping. The raw arm stays at native 360 Hz and
uses `4928/308` context/horizon samples (approximately 16/1 median RR
intervals). All leave-one-record-out folds select `bare`; panels B/C show each
held-out patient.

| grid | adj cos | persistence | seasonal naive | `Timestral` bare | `TimesFM 3.0` bare |
| --- | ---: | ---: | ---: | ---: | ---: |
| `raw_native` | 0.275 | 0.9853 | 1.6736 | 0.6755 | 0.8079 |
| `global_s28` | 0.077 | 0.9999 | 1.4213 | 0.6568 | 0.8379 |
| `global_s30` | 0.212 | 0.9907 | 0.8466 | 0.6805 | 0.5943 |
| **`global_s32`** | **0.285** | 1.1137 | 1.2586 | **0.4343** | **0.5186** |
| `global_s34` | 0.148 | 0.9904 | 1.1509 | 0.5648 | 0.6312 |
| `global_s36` | 0.126 | 1.1031 | 1.4183 | 0.5702 | 0.9020 |

![real_clock_validation](figs/real_clock_validation.png)

### A — Real MIT-BIH ECG beat-alignment (`s = 28..36` + `s32_shift16`, 20 windows)

| grid | adj cos | `Timestral` bare → gated | `TimesFM 3.0` bare → gated | `TimesFM 3.0` `ptp_ratio` |
| --- | ---: | --- | --- | --- |
| `s28` | -0.022 | 0.0165 → 0.0165 | 0.0251 → 0.0251 | 0.94 → 0.94 |
| `s30` | -0.080 | 0.0198 → 0.0198 | 0.0274 → 0.0274 | 0.90 → 0.90 |
| **`s32`** | **0.978** | **0.0323 → 0.0269** | **0.9125 → 0.0812** | **0.51 → 1.00** |
| **`s32_shift16`** | **0.978** | 0.0156 → 0.0191 | **1.1238 → 0.0506** | **0.36 → 1.01** |
| `s34` | -0.131 | 0.0441 → 0.0441 | 0.0541 → 0.0541 | 0.97 → 0.97 |
| `s36` | -0.040 | 0.0180 → 0.0180 | 0.0291 → 0.0291 | 0.94 → 0.94 |

### B — Distortion-free denoising sweep (both synthetic pulse & clinical ECG)

| arm & `σ` | adj cos | `Timestral` bare | `Tim` `g(.85)` | `Tim` `g(.985)` | `TimesFM 3.0` bare | `TFM3` `g(.85)` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pulse` `0.50` | 0.809 | 0.0269 | 0.0269 | 0.0269 | 1.0446 | 1.0446 |
| `pulse` `0.30` | 0.921 | 0.0115 | 0.0176 | **0.0115** | 1.0789 | 0.0490 |
| `pulse` `0.15` | 0.979 | **0.0084** | 0.0107 | **0.0084** | 1.0377 | 0.0305 |
| `pulse` `0.05` | 0.998 | 0.1080 | **0.0055** | **0.0055** | 1.0177 | 0.0242 |
| `pulse` **`0.00`** | **1.000** | **1.0324** | **0.0082** | **0.0082** | **1.0324** | **0.0235** |
| `ECG` `0.50` | 0.784 | 0.0541 | 0.0541 | 0.0541 | 0.9027 | 0.9027 |
| `ECG` `0.30` | 0.900 | 0.0380 | 0.0429 | 0.0380 | 1.0032 | 0.1132 |
| `ECG` `0.15` | 0.957 | 0.0307 | 0.0267 | 0.0307 | 0.8984 | 0.0883 |
| `ECG` `0.05` | 0.976 | 0.0319 | 0.0279 | 0.0306 | 0.9988 | 0.0842 |
| `ECG` **`0.00`** | **0.978** | 0.0323 | 0.0269 | 0.0282 | **0.9125** | **0.0812** |

### C — Multi-patch horizons (`H = 32..128`), prefix dilution (`L = 4..128`), & zero regression

- `repK1_white` (`H = 32 / 64 / 96 / 128`, `bare → dither / [-p_1]`):
  - `Timestral`: `0.998 → 0.0043 / 0.0022`, `0.998 → 0.0055 / 0.0025`,
    `0.995 → 0.0072 / 0.0029`, `0.998 → 0.0093 / 0.0033` (**302×**).
  - `TimesFM 3.0`: `1.025 → 0.0228 / 0.0109`, `1.017 → 0.0251 / 0.0119`,
    `1.047 → 0.0315 / 0.0154`, `1.051 → 0.0418 / 0.0203` (**52×**).
- `ecg_beat_s32` (`H = 32 / 64 / 96 / 128`, `bare → dither / [-p_1]`):
  - `TimesFM 3.0`: `0.913 → 0.0812 / 0.0419` (**22×**), `1.008 → 0.0846 /
    0.0495`, `0.996 → 0.0972 / 0.0518`, `1.021 → 0.1241 / 0.0591` (**17×**).
  - `Timestral`: `0.0323 → 0.0269 / 0.0251`, `0.0360 → 0.0325 / 0.0361`,
    `0.0423 → 0.0373 / 0.0385`, `0.0514 → 0.0486 / 0.0434`.
- **Part D — 1-patch prefix dilution (`L = 4, 8, 16, 32, 64, 128` patches):**
  - `Timestral` `[-p_1]`: zero dilution through `L = 128` (`repK1`:
    `0.0046, 0.0026, 0.0026, 0.0025, 0.0022, 0.0023`; `b=15`: `0.0152, 0.0070,
    0.0085, 0.0085, 0.0092, 0.0106`).
  - `TimesFM 3.0` `[-p_1]` vs `[zero]` vs proportional `ratio = 1/32` /
    `1/16`: single-patch `[-p_1]` holds through `L = 64` (`repK1`: `0.0193`,
    `b=15`: `0.0546`) and dilutes at `L = 128` (`0.0465` / `0.2085`), whereas
    `[zero]` fails by `L = 16` (`1.061`). Scaling prefix count proportionally
    (`m = max(1, L // 32)` or `L // 16`) eliminates dilution completely at
    `L = 128` (`repK1`: `0.0112` / `0.0080`, **130×**; `b=15`: `0.0202` /
    `0.0112`, **159×**).
  - **Position-matched placebo at `L=128`:** Single/proportional/placebo NMSE is
    `0.0465 / 0.0112 / 0.0240` on `repK1` and `0.2085 / 0.0202 / 0.4416` on
    `b=15`. Matching total length and the nearest anchor position gives only
    partial recovery on `repK1` and worsens `b=15`; effective anchors matter.
  - **Paired RoPE/NoPE toys (3 seeds, `notch7`):** At `L=128`, median
    single/proportional/placebo NMSE is:

    | mixer | `repK1` | carved `b=7` |
    | --- | --- | --- |
    | RoPE | `0.9913 / 0.9299 / 1.1307` | `1.2200 / 1.1952 / 1.2446` |
    | NoPE | `0.7485 / 0.4447 / 1.3878` | `1.2035 / 1.0123 / 1.5729` |

    All 12 paired seed/probe comparisons favor multiple effective anchors over
    one, and all 12 show placebo worse than one anchor. The direction survives
    without RoPE, but absolute errors remain high and the RoPE toy does not
    reproduce flagship-level recovery. Claim an effective-anchor-count
    contribution, not literal Softmax `m/(L+m)` weights or a sufficient cure.
- **Gated-dither non-aligned controls (`H = 32` & `H = 96`):** 24 real NAB windows
  (`cos_max = 0.575`) and 16 `AR(1)` windows (`cos_max = 0.441`) both record
  **`trigger_rate = 0.00`**, **`max_abs_diff = 0.0`**. Gated prefixing shares the
  same gate, so its zero trigger rate follows by construction; its forecasts were
  not separately rerun here.

![real_world_and_gating](figs/real_world_and_gating.png)

![prefix_vs_dither](figs/prefix_vs_dither.png)

## How to run

```sh
make data   # downloads MIT-BIH + NAB into git-ignored data/
make        # both black-box sweeps, paired toy training, and all three figures
```

Toy defaults: `STEPS=3000 BATCH=128 SEEDS="0 1 2"`; `.venv-gpu` is used when
available. Artifacts: `outputs/sweep.json`, `outputs/real_clock_sweep.json`,
`outputs/nope_prefix_sweep.json`, `figs/real_world_and_gating.png`,
`figs/prefix_vs_dither.png`, and `figs/real_clock_validation.png`.
