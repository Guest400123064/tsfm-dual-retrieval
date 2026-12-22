# Experiment 08 — real-world ECG alignment, denoising sweep, and similarity-gated dithering

## TLDR

**Role in main thesis:** Must-Do 3 real-world stress test (`docs/README.md`)
using stratified MIT-BIH clinical ECG (20 windows across 5 patients, beat-only
`med_rr`, canonical beat-boundary slicing), a distortion-free denoising sweep,
multi-patch horizons (`H=32..128`), and non-periodic zero-regression controls:

- **Real MIT-BIH ECG `s = 32` backfire (phase-invariant):** Across `s ∈ {28,
  30, 34, 36}`, `TimesFM 3.0` stays at `0.025–0.054` (`ptp_ratio = 0.90–0.97`).
  At `s = 32` (`adj_cos = 0.978`), `TimesFM 3.0` jumps **17–36×** to
  **`0.9125`** (`ptp_ratio = 0.51`) — and **41×** to **`1.1238`** (`ptp_ratio
  = 0.36`) under a half-beat phase-shift control (`s32_shift16`), ruling out a
  start-phase artifact. Gated per-row `rand` dithering (`threshold = 0.85`)
  fires only at `s = 32`, partially recovering `TimesFM 3.0` **11–22×** to
  **`0.0812 / 0.0506`** (`ptp_ratio = 1.00–1.01`). Narrow-basin `Timestral`
  shows only mild `s = 32` elevation (`0.0323 → 0.0269`; `0.0156` at
  `s32_shift16`) because ~2% beat-to-beat morphological variance keeps it near
  its basin edge.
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
- **Multi-patch horizons (`H = 32..128`) & non-aligned zero regression:**
  Gated dithering sustains strong gains through 4 full future patches on
  `repK1_white` (`H=128`: `Timestral` `0.998 → 0.0093`, **107×**; `TimesFM
  3.0` `1.051 → 0.0418`, **25×**) and `TimesFM 3.0` real ECG (`1.021 → 0.124`,
  **8.2×**; `Timestral` ECG `0.0514 → 0.0486`, **1.06×**), with **0.0%
  trigger rate (`max_abs_diff = 0.0`)** on 24 real NAB windows
  (`cos_max = 0.575`) and 16 stationary `AR(1)` windows (`cos_max = 0.441`).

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
- **Metrics:** Median NMSE (IQR in `outputs/sweep.json`), peak-to-peak range
  ratio (`ptp_ratio = median(ptp(pred) / ptp(target))`), trigger rate, and
  `max_abs_diff`.

## Results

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

### C — Multi-patch horizons (`H = 32..128`) & non-aligned zero regression

- `repK1_white` (`H = 32 / 64 / 96 / 128`): `Timestral` `0.998→0.0043`
  (232×), `0.998→0.0055` (181×), `0.995→0.0072` (138×), `0.998→0.0093`
  (107×); `TimesFM 3.0` `1.025→0.0228` (45×), `1.017→0.0251` (41×),
  `1.047→0.0315` (33×), `1.051→0.0418` (25×).
- `ecg_beat_s32` (`H = 32 / 64 / 96 / 128`): `TimesFM 3.0` `0.913→0.081`
  (11.2×), `1.008→0.085` (11.9×), `0.996→0.097` (10.2×), `1.021→0.124`
  (8.2×); `Timestral` `0.0323→0.0269` (1.20×), `0.0360→0.0325` (1.11×),
  `0.0423→0.0373` (1.13×), `0.0514→0.0486` (1.06×).
- Non-aligned controls (`H = 32` & `H = 96`): 24 real NAB windows
  (`cos_max = 0.575`) and 16 `AR(1)` windows (`cos_max = 0.441`) both record
  **`trigger_rate = 0.00`**, **`max_abs_diff = 0.0`**.

![real_world_and_gating](figs/real_world_and_gating.png)

## How to run

```sh
make data   # downloads MIT-BIH + NAB into git-ignored data/
make        # runs sweep + generates figure
```

Artifacts: `outputs/sweep.json`, `figs/real_world_and_gating.png`.
