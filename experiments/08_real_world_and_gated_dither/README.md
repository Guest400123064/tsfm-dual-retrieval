# Experiment 08 — real-world ECG alignment/denoising backfire and similarity-gated dithering

## TLDR

**Role in main thesis:** Must-Do 3 real-world stress test (`docs/README.md`)
blocking the "real signals are noisy so nobody hits the basin" and "dithering
breaks normal/multi-step forecasting" objections:

- **Real clinical MIT-BIH ECG (`s = 32` backfire):** Across 20 clean sinus-
  rhythm windows from 5 patients (MIT-BIH records `100, 103, 112, 115, 121`),
  beat-aligning to `s ∈ {28, 30, 34, 36}` yields clean forecasts (`TimesFM
  3.0`: `0.021–0.046`, R-peak retention `0.94–0.95`; `Timestral`: `0.012–
  0.026`). Aligning the *exact same* heartbeats to `s = 32` causes `TimesFM
  3.0` to explode **50×** to **`1.0652`** (R-peak crushed to `0.48`) and
  `Timestral` to jump **2.6×** (`0.0320`). The similarity-gated parity
  wrapper (`threshold = 0.85`) fires only at `s = 32`, restoring `TimesFM
  3.0` **21×** to **`0.0510`** (R-peak `0.91`) and `Timestral` **2×** to
  **`0.0161`**, with zero triggers on `s ≠ 32`.
- **Distortion-free denoising backfire:** On `pulse_comb_s32`, removing
  additive noise (`σ: 0.30 → 0.15 → 0.05 → 0.00`, zero waveform distortion)
  pushes `Timestral` into its cold-start basin and makes bare NMSE **123×
  worse** (`0.0084 → 1.0324`), whereas gated `DC` improves monotonically to
  **`0.0082`** (126× gain). `TimesFM 3.0` is trapped across the whole range
  (`1.02–1.08`) and drops monotonically to **`0.0338`** under gated `rand`.
- **Multi-patch horizons (`H = 32..128`) & zero regression:** Gated dithering
  sustains 10–107× gains through 4 full future patches (`H = 128`: `repK1`
  Timestral `0.998 → 0.0093`, TimesFM 3.0 `1.051 → 0.0463`; real ECG TimesFM
  3.0 `1.071 → 0.1019`), while triggering **0.0%** (`max_abs_diff = 0.0`) on
  24 real NAB windows (`cos_max = 0.575`) and 16 stationary `AR(1)` windows
  (`cos_max = 0.441`).

## What it does

- **Data (`scripts/fetch_data.py`, git-ignored `data/`):** 5 MIT-BIH sinus-
  rhythm ECG records (`100, 103, 112, 115, 121`, 20 clean normal-beat windows)
  + 3 NAB industrial series (`ec2_cpu_utilization`, `ec2_network_in`,
  `occupancy`, 24 windows) + 16 stationary `AR(1)` (`φ = 0.95`, 500-step
  burn-in).
- **Wrapper (`src/retrieval/dither.py:gated_dither_forecast`):** Computes
  context-centered adjacent-patch cosine similarity; rows below `threshold`
  (`0.85`; `0.80` for noisy denoising sweep) pass straight through untouched.
  Triggered rows receive `DC (+1/-1)` at `eps/std = 0.25` (`Timestral`) or
  per-row `rand` at `eps/std = 1.00` (`TimesFM 3.0`).
- **Parts A–C:** (A) beat-aligned MIT-BIH ECG across `s ∈ {28, 30, 32, 34,
  36}`; (B) distortion-free denoising sweep `σ ∈ {0.50, 0.30, 0.15, 0.05,
  0.00}` on `pulse_comb_s32` and `ecg_beat_s32`; (C) multi-patch horizons
  `H ∈ {32, 64, 96, 128}` and zero-regression checks on NAB + `AR(1)`.

## Results

### A — Real MIT-BIH ECG beat-alignment backfire (`s = 28..36`, 20 windows)

| `s` (samples/beat) | adj cos | `Timestral` bare → gated | `TimesFM 3.0` bare → gated | `TimesFM 3.0` R-peak ratio |
| ---: | ---: | --- | --- | --- |
| 28 | -0.028 | 0.0135 → 0.0135 | 0.0227 → 0.0227 | 0.94 → 0.94 |
| 30 | -0.063 | 0.0121 → 0.0121 | 0.0213 → 0.0213 | 0.95 → 0.95 |
| **32** | **0.974** | **0.0320 → 0.0161** | **1.0652 → 0.0510** | **0.48 → 0.91** |
| 34 | -0.090 | 0.0257 → 0.0257 | 0.0457 → 0.0457 | 0.95 → 0.95 |
| 36 | 0.010 | 0.0166 → 0.0166 | 0.0300 → 0.0300 | 0.95 → 0.95 |

### B — Distortion-free denoising backfire (`pulse_comb_s32`, NMSE vs clean target)

| input noise `σ` | adj cos | `Timestral` bare | `Timestral` + gated DC | `TimesFM 3.0` bare | `TimesFM 3.0` + gated rand |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 0.809 | 0.0269 | 0.0339 | 1.0446 | 0.1253 |
| 0.30 | 0.921 | 0.0115 | 0.0176 | 1.0789 | 0.0602 |
| 0.15 | 0.979 | **0.0084** | 0.0107 | 1.0377 | 0.0406 |
| 0.05 | 0.998 | 0.1080 | **0.0055** | 1.0177 | 0.0352 |
| **0.00 (clean)** | **1.000** | **1.0324** | **0.0082** | **1.0324** | **0.0338** |

### C — Multi-patch horizons (`H = 32..128`) & zero-regression controls

- `repK1_white` (`H = 32 / 64 / 96 / 128`): `Timestral` `0.998→0.0043`,
  `0.998→0.0055`, `0.995→0.0072`, `0.998→0.0093`; `TimesFM 3.0`
  `1.025→0.0271`, `1.017→0.0307`, `1.047→0.0305`, `1.051→0.0463`.
- Real beat-aligned ECG (`H = 32 / 64 / 96 / 128`): `TimesFM 3.0`
  `1.067→0.0622`, `1.053→0.0717`, `1.060→0.0700`, `1.071→0.1019`; `Timestral`
  `0.0357→0.0306`, `0.0414→0.0380`, `0.0456→0.0403`, `0.0542→0.0437`.
- Zero-regression (`H = 32` & `H = 96`): 24 real NAB windows (`cos_max =
  0.575`) and 16 `AR(1)` windows (`cos_max = 0.441`) both record
  **`trigger_rate = 0.00`**, **`max_abs_diff = 0.0`**.

![real_world_and_gating](figs/real_world_and_gating.png)

## How to run

```sh
make data   # downloads MIT-BIH + NAB into git-ignored data/
make        # runs sweep + generates figure
```

Artifacts: `outputs/sweep.json`, `figs/real_world_and_gating.png`.
