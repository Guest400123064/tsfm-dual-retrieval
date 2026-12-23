# Experiment 06 — multi-model replication (`TimesFM 3.0` + `Chronos-2`)

## TLDR

**Role in main thesis:** Must-Do 1 family-level replication of **Claims 1–3**
across contemporary 2025–2026 flagships (`docs/README.md`):

- **`TimesFM 3.0` (`google/timesfm-3.0-pytorch`, 2026-08, `P=32`, 20L causal
  RoPE, no value anchor):** Replicates every core signature. Blocking
  cross-patch attention routing (`diag` mask at `L=16`; cumulative RevIN and
  linear detrending remain active) leaves all 15/15 copy bands identical to
  10+ decimals (`R²_min = 0.999999999989`, `L16 == L1 == diag == 0.5138`,
  8/15 copy bands > 0.5) while rotation bands collapse **142–145×**
  (`0.0035 → 0.491–0.503`). Double dissociation replicates across all three
  OOV motif families (`K=1: 1.04–1.40 → K=2..32: 0.008–0.020`), and its
  cold-start basin is wider than Timestral (~5–8× on `iid`, ~5–10× on
  `slow b=0.37`, ~2.5–5× on `linear_ramp`; still deadlocked at 50% `iid`
  noise, `1.019`). Per-row zero-mean parity-carrier dithering (`rand`,
  `eps/std = 1.0`, unbiased pass-through gain `0.876–0.922`) cuts `repK1`
  **55×** (`1.0806 → 0.0197`), `b=15` **63×** (`1.7062 → 0.0269`), and
  `0.7·b4+0.3·b15` **8×** (`0.1814 → 0.0223`).
- **`Chronos-2` (`amazon/chronos-2`, native `P=16`, bidirectional T5 + RoPE +
  `reg_token`):** Positive architectural control on its native `P=16` grid —
  immune to `K=1` deadlock across all constructions (`K=1..32: 0.0019–0.0032`),
  yet still exhibits the exact `L = M + 1` repetition-triggered successor-copying cliff
  (`L=M: 1.000–1.002 → L=M+1: 0.0062–0.0674`). Direct ablation shows zeroing
  `context_time_enc` alone leaves `K=1` intact (`0.0023 → 0.0025`), whereas
  masking `reg_token` causes global routing degradation across both `K=1`
  (85×, `0.196`) and `K=2` (58×, `0.133`) rather than a `K=1`-specific effect.

## What it does

- **Part 1 (`exp01_timesfm3`):** Full 60-band pure-tone grid (`phase_grid(16)`)
  comparing `L16`, `L1`, and diagonal-only attention masking
  (`forecast_timesfm3_diagonal`, which blocks cross-patch attention routing
  while leaving cumulative RevIN / linear detrending / CPM untouched).
- **Part 2 (`exp02_motifs`):** Native-grid `K ∈ {1, 2, 4, 8, 16, 32}` × 3
  constructions (`smooth`, detrended `walk`, `white`), 32 seeds, 3 cycles on
  `TimesFM 3.0` (`P=32`, horizon 32) and `Chronos-2` (`P=16`, horizon 16).
  Note that `P=16` uses half the sample count per patch relative to `P=32`.
- **Part 3 (`exp03_cliff_and_tone`):** `M ∈ {6, 8, 10, 12}` white motif cliff
  over `L ∈ {M-2, M-1, M, M+1, M+2, M+4}` (24 paired seeds) for both models,
  plus `TimesFM 3.0` pure-tone `b = 7 + 1/M` check (`L ∈ {2,3,4,6,8,12,16}`).
- **Part 4 (`exp05_timesfm3`):** Orthogonal subspace contagion, wide basin
  sweep (`a ∈ {0..1.5}`), and scale-normalized `DC` / per-row `rand` parity
  dithering + `no_subtract` / `wrong_sign` / unbiased pass-through gain
  (`pred_dither - pred_bare`) ablations.
- **Part 5 (`chronos2_ablation`):** 32-seed `K=1` vs `K=2` ablation of
  `context_time_enc` and `reg_token` (index `-2` at `horizon=16`; bidirectional
  future patch token at `-1` remains unmasked).

## Results

### 4-model double dissociation (`white` motifs, native grid) & `M = 8` cliff

| model (native `P`) | `K=1` | `K=2` | `K=8` | `K=32` | `M=8, L=8` | `M=8, L=9` | `M=8, L=10` | `M=8, L=12` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Timestral-209M` (`P=32`, `Exp 02/03b`) | **1.001** | 0.004 | 0.003 | 0.004 | 1.000 | **0.043** | 0.023 | 0.019 |
| `TimesFM 3.0` (`P=32`) | **1.043** | 0.015 | 0.010 | 0.010 | 1.000 | 0.805 | **0.234** | **0.045** |
| `Chronos-2` (`P=16`, bidir+reg) | 0.002 | 0.003 | 0.003 | 0.003 | 1.002 | **0.012** | 0.007 | 0.005 |
| `ci-proto` (`P=32`, Mamba-3, `Exp 02/03b`) | 0.097 | 0.321 | 0.753 | **0.990** | 1.001 | 0.996 | 0.991 | 0.992 |

- `TimesFM 3.0` stays within `1.000 ± 0.001` (`0.9995–1.0006`) through `L = M`
  across all four `M ∈ {6, 8, 10, 12}` and requires multi-patch confirmation
  (`L = M + 2..4`) for full lock-in (`0.045–0.056` at `L = M + 4`). On
  slow-rotating pure tones (`b = 7 + 1/M`), `TimesFM 3.0` shows elevated
  `L = 2` error (`0.073 → 0.299` as `M` rises from 6 to 12) and converges by
  `L = 8` (`0.0032–0.0111`).

![multimodel_dissociation](figs/multimodel_dissociation.png)

### `TimesFM 3.0` orthogonal contagion, wider basin, and parity-carrier dithering

- **Orthogonal contagion (weaker on `b4` than Timestral's 224–330×):**
  `0.7·b4` alone has exact `b4` subspace NMSE **`0.000241`**; adding `0.3·b7`
  or `0.3·b15` increases `b4` subspace error **20.5× / 14.4×** (`0.00494` /
  `0.00348`) while total NMSE jumps to `0.1260 / 0.1814`. Swapping to
  `0.7·b4.25` breaks zero-IDF (`vs_total = 0.0059 / 0.0083`).
- **Wider cold-start basin:** On `repK1` (`1.0806`), `TimesFM 3.0` stays
  deadlocked through **`a = 0.50`** on `iid` (`1.019`), `linear_ramp`
  (`1.083`), and `slow(b=0.37)` (`1.209`), escaping at `a = 0.80–1.00`
  (~5–8× wider than Timestral on `iid`, ~5–10× on `slow b=0.37`, ~2.5–5× on
  `linear_ramp`).
- **Parity-carrier recovery (`rand`, `eps/std = 1.0`, unbiased pass-through
  gain `0.876–0.922`; `DC` `1.5`, gain `0.958–1.001`):** `repK1: 1.0806 →
  0.0197` (`no_sub = 1.010`, `wrong_sign = 3.997`); `b=15: 1.7062 → 0.0269`;
  `b=7: 0.2773 → 0.0305`; `0.7·b4+0.3·b15: 0.1814 → 0.0223`. Because ungated
  `eps = 1.0` lifts healthy `b=4.25` (`0.0013 → 0.0255`), deployment uses the
  similarity gate evaluated in Experiment 08.

![timesfm3_basin_dither](figs/timesfm3_basin_dither.png)

## How to run

```sh
make
```

Artifacts: `outputs/sweep.json`, `figs/multimodel_dissociation.png`,
`figs/timesfm3_basin_dither.png`.
