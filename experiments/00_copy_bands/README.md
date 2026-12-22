# Experiment 00 — copy-band probe: Timestral vs ci-proto

## TLDR

**Role in main thesis:** Motivating inversion for **Claim 1** (see
`docs/README.md`). Replicates the copy-band paradox on two contemporary ~200M
TSFMs over 60 pure-tone bands: Timestral (patched RoPE attention) fails
selectively on grid-aligned integer copy bands (median NMSE `0.117`, worst
`b=15` at `0.98`) while succeeding on 45/45 fractional rotation bands (median
`0.0014`); `ci-proto` (Mamba-3 linear recurrence) shows no integer-band notch
(copy `0.0030` vs rotation `0.0057`).

## What it does

- Contexts: unit-power pure tones `sqrt(2) cos(2πbt/32 + φ)`, 512 samples
  (16 patches), horizon 32 (1 patch), natural continuation only.
- Grid: 60 bands `b ∈ {0.25, 0.50, …, 15.00}` × 16 uniform phases φ.
  Integer `b` = copy bands (all patches identical, zero per-patch phase advance);
  fractional `b` = rotation bands.
- Models: Timestral (`mistralai/Timestral-209M`) and ci-proto
  (`ContinuousIntelligence/ci-proto`), median forecast, batched CPU inference.
  ci-proto runs with cross-series sharing disabled
  (`static_groups=0, joint_neighbours=0, chunk_joint=0`) so batched rows stay
  independent univariate contexts.
- Metric per band: NMSE = mean((prediction − target)²) / mean(target²),
  averaged over 16 phases. Raw forecasts stored in `outputs/forecasts.npz`.

## Results

The copy paradox replicates on Timestral and is absent in ci-proto
(`figs/nmse.png`):

| Model | Copy bands (15, integer b) | Rotation bands (45, fractional b) |
| --- | --- | --- |
| Timestral | median NMSE 0.117; fails (> 0.5) at b = 10, 13, 15; worst band b = 15 at 0.98 | median 0.0014; 0 failures |
| ci-proto | median 0.0030; 0 failures | median 0.0057; 0 failures |

- Every one of Timestral's 8 worst bands is an integer copy band; all 45
  rotation bands stay below 0.02. Timestral succeeds on the divisor copy bands
  `b = 1, 2, 4, 8` (periods 32/16/8/4 samples).
- ci-proto's worst bands are fractional high-frequency bands (b = 13.75 at
  0.115); error rises mildly with frequency but shows no integer-band notch.
- `figs/examples.png`: at b = 7 (copy) Timestral's forecast drifts off the
  target phase within one patch while ci-proto tracks; at b = 7.25 (rotation)
  and b = 8 (in-vocabulary copy band) both track.
- CPU wall time: Timestral ~82 s, ci-proto ~1900 s for 960 contexts.

## How to run

```sh
make            # downloads model weights on first run, then sweeps and plots
```

Artifacts: `outputs/sweep.json`, `outputs/forecasts.npz`, `figs/nmse.png`,
`figs/examples.png`.
