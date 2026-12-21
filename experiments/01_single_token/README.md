# Experiment 01 — single-token equivalence & diagonal-only masking (Proposition 1)

## TLDR

Tests whether Timestral's copy-band forecasts use any cross-patch routing at
all: single-patch contexts (L=1) and diagonal-only attention at L=16 should
leave copy-band forecasts unchanged while destroying rotation-band accuracy.
ci-proto serves as the charging control: its copy-band error should decay as
the recurrent state charges over L. **Results placeholder — fill after the run.**

## What it does

Same pure-tone grid as experiment 00 (60 bands × 16 phases, horizon 32).

Conditions per model:

- `L16`: standard 512-sample context (reused from experiment 00;
  the generator is deterministic, so contexts are identical by construction).
- `L1`: single 32-sample patch. Caveat: Timestral normalizes with causal
  per-patch statistics, so fractional-band L=1 inputs use different mean/std
  than L=16 — the diagonal mask below is the clean in-place test.
- `diag` (Timestral only): diagonal-only attention at fixed L=16. Encoder
  tokens attend only to themselves; forecast-query tokens attend to themselves
  and the final context token. This adapts Proposition 1's diagonal mask to
  Timestral's DHF decoder: no value vector crosses a patch boundary, so the
  forecast reduces to a single-patch parametric map of the last context patch.
- ci-proto charging grid: `L ∈ {1, 2, 4, 8, 16}`.

Metrics per band: NMSE (16 phases), complex gain `khat`, and `r2_vs_L16`
(waveform agreement with the model's own L16 forecast; interpretable only on
copy bands, since rotation-band targets shift phase with context length).

Expected under Proposition 1:

- Timestral rotation bands: `L1` and `diag` NMSE jump far above L16
  (in-context retrieval destroyed).
- Timestral copy bands: `L1`, `diag`, `L16` produce nearly identical
  waveforms (R² > 0.95) and similar `khat` — including working band b=8
  (falsification: if `diag` destroys b=8 or alters `khat_7`, cross-patch
  attention computes nontrivial features on copy bands).
- ci-proto: copy-band error decays as L grows (state charging), unlike
  Timestral's flat copy-band profile.

## Results

Pending run.

## How to run

```sh
make            # requires ../00_copy_bands/outputs/forecasts.npz for the L16 condition
```

Artifacts: `outputs/sweep.json`, `outputs/forecasts.npz`,
`figs/nmse_conditions.png`, `figs/charging.png`.
