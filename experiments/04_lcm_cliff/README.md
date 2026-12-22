# Experiment 04 — two-tone LCM(M1, M2) alignment cliff

## TLDR

Tests H1's lexical-retrieval prediction against Level-2 "Spectral BM25":
superpose two individually easy tones whose composite patch sequence repeats
only every LCM(M1, M2) patches. Under whole-patch lexical matching,
attention TSFMs should stay elevated until L = LCM + 1 where the parametric
fallback is poor; convergence at L ≪ LCM in every arm instead supports
frequency-subspace matching. **Full sweep written, not run yet** (generator
and oracle smoke passed).

## What it does

- Four arms crossing base-band vocabulary × LCM:
  - `invA` (2+1/3, 3+1/5): periods (3, 5), LCM 15;
  - `invB` (2+1/4, 3+1/5): periods (4, 5), LCM 20;
  - `oovA` (7+1/3, 6+1/5): periods (3, 5), LCM 15 — components sit next to
    Timestral's failing copy bands, so the parametric fallback is poor;
  - `oovB` (7+1/4, 6+1/5): periods (4, 5), LCM 20.
  The inv/oov contrast mirrors Experiment 03's b7/b8 arm logic: a high
  pre-cliff floor only in the `oov` arms implicates the notch fallback, not
  lexical matching per se.
- Contexts: 16 uniform phase pairs, L ∈ {4, …, 25} patches; target is the
  next 32 samples.
- Models: Timestral, ci-proto. Reference: `oracle_ls` — two-component
  known-frequency least-squares continuation (`probe.ls_continuation`),
  exact at every L ≥ 4, so the task is identifiable long before L = LCM.
- Metric: NMSE (median, IQR over phases), checkpointed per (model, arm, L).

Expected outcomes (falsification in parentheses):

- Timestral: floor elevated until L = LCM + 1, sharp drop there, lockstep
  with LCM (convergence at L ≪ LCM in all arms refutes whole-patch lexical
  matching). Under H1's fallback story the pre-cliff floor should be much
  higher in `oov` arms than `inv` arms.
- ci-proto: converges at L ≪ LCM in every arm (independent oscillator
  channels).

`scripts/smoke.py` verifies generator periodicity exactly at LCM (no smaller
period), the `oracle_nn` exactness boundary at L = LCM+1, and model forward
sanity.

## Results

Pending run. Smoke early signal (2 phases only, `invA`): Timestral already at
NMSE 0.003 at L = 8 < LCM — if this holds across phases/arms, the experiment
falsifies whole-patch lexical matching for these bands.

## How to run

```sh
make        # full sweep + figure
make smoke  # generator/oracle sanity only
```

Artifacts: `outputs/sweep.json`, `outputs/smoke.json`, `figs/cliff.png`.
