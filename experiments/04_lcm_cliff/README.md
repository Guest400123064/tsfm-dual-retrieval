# Experiment 04 — two-tone LCM(M1, M2) alignment cliff

## TLDR

**Role in main thesis:** **Diagnostic A** (`docs/README.md`) — rules out the
strawman claim that attention TSFMs are purely literal whole-patch N-gram
parrots. On two-tone superpositions whose composite patch sequence repeats
only every `LCM(M1, M2) ∈ {15, 20}` patches, **the LCM cliff is falsified in
all four arms** (`invA/invB/oovA/oovB`): both Timestral (`0.007–0.017 →
0.001–0.004`) and `ci-proto` (`0.014–0.049 → 0.002–0.012`) are already low at
`L = 4 ≪ LCM` and decay smoothly with no LCM-locked plateau or step. Together
with `Exp 03a`, this pins down Timestral's local 2–4-patch spectral
extrapolation engine; the retrieval boundary itself is isolated on non-tonal
waveforms in `Exp 03b`.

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

**The LCM cliff does not exist — full falsification in all four arms.** Both
models are flat from L = 4 with no step at L = LCM + 1 anywhere:

| arm | LCM | Timestral L=4 → L=25 | ci-proto L=4 → L=25 |
|---|---|---|---|
| invA | 15 | 0.007 → 0.001 | 0.014 → 0.002 |
| invB | 20 | 0.007 → 0.001 | 0.020 → 0.003 |
| oovA | 15 | 0.017 → 0.002 | 0.023 → 0.009 |
| oovB | 20 | 0.016 → 0.004 | 0.049 → 0.012 |

`oracle_ls` is ~1e-15 everywhere, so the task is identifiable from L = 4.
The oov arms sit mildly above the inv arms (up to ~5× at small L) but decay
smoothly with L and show no LCM-locked structure — whole-patch lexical
matching is refuted for two-tone superpositions as well, consistent with
Experiment 03's finding that Timestral resolves tones parametrically from
two patches. One design note, recorded honestly: the oov arms' components
(7+1/M₁, 6+1/M₂) are fractional bands, which Experiment 03 showed are
covered by the parametric 2-token map — so these arms did not actually
remove the parametric shortcut. A true "fallback-poor, retrieval-forced"
setting requires non-tonal targets; that is Experiment 03's motif arm
(`../03_recall_cliff/outputs/motif_sweep.json`), where the target patch
exists only in a previous cycle.

![cliff](figs/cliff.png)

## How to run

```sh
make        # full sweep + figure
make smoke  # generator/oracle sanity only
```

Artifacts: `outputs/sweep.json`, `outputs/smoke.json`, `figs/cliff.png`.
