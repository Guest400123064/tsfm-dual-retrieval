# Experiment 02 — architectural double dissociation on random OOV motif cycles

## TLDR

Tests H1/H2's double dissociation: Timestral (attention) should fail on K=1
zero-IDF cycles but sharply copy never-before-seen random motifs once K >= 2
gives the context positive discriminability, while ci-proto (linear SSM) should
pass K=1 via steady-state integration but degrade as K grows and arbitrary
transitions crowd its fixed-dimensional state. Three motif constructions
(smooth / walk / white) check that the pattern is not an artifact of
pretraining-spectrum resemblance. **Results placeholder — fill after the run.**

## What it does

- Motifs: random 32-sample waveforms, zero-mean unit-power, drawn per seed
  (guaranteed unseen during pretraining) in three constructions:
  - `smooth`: band-limited random Fourier series (bins 1–6);
  - `walk`: detrended cumulative white noise (red spectrum);
  - `white`: flat-spectrum white noise (maximally unlike red-spectrum
    pretraining priors — if Timestral still copies these at K >= 2, the
    mechanism cannot be parametric lookup of pretraining-like shapes).
- Sequence: periodic token cycle `[R_1]…[R_K]` repeated for 3 full cycles
  (context `3K` patches, fixed cycle count — note context length therefore
  grows with K, an intrinsic confound of the design); target is the next
  patch `R_1`. K ∈ {1, 2, 4, 8, 16, 32}, 64 seeds per K.
- Models: Timestral, ci-proto (median forecast, horizon 32). Baselines:
  `oracle_nn` (nearest-neighbor patch retrieval — exact by construction,
  validates the task is solvable by retrieval and the metric works) and
  `persistence` (repeat last patch — exact only at K=1).

Expected outcomes (falsification in parentheses):

- Timestral: high NMSE at K=1 (zero-IDF short-circuit), sharp drop at K=2,4
  on all constructions (failure at K=2,4 would refute in-context OOV copying);
  stays low through K=32 within its 32768-sample context.
- ci-proto: low NMSE at K=1 (modulo state charging over the 3-patch context),
  rising smoothly with K on all constructions (no degradation at large K
  would refute memory crowding).
- The crossing of the two curves should replicate across all three
  constructions.

## Results

Pending run.

## How to run

```sh
make
```

Artifacts: `outputs/sweep.json`, `outputs/forecasts.npz`,
`figs/dissociation.png`, `figs/examples.png`.
