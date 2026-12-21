# Experiment 02 — architectural double dissociation on random OOV motif cycles

## TLDR

Tests H1/H2's double dissociation: Timestral (attention) should fail on K=1
zero-IDF cycles but sharply copy never-before-seen random motifs once K >= 2
gives the context positive discriminability, while ci-proto (linear SSM) should
pass K=1 via steady-state integration but degrade as K grows and arbitrary
transitions crowd its fixed-dimensional state. Three motif constructions
(smooth / walk / white) check that the pattern is not an artifact of
pretraining-spectrum resemblance. **Result: the double dissociation
replicates on all three constructions.** Timestral fails K=1 (median NMSE
0.62–1.82) but copies unseen motifs near-exactly from K=2 on (≤0.005
everywhere, including white noise); ci-proto is best at K=1 (0.03–0.10) and
degrades monotonically with K (up to 0.75–0.99 at K=32), fastest on
flat-spectrum motifs.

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

Median patch NMSE over 64 seeds (IQR in `outputs/sweep.json`); `oracle_nn` is
0 everywhere (task solvable by retrieval), `persistence` is 0 only at K=1.

| construction | model | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 |
|---|---|---|---|---|---|---|---|
| smooth | timestral | **0.620** | 0.002 | 0.002 | 0.003 | 0.004 | 0.005 |
| smooth | ciproto | 0.028 | 0.150 | 0.243 | 0.558 | 0.817 | 0.987 |
| walk | timestral | **1.820** | 0.001 | 0.001 | 0.001 | 0.002 | 0.002 |
| walk | ciproto | 0.051 | 0.052 | 0.084 | 0.187 | 0.488 | 0.747 |
| white | timestral | **1.001** | 0.004 | 0.003 | 0.003 | 0.004 | 0.004 |
| white | ciproto | 0.097 | 0.321 | 0.542 | 0.753 | 0.944 | 0.990 |

- **Timestral side (H1).** K=1 fails as predicted, and the failure severity
  tracks how well each construction matches a parametric pretraining prior:
  smooth (band-limited, closest to plausible data) 0.62 < white 1.00 < walk
  1.82 (red noise — Timestral actively anti-predicts, NMSE > 1, i.e. worse
  than predicting the mean; the IQR [1.14, 2.73] does not cross 1). From K=2
  on, Timestral copies all motifs to ≤0.005 NMSE — including white-noise
  motifs that cannot resemble anything in pretraining. The K=1 failure is
  therefore not a generic copy deficit and not table lookup of similar
  shapes; it is specific to the zero-discriminability (zero-IDF) context, as
  Prop. 1 predicts.
- **ci-proto side (H2).** Best at K=1 and degrades monotonically with K on
  all constructions, reaching ~1.0 (chance) at K=32 on smooth/white. The
  degradation rate ranks walk < smooth < white, consistent with effective-rank
  / memory-crowding: flatter spectra inject energy into more state modes per
  distinct token, crowding the fixed-dimensional state sooner.
- **Crossing.** The two curves cross between K=1 and K=2 in every
  construction, with non-overlapping IQRs at K=1 (e.g. white: Timestral
  [0.993, 1.020] vs ci-proto [0.069, 0.135]).

Caveats:

![dissociation](figs/dissociation.png)

![examples](figs/examples.png)

Caveats:

- Context length grows with K (3K patches) — an intrinsic confound of the
  fixed-cycle-count design. ci-proto's degradation could in principle be a
  long-context effect rather than crowding by the number of distinct tokens;
  separating the two needs a fixed-L / varying-K variant.
- ci-proto already degrades noticeably at K=2–4 on smooth/white, earlier and
  steeper than the "degrades only at large K" expectation in the plan. The
  qualitative dissociation holds, but the SSM's usable motif capacity at this
  scale looks small.

## How to run

```sh
make
```

Artifacts: `outputs/sweep.json`, `outputs/forecasts.npz`,
`figs/dissociation.png`, `figs/examples.png`.
