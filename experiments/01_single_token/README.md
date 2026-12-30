# Experiment 01 — single-token equivalence & diagonal-only masking (Proposition 1)

## TLDR

**Role in main thesis:** Routing-isolation evidence for **Claim 2** and
**Diagnostic F** (`docs/README.md`). Under the value-simplex short-circuit
hypothesis (Proposition 1: identical patches make Softmax attention invariant
to `L`), blocking cross-patch attention (`L1` contexts or diagonal-only
attention at fixed `L=16`) leaves Timestral's copy-band forecasts largely
intact (median waveform R² ≈ `0.97` vs `L16`, `khat` invariant at `b=7` and
`b=8`) while degrading rotation bands ~84× per-band median (93×/122× raw
median ratio). Qualifications: `R² > 0.95` holds on 9/15 copy bands (min
`0.83`). The complete fixed-statistics × forecast-self control makes no-self
`L16`, `L1`, and `diag` numerically equivalent on copy bands; the original
residual deviations were caused by changing forecast-query self/context mixing.
`ci-proto` shows the opposite signature: copy-band error decays 22× smoothly
with `L` (steady-state charging).

## What it does

Same pure-tone grid as experiment 00 (60 bands × 16 phases, horizon 32).

Conditions per model:

- `L16`: standard 512-sample context (reused from experiment 00;
  the generator is deterministic, so contexts are identical by construction).
- `L1`: single 32-sample patch. Caveat: Timestral normalizes with causal
  per-patch statistics, and this independent L1 tone starts at `t=0`; the frozen
  factorial below supplies the aligned comparison.
- `diag` (Timestral only): diagonal-only attention at fixed L=16. Encoder
  tokens attend only to themselves; forecast-query tokens attend to themselves
  and the final context token. This adapts Proposition 1's diagonal mask to
  Timestral's DHF decoder: no value vector crosses a patch boundary. Caveat:
  the mask blocks encoder value routing only — causal per-patch normalization
  still mixes earlier statistics, and reducing context keys changes the forecast
  query's self/context Softmax mass. Neither is a clean algebraic test by itself.
- Frozen factorial: `encoder causal/diag × forecast-query self on/off`, plus
  matched L1 arms. Every patch uses the final causal `L16` loc/scale of its
  series. Frozen L1 is the actual final 32 samples of the same L16 input, not a
  fresh tone starting at `t=0`; all frozen arms share the L16 target. The
  official plus/mirrored average uses signed loc, while clipping, forecast caps,
  and multi-block refinement are disabled uniformly. No-self removes only the
  forecast query's self key, leaving encoder self-attention intact.
- ci-proto charging grid: `L ∈ {1, 2, 4, 8, 16}`.

Metrics per band: NMSE (16 phases), complex gain `khat`, and `r2_vs_L16`
(waveform agreement with the model's own L16 forecast; interpretable only on
copy bands, since rotation-band targets shift phase with context length).

Expected under Proposition 1:

- Timestral rotation bands: `L1` and `diag` NMSE jump far above L16
  (cross-patch spectral extrapolation destroyed).
- Timestral copy bands: with normalization and forecast-query self-mixing held
  fixed, no-self `L1`, `diag`, and `L16` should be numerically equivalent.
  Self-retained masks are a separate deployed-model comparison, not a clean
  algebraic test, because they change the query's self/context key count.
- ci-proto: copy-band error decays as L grows (state charging); Timestral is
  only measured at the L1/L16 endpoints (see Results for the confound).

## Results

Proposition 1 supported, with the qualifications noted below.

**Timestral copy bands — routing blocked, forecasts largely intact.**

| Condition | copy median NMSE | rotation median NMSE |
| --- | --- | --- |
| L16 | 0.117 | 0.0014 |
| L1 | 0.179 | 0.129 |
| diag | 0.175 | 0.169 |

- Waveform agreement with L16 on the 15 copy bands: R² median 0.968 (L1) and
  0.967 (diag); 9/15 bands above 0.95, minimum 0.83. The pre-registered
  "R² > 0.95 on all copy bands" criterion is not met (fails at b = 1, 6, 7,
  10, 11, 15) — the claim is approximate, not exact.
- Blocking routing is not free everywhere: copy median NMSE rises ~50%
  (0.117 → 0.175/0.179), and at b=1 and b=6 the diag forecast worsens ~10×
  (0.024 → 0.26, 0.017 → 0.17). Freezing statistics alone leaves these
  deviations intact, but removing forecast-query self-attention eliminates them;
  they are a query-mask confound rather than evidence of nontrivial encoder
  copying features.
- `khat` at b=7 (failing copy band): 0.606+0.103j at L16 vs 0.623+0.115j at
  diag — nearly identical in the original deployed-model comparison.
- `khat` at b=8 (working copy band): 1.003−0.002j at L16 vs 1.004−0.002j at
  diag; NMSE 6.1e-5 (L16) vs 1.1e-4 (diag) — small in absolute terms though
  not identical.
- The failing-copy-band error is largely already present in the L1 forecast,
  i.e. it lives mostly in the single-patch parametric map, as predicted.

**Rotation bands — cross-patch extrapolation destroyed; the floor is the parametric map, not
noise.** Blocking cross-patch routing degrades rotation bands by two orders
of magnitude (median 0.0014 → 0.13/0.17; median per-band ratio ~84×). L1 and
diag agree at most rotation bands (median relative difference ~2%; e.g.
b=7.25: 0.1967 vs 0.1971) but diverge at some — worst at b=0.25 (0.30 vs
1.90), where L1 is partly a clipping artifact: 4/960 L=1 contexts (all at
b=0.25) contain no negative sample, so `clip_nonnegative` clamps the forecast
to zero. So "the blocked model is the single-patch map everywhere" holds only
approximately. Caveat: the pre-registered "NMSE ≥ 0.8" magnitude is not met
at the median; the single-patch map decodes frequency/phase from one 32-sample patch
surprisingly well at many rotation bands (median ~0.15, q75 ~0.33, max 1.9).
Whether that high parametric floor stems from synthetic pretraining coverage
remains an open hypothesis outside the current causal scope.

**Fixed-normalization × forecast-self control.** With self retained, frozen L1
and diag agree to `4.3e-6`, but frozen L16 differs on copy bands. Removing only
the forecast query's self key makes all three copy arms equivalent: maximum
L16/diag copy error `1.43e-6`, L1/diag error across all bands `4.30e-6`, and
copy R² = 1 at all 15 bands. No-self copy median NMSE is `0.18599` for all arms;
rotation median is `0.00163` for L16 versus `0.86828` for L1/diag. This completes
the algebraic copy-band control and shows that forecast-query self supplies a
strong single-patch continuation channel (self-retained blocked rotation median
`0.16925`). Original L1's remaining rotation mismatch also involved its
misaligned phase/target, changing statistics, and clipping.

![Fixed-normalization controls](figs/frozen_stats.png)

**ci-proto — the opposite signature.** Copy-band NMSE decays smoothly with
context length (0.068 → 0.016 → 0.0059 → 0.0039 → 0.0030 at L = 1,2,4,8,16;
b=7: 0.041 → 0.0036; `figs/charging.png`). No comparable length sweep exists
for Timestral here (only the L1 and L16 endpoints, and L1 is confounded by
normalization), so "flat vs charging" is not established — only that
ci-proto's copy-band error falls ~22× with L while Timestral's does not fall
between its two endpoints. Minor: ci-proto's differencing TTA triggers on
18/960 L=1 rows (all b ≤ 0.75) and 6/960 L=2 rows (b=0.25), slightly
affecting those low-band rotation values; copy bands are never triggered.

CPU wall time: Timestral ~90 s total; ci-proto ~4000 s for L ∈ {1,2,4,8}.

## How to run

```sh
make            # requires ../00_copy_bands/outputs/forecasts.npz for the L16 condition
```

Artifacts: `outputs/sweep.json`, `outputs/forecasts.npz`,
`outputs/frozen_stats.json`, `outputs/frozen_forecasts.npz`,
`figs/nmse_conditions.png`, `figs/charging.png`, `figs/frozen_stats.png`.
Inference and plotting are separate; `make` runs both the original and frozen suites.
