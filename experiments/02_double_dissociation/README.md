# Experiment 02 — architectural double dissociation on random OOV motif cycles

## TLDR

**Role in main thesis:** Core evidence for **Claim 1** (architectural double
dissociation) plus **Diagnostics B & F** (`docs/README.md`). On unseen random
OOV motif cycles (`K ∈ {1..32}`, 3 constructions), Timestral fails at `K=1`
(`0.620 / 1.108 / 1.001`) and drops to `≤ 0.005` from `K=2` through `K=32`,
while `ci-proto` is best at `K=1` (`0.028–0.097`) and collapses monotonically
toward zero with `K` (`0.905–0.990` at `K=32`). Both controls hold: fixing
context at 96 patches (`Control A`) preserves `ci-proto`'s monotonic collapse
(`0.036 → 0.990`, ruling out a long-context artifact), and sweeping `K=1`
cycles (`Control B`) shows `smooth/walk` improve partially while `white` stays
deadlocked (`1.001 → 0.982`), matching `Exp 01`'s causal-normalization leak.

## What it does

- Motifs: random 32-sample waveforms, zero-mean unit-power, drawn per seed
  (guaranteed unseen during pretraining) in three constructions:
  - `smooth`: band-limited random Fourier series (bins 1–6);
  - `walk`: linearly detrended cumulative white noise (red spectrum);
  - `white`: flat-spectrum white noise.
- Sequence: periodic token cycle `[R_1]…[R_K]` repeated for 3 full cycles
  (context `3K` patches); target is the next patch `R_1`. K ∈ {1, 2, 4, 8,
  16, 32}, 64 seeds per K. Note context length grows with K in the main
  sweep; the controls below separate the confounds.
- Models: Timestral, ci-proto (median forecast, horizon 32). Baselines:
  `oracle_nn` (nearest-neighbor patch retrieval — exact by construction,
  validates the task is solvable by retrieval and the metric works) and
  `persistence` (repeat last patch — exact only at K=1).
- **Control A** (`fixed_length`): white motifs, context fixed at 96 patches
  for every K (n_cycles = 96/K). If ci-proto's K-degradation were a
  long-context side effect it would vanish here.
- **Control B** (`k1_cycles`): K=1 zero-IDF contexts with cycle count ∈
  {3, 16, 64} on all constructions. A strict zero-IDF short-circuit is
  invariant to the number of identical tokens, so length-invariance is the
  sharp prediction.

Expected outcomes (falsification in parentheses):

- Timestral: high NMSE at K=1, sharp drop at K=2,4 on all constructions
  (failure at K=2,4 would refute in-context OOV copying); stays low through
  K=32 within its 32768-sample context.
- ci-proto: low NMSE at K=1, rising smoothly with K on all constructions (no
  degradation at large K would refute a capacity/retrieval-lag limitation).
- The crossing of the two curves should replicate across all three
  constructions.

## Results

Median patch NMSE over 64 seeds (IQR in `outputs/sweep.json`); `oracle_nn` is
0 everywhere (task solvable by retrieval), `persistence` is 0 only at K=1.
The `walk` row uses the fixed, genuinely detrended construction (an earlier
run left the linear ramp in, inflating Timestral's K=1 walk number to 1.82).

| construction | model | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 |
|---|---|---|---|---|---|---|---|
| smooth | timestral | **0.620** | 0.002 | 0.002 | 0.003 | 0.004 | 0.005 |
| smooth | ciproto | 0.028 | 0.150 | 0.243 | 0.558 | 0.817 | 0.987 |
| walk | timestral | **1.108** | 0.001 | 0.002 | 0.002 | 0.002 | 0.003 |
| walk | ciproto | 0.052 | 0.101 | 0.224 | 0.484 | 0.804 | 0.905 |
| white | timestral | **1.001** | 0.004 | 0.003 | 0.003 | 0.004 | 0.004 |
| white | ciproto | 0.097 | 0.321 | 0.542 | 0.753 | 0.944 | 0.990 |

- **Timestral side (H1).** K=1 fails on all constructions (IQRs do not cross
  ci-proto's, e.g. white [0.993, 1.020] vs [0.069, 0.135]); from K=2 on it
  copies every motif to ≤0.004 — including white noise, which cannot resemble
  pretraining shapes. Diagnostic on the stored K=1 forecasts: the failure is
  three different fallbacks, not one mechanism — smooth is an attenuated
  copy, white a near-zero output, walk an almost constant level. NMSE > 1 at
  K=1 (walk/white) means "worse than predicting the mean", not inverted
  predictions.
- **ci-proto side (H2).** Best at K=1, then monotonically worse with K,
  saturating near NMSE 1 (forecast amplitude collapses toward zero at large
  K — the predictions do not blur the waveform, they shrink). Ordering walk <
  smooth < white at fixed K is consistent with flatter spectra being harder
  to retain, but is also confounded with each construction's K=1 baseline and
  the NMSE=1 ceiling, so we do not read it as a clean "effective rank"
  scaling. Because we do not measure hidden-state saturation directly, we
  attribute this to pretrained long-lag decay / retrieval dynamics rather than
  claiming raw state-byte exhaustion.
- **Crossing.** The two curves cross between K=1 and K=2 in every
  construction.

**Control A — the K trend is not a context-length artifact.** With the
context fixed at 96 patches (white), ci-proto still degrades monotonically
(0.036 → 0.054 → 0.103 → 0.251 → 0.695 → 0.990 for K = 1…32) while Timestral
remains deadlocked at `K=1` (`0.980`) and stays at `0.002–0.004` for every
`K ≥ 2` (`0.0026, 0.0025, 0.0022, 0.0023, 0.0037`). What remains confounded
with K at fixed length is recall lag (R_1's last occurrence recedes K−1
patches) and repetition count.

**Control B — Timestral's K=1 failure is not length-invariant.** More cycles
of the *same identical* patch help: smooth 0.620 → 0.206 → 0.183 and walk
1.108 → 0.885 → 0.788 at 3/16/64 cycles, while white stays failed (1.001 →
0.989 → 0.982). ci-proto improves similarly (e.g. smooth 0.028 → 0.008). A
strict zero-IDF short-circuit treats identical tokens as one, so this
length-dependence qualifies Proposition 1 for the deployed model — consistent
with Experiment 01's finding that Timestral's causal per-patch normalization
makes nominally identical patches non-identical. The white result shows the
K=1 failure is nevertheless not a pure short-context artifact.

![dissociation](figs/dissociation.png)

![controls](figs/controls.png)

![examples](figs/examples.png)

Caveats:

- ci-proto internally pads every context to a power-of-two patch count with
  leading masked (NaN) patches, so its effective context is longer than the
  nominal `3K` patches (e.g. K=1 arrives as 4 patches, one masked). Its
  qualitative pattern is unaffected, but per-condition context lengths are
  not literally as stated.
- `figs/examples.png` shows one illustrative seed (white, seed 0).

## How to run

```sh
make
```

Artifacts: `outputs/sweep.json`, `outputs/controls.json`,
`outputs/forecasts.npz`, `figs/dissociation.png`, `figs/controls.png`,
`figs/examples.png`.
