# Experiment 03 — slow-rotation context recall cliffs (L = M + 1)

## TLDR

**Role in main thesis:** Separates Timestral's dual engines for **Claim 1**
and resolves **Diagnostics A & C** (`docs/README.md`):

- **Tone arm** ($b = \{7, 8\} + 1/M$, **Diagnostic A**): **no recall cliff** —
  Timestral extrapolates both arms to NMSE `0.0030–0.0120` already at $L = 2$
  for every $M \in \{6, 8, 10, 12\}$ with no systematic large arm gap,
  refuting literal whole-patch parroting on smooth tones and establishing a
  fast 2-patch local spectral extrapolator. `ci-proto` charges smoothly.
- **Motif arm** (white $M$-patch cycles, **Claim 1 + Diagnostic C**): **exact
  $L = M + 1$ recall cliff in Timestral** across all $M \in \{6, 8, 10, 12\}$.
  Timestral sits at NMSE = `1.000` through $L = M$ (the discriminator cell
  where target $R_1$ is at position 1 but query $R_M$ has zero observed
  successors, ruling out positional cyclic copy) and drops 13–25× in a single
  step at $L = M + 1$ (`0.039–0.077`; `0.023–0.029` by $L = M + 2$), confirming
  content-based 1-gram KV retrieval. `ci-proto` stays near `0.98–1.00` for
  $M \ge 8$ (`0.811` at $M = 6, L = 12$).

## What it does

- Bands: $b = \text{base} + 1/M$ for $M \in \{6, 8, 10, 12\}$, base $\in
  \{7, 8\}$ (arm `b7` = OOV notch, arm `b8` = in-vocabulary control).
- Contexts: 16 uniform phases, $L \in \{2, \dots, 20\}$ patches; target is
  the next 32 samples (natural continuation).
- Models: Timestral, ci-proto. Reference: `oracle_ls` — least-squares
  continuation at the known frequency; ~1e-15 at every $L \ge 2$, verifying
  the task is mathematically overdetermined long before $L = M$.
- Metric: NMSE over the 16 phases (median, IQR), checkpointed per
  (model, arm, M, L) cell.

Expected outcomes (falsification in parentheses):

- Timestral: elevated NMSE plateau for $L \le M$, step drop at $L = M + 1$
  (smooth convergence at $L = 3 \ll M$ would refute patch n-gram matching and
  support sub-patch continuous frequency/phase inference). The `b8` arm's
  floor should be much lower than `b7`'s (both arms high → generic short-
  context effect, not the notch).
- ci-proto: converges at $L \approx 3$–$5$, independent of $M$.

Caveats inherited from experiments 01/02: Timestral's causal per-patch
normalization varies with $L$ (part of the deployed-model phenomenon);
ci-proto internally pads contexts to a power-of-two patch count.

**Motif arm (`scripts/motif_sweep.py`).** Same recall-cliff
question with random white motifs — a DGP with no parametric continuation,
forcing retrieval. Context = first $L$ patches of a white K-motif cycle
($K = M \in \{6, 8, 10, 12\}$), target = patch $L+1$, motifs paired across
$L$ per seed, 32 seeds. Pre-registered cells: $L < M$ is a trivial floor
(target unseen, everyone ≈ 1); $L = M$ is the discriminator — target $R_1$
sits at position 1 but query $R_M$ has no observed successor, so 1-gram
recall is exactly 0; failure there supports content-based successor
matching, success a positional "cyclic copy" rule. $L = M + 1$ restores
recall. `oracle_nn` draws the reference boundary. Experiment 02's K=1 row
is the zero-IDF reference arm (never recovers).

## Results

### Tone arm

Median NMSE over 16 phases; `oracle_ls` ≈ 1e-15 everywhere.

**Timestral — no cliff, falsification criterion met.** Both arms, all M:
`0.0030–0.0120` at $L = 2$ (`b7 M10` min `0.0030`, `b8 M6` max `0.0120`),
drifting down to `0.0005–0.0021` by $L = 20$, with no step at $L = M + 1$ and
no systematic large `b7/b8` separation (`b8/b7` median ratio ≤ `1.9×` at
$L = 2$, up to `4.1×` at individual cells; e.g. `b7` M=12: `0.0040 → 0.0005`;
`b8` M=12: `0.0035 → 0.0008`). The "Recall@L = 0 for $L \le M$" prediction is
refuted for pure tones: two patches (64 samples, >14 cycles) suffice for
Timestral to identify and extrapolate the tone. Together with Experiment
01's L1 rotation floor (~0.15, where one patch carries phase but not
frequency), the picture is: Timestral's *parametric* tone map becomes
frequency-complete at $L = 2$, so no n-gram recall is needed — which removes
the "retrieval succeeds on rotation bands" alternative explanation for why
integer copy bands fail. The copy-band failure is specific to the
zero-IDF degenerate case, not to any lack of tone knowledge.

**ci-proto — smooth charging, no step, and an unexplained arm asymmetry.**
`b7`: already `0.0050–0.0080` at $L = 2$, flat in $M$ and $L$ (`≈ 0.003–0.01`
throughout). `b8`: higher and slowly decaying — `0.08–0.18` at $L = 2$ down to
`0.0031–0.0231` by $L = 12$–$16$, with the decay tail longer for larger $M$.
No step at $L = M + 1$ in any condition. The `b8`-vs-`b7` gap at short $L$
(up to `28.5×` at `M8, L2` and `37.3×` at `M8, L3`) was not predicted and is
currently unexplained — possibly an interaction between tone frequency and
ci-proto's internal normalization/TTA path at very short contexts; flagged
for follow-up rather than interpreted here.

![cliff](figs/cliff.png)

### Motif arm

Median NMSE over 32 paired white-motif seeds; `oracle_nn` is ~2.0 for
$L \le M$ and 0.0 for $L \ge M + 1$.

| $M$ | Timestral $L=M$ | Timestral $L=M+1$ (IQR) | Timestral $L=M+2$ | Timestral $L=M+6$ | ci-proto $L=M+1$ | ci-proto $L=M+6$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 1.0001 | 0.0495 [0.034, 0.147] | 0.0249 | 0.0076 | 0.9846 | 0.8110 |
| 8 | 0.9999 | 0.0434 [0.032, 0.118] | 0.0226 | 0.0152 | 0.9959 | 0.9796 |
| 10 | 1.0002 | 0.0394 [0.036, 0.089] | 0.0266 | 0.0181 | 1.0003 | 0.9895 |
| 12 | 0.9997 | 0.0774 [0.054, 0.261] | 0.0288 | 0.0263 | 0.9975 | 0.9807 |

- **Discriminator cell $L = M$:** Timestral outputs near-zero (NMSE = 1.000)
  at every $M$, matching `oracle_nn`'s exact boundary. Target $R_1$ is already
  present at position 1, so positional cyclic copy is ruled out; Timestral's
  retrieval is content-based 1-gram successor matching.
- **Step cliff at $L = M + 1$:** one extra patch supplies the first
  $R_1 \to R_2$ transition and drops median NMSE 13–25× in a single step
  (a handful of seeds still miss at $L = M + 1$, giving wide upper quartiles;
  all seeds lock in by $L = M + 2$ at 0.023–0.029, and $M = 6, L = 12$ drops
  further to 0.0076 on the second full repeat).
- **ci-proto:** stays at 0.98–1.00 through $L = M + 6$ for $M \in \{8, 10, 12\}$
  and only begins to move at $M = 6, L = 12$ (0.811), consistent with
  Experiment 02's fixed-state capacity degradation.
- **Joint reading with the tone arm and Experiment 02:** Timestral routes
  periodic tones through a 2-token parametric map (no retrieval needed),
  uses an exact 1-gram induction head for arbitrary OOV waveforms at
  $K \ge 2$ (cliff at $L = M + 1$), and breaks specifically at $K = 1$
  because zero-IDF collapses softmax attention back to the single-token
  parametric map.

![cliff_motif](figs/cliff_motif.png)

## How to run

```sh
make
```

Artifacts: `outputs/sweep.json`, `outputs/motif_sweep.json`, `figs/cliff.png`,
`figs/cliff_motif.png`.
