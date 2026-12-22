# Experiment 03 — slow-rotation context recall cliffs (L = M + 1)

## TLDR

Tests H1's recall-cliff prediction across two arms:

- **Tone arm** ($b = \{7, 8\} + 1/M$): **the cliff does not exist** —
  Timestral extrapolates both arms to NMSE ≈ 0.005–0.01 already at $L = 2$
  for every $M \in \{6, 8, 10, 12\}$ with no arm contrast, while ci-proto
  charges smoothly. Pure-tone continuation is parametric (frequency-complete
  at $L = 2$) and never needs patch retrieval.
- **Motif arm** (white $M$-patch cycles, no parametric continuation): **the
  exact $L = M + 1$ recall cliff appears in Timestral** across all
  $M \in \{6, 8, 10, 12\}$. Timestral sits at NMSE = 1.000 through $L = M$
  (the discriminator cell where target $R_1$ is in context but query $R_M$
  has no observed successor) and drops 13–25× in a single step at
  $L = M + 1$ (0.039–0.077; 0.023–0.029 by $L = M + 2$), confirming
  content-based 1-gram successor matching (induction head) rather than
  positional cyclic copy. ci-proto stays near 0.98–1.00 across $M \ge 8$
  (0.81 at $M = 6, L = 12$).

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
0.005–0.014 at $L = 2$, drifting down to 0.001–0.006 by $L = 20$, with no
step at $L = M + 1$ and no b7/b8 difference (e.g. `b7` M=12: 0.007 → 0.003;
`b8` M=12: 0.006 → 0.001). The "Recall@L = 0 for $L \le M$" prediction is
refuted for pure tones: two patches (64 samples, >14 cycles) suffice for
Timestral to identify and extrapolate the tone. Together with Experiment
01's L1 rotation floor (~0.15, where one patch carries phase but not
frequency), the picture is: Timestral's *parametric* tone map becomes
frequency-complete at $L = 2$, so no n-gram recall is needed — which removes
the "retrieval succeeds on rotation bands" alternative explanation for why
integer copy bands fail. The copy-band failure is specific to the
zero-IDF degenerate case, not to any lack of tone knowledge.

**ci-proto — smooth charging, no step, and an unexplained arm asymmetry.**
`b7`: already 0.005–0.012 at $L = 2$, flat in $M$ and $L$ (≈0.003–0.01
throughout). `b8`: higher and slowly decaying — 0.08–0.18 at $L = 2$ down to
0.008–0.02 by $L = 12$–$16$, with the decay tail longer for larger $M$. No
step at $L = M + 1$ in any condition. The `b8`-vs-`b7` gap at short $L$ (up
to ~18×) was not predicted and is currently unexplained — possibly an
interaction between the tone frequency and ci-proto's internal
normalization/TTA path at very short contexts; flagged for follow-up rather
than interpreted here.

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
