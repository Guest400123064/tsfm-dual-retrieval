# Experiment 03 — slow-rotation context recall cliffs (L = M + 1)

## TLDR

Tests H1's recall-cliff prediction: on a pure tone rotating slowly across
patches ($b = 7 + 1/M$, patch sequence repeats every $M$ patches), attention
TSFMs should stay at high error while $L \le M$ and drop in a step at
$L = M + 1$. **Result: the cliff does not exist — the experiment's own
falsification criterion fires.** Timestral extrapolates both arms to NMSE
≈ 0.005–0.01 already at $L = 2$ (64 samples, >14 full tone cycles), at every
$M \in \{6, 8, 10, 12\}$; the b7/b8 arm contrast is empty. ci-proto shows
smooth charging instead, converging by $L \approx 8$–$16$, with no step at
$L = M + 1$ either. Pure-tone continuation in Timestral is therefore not
limited by patch n-gram retrieval recall — consistent with Experiment 01's
finding that its parametric map decodes frequency/phase well on rotation
bands — which makes the integer-band copy failure *more* paradoxical, not
less.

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

**Motif arm (`scripts/motif_sweep.py`, written, not run).** Same recall-cliff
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

Implication for Experiment 04: with Timestral resolving tones parametrically
from $L = 2$, any LCM cliff in the `inv` arms is unlikely (consistent with
the 04 smoke's early signal); a cliff, if it exists at all, should survive
only in the `oov` arms where the parametric fallback is poor and retrieval
becomes necessary.

## How to run

```sh
make
```

Artifacts: `outputs/sweep.json`, `figs/cliff.png`.
