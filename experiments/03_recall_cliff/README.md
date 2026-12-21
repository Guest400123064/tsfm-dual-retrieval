# Experiment 03 — slow-rotation context recall cliffs (L = M + 1)

## TLDR

Tests H1's recall-cliff prediction: on a pure tone rotating slowly across
patches ($b = 7 + 1/M$, so the patch sequence repeats exactly every $M$
patches), attention TSFMs should stay at high error while $L \le M$ (no
historical n-gram match, Recall@L = 0) and drop in a step at $L = M + 1$,
shifting rightward in lockstep with $M$; ci-proto should lock onto the
constant angular advance within a few patches. A matched **b = 8 + 1/M arm**
separates a generic retrieval miss from the parametric-notch story: both
arms should cliff at $L = M+1$, but the $L \le M$ floor should be high only
for the OOV band 7. **Results placeholder — fill after the run.**

## What it does

- Bands: $b = \text{base} + 1/M$ for $M \in \{6, 8, 10, 12\}$, base $\in
  \{7, 8\}$ (arm `b7` = OOV notch, arm `b8` = in-vocabulary control).
- Contexts: 16 uniform phases, $L \in \{2, \dots, 20\}$ patches; target is
  the next 32 samples (natural continuation).
- Models: Timestral, ci-proto. Reference: `oracle_ls` — least-squares
  continuation at the known frequency; ~0 at every $L \ge 2$, verifying the
  task is mathematically overdetermined long before $L = M$.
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

## Results

Pending run.

## How to run

```sh
make
```

Artifacts: `outputs/sweep.json`, `figs/cliff.png`.
