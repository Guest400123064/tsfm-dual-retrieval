# Experiment 03 — slow-rotation context recall cliffs (L = M + 1)

## TLDR

**Role in main thesis:** Separates Timestral's dual engines for **Claim 1**
and resolves **Diagnostics A & C** (`docs/README.md`):

- **Tone arm** ($b = \{7, 8\} + 1/M$, **Diagnostic A**): **no recall cliff** —
  Timestral extrapolates both arms to NMSE `0.0030–0.0120` already at $L = 2$
  for every $M \in \{6, 8, 10, 12\}$ with no systematic large arm gap,
  refuting literal whole-patch parroting on smooth tones and establishing a
  fast 2-patch local spectral extrapolator. `ci-proto` charges smoothly.
- **Motif arm** (white $M$-patch cycles): **exact $L = M + 1$
  repetition-triggered successor-copying cliff in Timestral** across all
  $M \in \{6, 8, 10, 12\}$. Timestral sits at NMSE = `1.000` through $L = M$
  and drops 13–25× at $L = M + 1$ (`0.039–0.077`; `0.023–0.029` by
  $L = M + 2$). This arm alone cannot distinguish content addressing from
  periodic-position copying; the non-periodic induction battery below provides
  the missing discriminator. `ci-proto` stays near `0.98–1.00` for $M \ge 8$.
- **Non-periodic induction battery:** With only one `A→B` example, Timestral
  is layout-dependent: `0.0490 / 0.5121 / 0.9951` at primary positions
  `0 / 8 / 13`. Adding a second independently positioned `A→B` example drops
  error to **`0.0147 / 0.0224 / 0.0250`**; replacing both successors with `Q`
  gives `0.0158 / 0.0213 / 0.0251`. All 18 supported layouts stay below
  `0.05`, while `ci-proto` remains near 1. The early-context limitation is
  therefore specific to sparse one-shot evidence, not a general induction
  ceiling.

## What it does

- Bands: $b = \text{base} + 1/M$ for $M \in \{6, 8, 10, 12\}$, base
  $\in \{7, 8\}$ (arm `b7` = OOV notch, arm `b8` = in-vocabulary control).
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
$L$ per seed, 32 seeds. At $L < M$ the target is unseen; at $L = M$ the query
has no observed successor and no patch has repeated; at $L = M + 1$ the first
query successor and the first periodic repeat appear together. `oracle_nn`
draws the content-retrieval boundary, but cannot by itself exclude periodic
position copying. Experiment 02's K=1 row is the zero-IDF reference arm.

**Non-periodic induction battery (`scripts/induction_sweep.py`).** Each fixed
$L=16$ context embeds two random OOV bigrams among otherwise unique white
motifs. The base arm ends in query `A` and targets its historical successor
`B`; query swap changes only the final query to `C` and targets `D`; successor
swap changes only `B` and requires the prediction to track the new value. The
base and successor arms sweep the primary bigram across positions 0–13. Query
swap instead holds the unused primary bigram at position 8 and independently
sweeps the queried secondary bigram, preventing a fixed-lag shortcut. Query
lags span 2–15 with no global periodicity. We compare 32 paired seeds against
nearest-content, best-fixed-position, and best-fixed-lag baselines. Because
absolute position and lag are coupled at fixed $L$, `position_lag_sweep.py`
also holds patch 0 fixed while varying lag, and holds lag 7 fixed while varying
absolute position. This tests functional content-addressed 1-gram induction,
not a unique internal attention circuit.

**Supported-transition control (`scripts/induction_support_sweep.py`).** The
sparse arm supplies only one `A→B` example, so near-zero forecasting can be a
reasonable prior rather than evidence that a clearly specified time-series rule
was missed. The supported arm repeats `A→B` at a second, independently varied
position before ending in `A`; the matched successor arm replaces both `B`
values with `Q`. Primary positions `{0,8,13}` each pair with six legal secondary
positions (18 layouts, 32 seeds). This independent grid is necessary: a single
secondary at patch 12 would let fixed patch-13 copying solve most cells. Across
the final grid, the best fixed rules score `1.7471 / 1.5508 / 1.5000` on
sparse/supported/successor arms; the nearest-content oracle is exact.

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

- **Boundary cell $L = M$:** Timestral outputs near-zero (NMSE = 1.000)
  at every $M$. Target $R_1$ is present at position 1, but neither a content
  successor rule nor a periodic-position rule has yet observed evidence that
  it follows $R_M$; this cell therefore does not discriminate the mechanisms.
- **Step cliff at $L = M + 1$:** one extra patch supplies the first
  $R_1 \to R_2$ transition and drops median NMSE 13–25× in a single step
  (a handful of seeds still miss at $L = M + 1$, giving wide upper quartiles;
  all seeds lock in by $L = M + 2$ at 0.023–0.029, and $M = 6, L = 12$ drops
  further to 0.0076 on the second full repeat).
- **ci-proto:** stays at 0.98–1.00 through $L = M + 6$ for $M \in \{8, 10, 12\}$
  and only begins to move at $M = 6, L = 12$ (0.811), consistent with
  Experiment 02's fixed-state capacity degradation.
- **Joint reading with the tone arm and Experiment 02:** Timestral routes
  periodic tones through a 2-token parametric map (no retrieval needed) and
  exhibits repetition-triggered successor copying for arbitrary OOV waveforms.
  The separate non-periodic battery shows that one-shot copying is
  layout-dependent, while repeated local transitions restore copying across
  the tested positions; see the supported-transition control below.

![cliff_motif](figs/cliff_motif.png)

### Non-periodic induction battery

Median NMSE over 32 seeds. `oracle_nn` is exactly 0 in every cell; the best
fixed-position and fixed-lag rules both have aggregate median NMSE `1.85–1.89`
across each arm, so no content-independent position rule solves the battery.

| Arm | Timestral lag 2 | Timestral lag 9 | Timestral lag 15 | ci-proto range |
| --- | ---: | ---: | ---: | ---: |
| Induction | 0.9916 | 0.1662 | **0.0557** | 0.996–1.000 |
| Query swap | 0.9976 | 0.1559 | **0.0485** | 0.995–1.000 |
| Successor swap | 0.9964 | 0.1826 | **0.0598** | 0.995–0.999 |

The matched interventions track the same favorable/unfavorable layout rather
than establishing position-general **one-shot** induction. Two orthogonal
controls identify the sparse early-context advantage: with the bigram fixed at
patch 0, lags 5–15 all achieve `0.026–0.152`; with lag fixed at 7, positions
`0,2,4,6,8` yield `0.048, 0.147, 0.359, 0.386, 0.490`. Absolute position and
the amount of preceding context remain coupled in the latter control.

![induction](figs/induction.png)
![position vs lag](figs/induction_position_lag.png)

### Supported local transitions overturn the general early-gate reading

Median NMSE pools 32 seeds × six independent secondary positions per primary.
All 18 individual supported layouts have Timestral NMSE `< 0.05`; the supported
successor-swap maximum is `0.0449`. Thus neither a single favorable secondary
position nor memorizing `B` explains the recovery.

| Primary position (query lag) | Sparse `A→B` | Supported `A→B` | Supported `A→Q` | `ci-proto` supported |
| --- | ---: | ---: | ---: | ---: |
| 0 (15) | 0.0490 | **0.0147** | **0.0158** | 0.9694 |
| 8 (7) | 0.5121 | **0.0224** | **0.0213** | 0.9776 |
| 13 (2) | 0.9951 | **0.0250** | **0.0251** | 0.9782 |

The corrected interpretation is **repetition-supported successor copying**:
sparse one-shot evidence has a strong layout prior, but repeated local
transitions unlock robust copying across this grid. The supported arm repeats
the successor intervention, not the query intervention; query sensitivity comes
from the sparse matched-pair arm, and no unique internal circuit is identified.

![supported induction](figs/induction_support.png)

## How to run

```sh
make
```

Artifacts: `outputs/sweep.json`, `outputs/motif_sweep.json`,
`outputs/induction_sweep.json`, `outputs/induction_support_sweep.json`,
`outputs/position_lag_sweep.json`, `figs/cliff.png`, `figs/cliff_motif.png`,
`figs/induction.png`, `figs/induction_support.png`, and
`figs/induction_position_lag.png`.
