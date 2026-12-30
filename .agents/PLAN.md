# Plan

## Status

Experiments 00–10 are implemented and their archived numerical results have been
checked. All P0 identification/external-validity controls are now closed, with
prefix dilution scoped to an effective-anchor-count contribution rather than a
uniquely identified Softmax law. Exp 10 identifies a shared TimesFM 3.0
last-context previous-token readout but rejects the stronger claim that prefix rescue
reactivates content-addressed induction. The per-position screening supports a
charge-like anti-phase output transient; the geometry atlas alone does not identify
a charge or counting code. Causal follow-up now supports a shared remediation/exit
direction: TimesFM single-layer transfer remains partial, whereas Timestral L3
transfer is near-complete with matched-direction controls. Sparse head, module, and
neuron searches did not identify a sufficient local circuit; Timestral neuron 1299
has only a small selective contribution. The single-rectifier search is stopped.
Local Jacobian decomposition shows that tail-null components retain most pooled-vector
rescue in both flagship models; this is first-order local geometry, not a global null
space or direct linear output write. TimesFM cross-`A` patching establishes
previous-token OV and current-residual channel writability, not their natural-forward
contributions. Same-`A` QK/OV mediation partly transfers actual-anti rescue but largely
bypasses the local node under common-vector injection. Thus direct vector remediation
is not a replay of natural prefix circuitry, and no unique local switch is identified.
The recommended early-experiment closure is complete. Remaining work is
reproducibility, final narrative wording, and paper/blog freeze.

Core thesis lives in [`docs/README.md`](../docs/README.md): **Surface
Approximators, Not Dynamical Reasoners**. The main comparison is
`Timestral-209M` vs `ci-proto`, with replications and controlled toy models in
Experiments 06–07.

### Interpretation to preserve

`K=1` / Zero-IDF does **not** imply that every grid-aligned sequence must have
high error. The claim is that cross-patch retrieval/extrapolation loses its
routing signal, so the model falls back to **parametric lookup**: success then
depends on whether pretraining covered the case. Healthy `b=4` and divisor bands
are positive controls for covered cases, not counterexamples. Experiment 07
provides controlled causal evidence by moving the held-out notch and showing
that RoPE copy failure follows the notch while OOV rotation can still succeed.

## Existing evidence

Experiments use `P=32` and, unless stated otherwise, `H=32`. Exceptions are
`Chronos-2` on its native `P=16` grid, multi-horizon arms in Exp 08, and
real-clock ECG arms whose sample counts follow the estimated beat interval.

- **Exp 00** (`experiments/00_copy_bands/`): pure-tone copy-band paradox;
  Timestral copy median `0.117` / worst `b=15` `0.98` vs rotation `0.0014`;
  `ci-proto` `0.0030` vs `0.0057`.
- **Exp 01** (`experiments/01_single_token/`): the original diagonal mask leaves
  copy bands largely intact but also changes forecast-query self/context mixing.
  Fixed-final-frame × forecast-self controls close this confound: no-self
  L16/L1/diag copy forecasts match to `1.43e-6`, while rotation median NMSE is
  `0.00163` for L16 versus `0.86828` for L1/diag. Forecast self provides a strong
  single-patch continuation channel; `ci-proto` copy error decays with `L`.
- **Exp 02** (`experiments/02_double_dissociation/`): `K=1..32` OOV motif
  dissociation across `smooth`, detrended `walk`, and `white`; fixed-96-patch
  Control A gives `ci-proto` `0.036 → 0.990`, while Timestral changes from
  `K=1: 0.980` to `K≥2: 0.002–0.004`.
- **Exp 03** (`experiments/03_recall_cliff/`): tone arm supports rapid multi-
  patch spectral extrapolation rather than a pure-tone recall cliff. The motif
  arm establishes an exact `L=M+1` repetition-triggered successor-copying
  boundary. Sparse one-shot induction is layout-dependent (`0.0490 / 0.5121 /
  0.9951` at primary positions `0 / 8 / 13`). Repeating `A→B` at an independently
  varied second position restores `0.0147 / 0.0224 / 0.0250`; dual successor
  swaps track `Q` at `0.0158 / 0.0213 / 0.0251`, and all 18 layouts score
  `<0.05`. Claim **repetition-supported successor copying**; the early-context
  limitation is specific to sparse evidence.
- **Exp 04** (`experiments/04_lcm_cliff/`): two-tone LCM cliff falsified in all
  four arms; low error appears at `L=4 ≪ LCM` without an LCM step.
- **Exp 05** (`experiments/05_cold_start_basin_and_dither/`): harmonic
  contagion, moment-matched `iid`/`repK1`/`repK2`, finite cold-start basins,
  and approximately reversible dither recoveries. These support a routing degeneracy, not a
  universal failure of every Zero-IDF input.
- **Exp 06** (`experiments/06_multimodel_replication/`): TimesFM 3.0 and
  Chronos-2 replications/positive controls, including diagonal masking,
  `K=1..32`, cold-start, and dither arms.
- **Exp 07 v2** (`experiments/07_controlled_pretraining/`): 60 runs over five
  parameter-matched mixers, four carved notches, and three seeds. RoPE vs
  GatedSSM shows the controlled double dissociation; `hybrid_bos` ranks first
  on all four notches and retains `K=1..7` performance.
- **Exp 08** (`experiments/08_real_world_and_gated_dither/`): strong recovery
  on real ECG morphology after **per-beat annotation-based resampling**, plus
  denoising backfire, prefix dilution, multi-step forecasts, and nonperiodic
  zero-trigger controls. Duration-matched raw-clock and global-resampling
  controls do **not** reproduce the collapse, so the ECG result is a
  preprocessing stress test rather than evidence of an industrial failure.
- **Exp 09** (`experiments/09_circle_map_ceiling/`): near-iso-spectral,
  carrier-dominant Circle Map; 35/36 cells beat the local constant-frequency
  baseline by **1.309–123×**. This rules out that baseline, not all harmonic
  extrapolation mechanisms.
- **Exp 10** (`experiments/10_timesfm3_circuit/`): all-head causal screen plus
  held-out position/residual patching identifies `L18H0` as TimesFM 3.0's
  dominant last-context previous-token readout; forecast-query interventions
  are identity operations for `H=32`. `L1H7` successor processing is weaker and
  distributed, and non-periodic transfer remains unsolved, so claim shared
  readout engagement rather than induction reactivation. Per-position readout
  confirms an exact bare fixed point and gradual anti-phase recovery; zero's
  late decay largely disappears when running statistics are frozen. Common
  random/anti-minus-bare offsets are nearly parallel. TimesFM transfer is
  substantial but partial (`1.0548 → 0.5182` random L5, `0.2131` anti L1,
  actual anti `0.00975`), and top-50/all-FFN injection is insufficient and
  bimodal. Timestral branch-specific L3 injection is near-complete
  (`0.9937 → 0.00477/0.00503`) with matched Gaussian controls at baseline;
  L0–L2 controls are not direction-specific. Sparse head/module/neuron searches
  reject a localized sufficient circuit. Timestral neuron 1299 has only a small
  selective contribution (`~7.6%` NMSE increase), supporting a distributed,
  redundant implementation of the shared exit/remediation direction. Pooling
  training offsets over all positions still transfers to held-out samples and
  positions: at A16, global direction plus position RMS gives TimesFM
  `0.6768/0.2927` and Timestral `0.00374/0.00413` for random/anti. This is
  partial TimesFM remediation and near-complete Timestral transfer, not an
  all-layer universal vector or a replay of actual prefix computation.

## Remediation roadmap

Work in order. Do not strengthen a manuscript claim until its acceptance check
passes; if an experiment is inconclusive, keep the narrower claim and record the
result rather than adding another speculative mechanism.

### P0.1 — Make the Exp 03b retrieval mechanism identifiable — **DONE**

**Gap.** At `L=M+1`, the current sequence simultaneously introduces the first
content successor and the first evidence of global period `M`. A purely
periodic-position algorithm exactly reproduces the archived cliff boundaries.

**Minimal experiment.** Add a fixed-`L`, non-periodic induction battery. Embed
one random OOV bigram `[A,B]` among otherwise unique random filler motifs and
end with query `A`; the target is `B`. Independently vary the bigram's absolute
position and the query lag. Add two matched-pair interventions:

- query swap: keep history and positions fixed, change the final query from `A`
  to another historical motif `C`, so the target changes from `B` to `D`;
- successor swap: keep query and positions fixed, replace historical successor
  `B` with `Q`, so the prediction must track the current context's value.

Content and periodic routes may coexist; no arm requires the periodic route to
fail. Position information may also be part of induction (finding the successor
requires `+1`). What must be ruled out is content-independent fixed-position or
fixed-lag copying.

**Acceptance.** The content successor oracle must solve the battery, while
fixed-position/fixed-lag baselines fail across the sweep. Low model error must
generalize across positions/lags, and predictions must track both query and
successor swaps. This supports **functional content-addressed 1-gram
induction**, not a claim to have identified a unique internal attention circuit.

**Outcome.** Sparse one-shot position/lag generalization was falsified, but the
supported follow-up overturned a general early-gate interpretation. With two
independently positioned `A→B` examples, all 18 layouts reach Timestral NMSE
`<0.05`; primary-position medians are `0.0147 / 0.0224 / 0.0250`, and dual
successor swaps track `Q` at `0.0158 / 0.0213 / 0.0251`. Fixed-position/lag
rules score `1.50–1.75`, while `ci-proto` remains near 1. The manuscript now
uses **repetition-supported successor copying**. Sparse query swaps supply the
query-sensitivity evidence; the supported arm repeats only the successor swap,
so no unique internal circuit is claimed.

**Deliverables.** Deterministic JSON, discriminating figures/tables, unit tests
for sequence construction and matched pairs, and aligned updates to Exp 03,
`docs/README.md`, `docs/BLOG.md`, and the audit log are complete.

### P0.2 — Put Exp 08 on a real sampling clock and add deployment baselines — **DONE (claim narrowed)**

**Gap.** Current ECG inputs and targets are constructed by resampling every
R-peak-delimited beat to exactly `s` points. Gate parameters are selected on the
same experiment set, and aggregate medians hide patient/window heterogeneity.

**Minimal experiment.**

- Add raw-clock and global-resampling arms that do not use future beat
  annotations to construct the model input or target grid.
- Keep the current beat-aligned arm as a clearly labeled stress test.
- Add recursive seasonal-naive (`lag=s`) and persistence baselines.
- Report per-record distributions, worst windows, and pooled medians; tune gate
  threshold/epsilon on patient-disjoint validation records and evaluate once on
  held-out records.
- Replace the unreproduced exploratory unaligned `adj_cos=0.11–0.39` with the
  checked-in per-grid values; retain the old range only as superseded history.

**Acceptance.** A real-clock arm must demonstrate the alignment/denoising
backfire before the text calls it an industrial sampling failure. Recovery
claims must state whether performance merely returns to seasonal-naive level or
exceeds it. All real-world plots must expose record 121-style residual failures
rather than relying only on pooled medians.

**Outcome.** The acceptance condition for an industrial failure was **not met**.
Native 360 Hz with `4928/308` context/horizon samples gives Timestral/TimesFM3
`0.6755/0.8079` versus seasonal-naive `1.6736`; global `s=32` gives
`0.4343/0.5186`, the lowest median among global grids, and has adjacent cosine
`0.285`. All ten leave-one-record-out folds select `bare`. Per-window/per-record
distributions and worst cases are archived, including record 121. Documents now
scope the strong beat-warp recovery to an annotation-based preprocessing stress
test. PTB-XL/Traffic remain optional generalization checks, not a reason to
search for a supporting real-clock result.

### P0.3 — Isolate prefix-count dilution from RoPE position effects — **DONE (claim scoped)**

**Gap.** Scaling prefix count with context length changes token count, RoPE
positions, and input distribution together.

**Minimal experiment.** Add a fixed-effective-prefix-count positional placebo
matched for total context length and the nearest anchor position, plus a NoPE
toy-attention arm where only token count changes. Reuse the existing prefix
implementation and metrics. The black-box control extends Exp 08 Part D on the
same inputs. The toy control trains paired RoPE/NoPE models on the Exp 07
`notch7` corpus for three seeds, then evaluates `repK1` and carved `b=7` at
`L=16..128` with one, proportional, and position-matched placebo prefixes.

**Acceptance.** Claim count dilution as the mechanism only if the effect survives
without RoPE and the position-matched placebo does not reproduce it. Until then,
all documents must say **consistent with prefix-count dilution**, not proof of
Softmax count scaling rather than RoPE decay.

**Outcome.** On TimesFM 3.0 at `L=128`, single/proportional/placebo NMSE is
`0.0465 / 0.0112 / 0.0240` on `repK1` and `0.2085 / 0.0202 / 0.4416` on `b=15`.
The position-matched placebo only partly helps `repK1` and worsens `b=15`, so
position and total token count alone do not reproduce the recovery. Paired
parameter-identical toy models retain the directional count benefit without
RoPE in all three seeds on both probes: NoPE single/proportional/placebo medians
are `0.7485 / 0.4447 / 1.3878` on `repK1` and `1.2035 / 1.0123 / 1.5729` on
carved `b=7`. However, absolute toy errors remain high and the RoPE toy does not
reproduce flagship-level prefix recovery. The supported claim is an
**effective-anchor-count contribution not reducible to RoPE position alone**,
not proof of literal Softmax `m/(L+m)` weights or a sufficient universal cure.

### P0.4 — Align the K=1 claim everywhere with training-coverage fallback — **DONE**

**Required wording.** Zero-IDF removes/degrades the cross-patch routing signal;
the fallback is parametric lookup, whose error is conditional on training
coverage. It is not a deterministic high-error law for all aligned sequences.

**Action.** Audit all README/docs/figure captions for universal-deadlock
language. Explicitly use healthy `b=4`, divisor bands, and Exp 07 notch movement
as the joint evidence for coverage-dependent fallback. Distinguish controlled
toy causality from what can be inferred about black-box pretrained models.

**Acceptance.** No statement implies that `K=1` alone is sufficient for high
error, and every strong routing claim points to its corresponding control.

**Outcome.** A repository-wide wording audit found no remaining universal
high-error claim. The main documents explicitly use coverage-dependent
parametric fallback and cite healthy divisor bands plus Exp 07 notch movement.
Prefix-dilution causal wording was separately downgraded until the scoped P0.3
outcome above.

### P1.1 — Correct and bound the Circle Map conclusion — **DONE**

**Outcome.** All current documents report the exact **1.309–123×** range and use
`near-iso-spectral` or `carrier-dominant`. The conclusion is limited to beating
local constant-frequency extrapolation; smooth multi-harmonic extrapolation
remains a sufficient explanation, and no document claims identification of a
latent phase map or instantaneous nonlinear velocity. No additional harmonic
baseline is needed for this scoped capability-boundary claim.

### P1.2 — Make model and data inputs reproducible

- Record resolved Hugging Face commit SHA and relevant package versions in every
  newly generated model result, not just the model name.
- Backfill revisions only when the exact cached snapshot can be identified;
  otherwise rerun the affected core result rather than guessing provenance.
- Pin the NAB upstream commit and record raw-file SHA256 manifests while keeping
  raw data ignored.
- Ensure each default `make` target regenerates its reported tables and figures,
  including any data-download prerequisite or a clear fail-fast instruction.

**Acceptance.** A clean checkout can identify the exact code, model weights, and
raw bytes behind every final headline result.

### P1.3 — Clean historical and regression-test wording — **DONE (documentation)**

**Outcome.** The audit log explicitly marks Exp 07's 8000-step and Exp 08's
exploratory ECG results as superseded v1 and points to the current sections.
The non-aligned regression text now distinguishes directly measured gated-dither
forecasts from the gated-prefix zero-trigger implication derived from their
shared gate. Regression-test references match the refactored suite, and all
research documents retain GitHub-compatible `$...$` / `$$...$$` math delimiters.

### P1.4 — Identify reference-dependent accumulation geometry — **DONE (claims scoped; sufficient/local circuit unresolved)**

- Trace per-layer Q/K/V and residual geometry across token positions for bare,
  anti-phase, zero, and random-reference controls on held-out random `A` patches.
- Separate an immediate manifold jump from progressive accumulation, and test
  whether any candidate direction/subspace is shared across different `A` values.
- Require a causal intervention on the candidate geometry before calling it a
  charge or counting code; QK/V plots alone remain diagnostics.
- Explain both anti-phase persistence and zero-prefix decay rather than selecting
  only the positive arm.

**Outcome.** The atlas archives residual and pre/post-RoPE Q/K geometry over 16
held-out white-noise `A` patches and all four arms. Bare residual and pre-RoPE
Q/K/V are position-invariant to numerical precision. Every prefix creates shared
updates (peak residual shared-step `0.506/0.655/0.633` for anti/zero/random),
while final NMSE differs (`0.0120/0.6117/0.0681`). Anti-phase retains high
layer-18 cross-`A` rank (`~10.5` after `A5`) alongside its shared trajectory;
zero/random end near `1.1`. This is the current candidate geometry. However,
random also largely rescues, bare layer-19 rank is high (`10.08`) despite
failure, and RMS reaches a steady scale rather than charging monotonically. No
single statistic explains persistence/decay, so the claim remains descriptive.
A prefix-alignment bug exposed by the position plot was fixed at collection and
the atlas rerun. Six-arm controls now show that zero's normalized gain alone does
not rescue bare copying, while freezing statistics after the first real `A`
removes most late zero-prefix decay (`A16` NMSE `0.6117 -> 0.0567`). A mean
random-minus-bare residual direction agrees across batches (held-out cosine
median `0.9862`), but its best single-layer transfer only reduces held-out bare
NMSE from `1.0548` to `0.5182`; matched random directions do not reproduce the
improvement. Actual random-prefix rescue is also batch-dependent (median
`0.0681 -> 0.4964`). This is partial causal evidence for a shared remediation
direction, not a complete charge/counting/copy circuit. Do not call random
prefix a generally reliable fix or the offset a sufficient circuit. Anti-derived
and random-derived mean offsets are nearly parallel (layers 2–18 mean cosine
`0.9977`), but anti has higher common energy and RMS. Anti-derived L1 transfer
reaches NMSE `0.2131`; rescaling the random direction to anti RMS reaches
`0.2325`, while a Gaussian control at that RMS gives `1.3167`. A uniform random
L5 scan plateaus (`0.5182/0.5076` at `1/2x`, then `0.9219` at `4x`). This
supports a shared approximately rank-1 exit/remediation direction with a
position-dependent magnitude profile. It does not uniquely identify a cold
attractor, mismatch detector, or global `c_cold` vector; under that hypothesis
the measured `prefix - bare` direction corresponds to exit, roughly `-c_cold`.

Cross-position analysis now separates direction from magnitude over all 16 `A`
positions. At TimesFM L5, random/anti off-diagonal cosine means are
`0.9976/0.9977` (minima `0.9855/0.9871`), while random RMS decays from its
`11.53` peak to `6.62` and anti enters a `~15.35` plateau. Timestral plus L3 has
lower whole-window means (`0.9394/0.9496`, minima `0.6490/0.7203`) despite high
adjacent cosines (`0.9913/0.9951`), and RMS rises `3.91 -> 5.25` /
`4.28 -> 5.85`; mirror results are similar. The transferable TimesFM direction
is nearly time-invariant at L5, whereas Timestral's direction rotates gradually
across distant positions. This does not support an all-layer global rank-1
vector or alter the per-position causal intervention results.
Module accounting puts `74.95%` of the held-out L1 exit projection in the two
FFNs (`45.22%` L1, `29.73%` L0) and `19.14%` in L1 sequence attention. Top-50 L1
FFN neurons reproduce the complete all-FFN causal injection effect
(`0.6942` versus `0.6989`, random-neuron controls `1.0534–1.0604`), but all-FFN
injection only reaches `0.6989` versus bare `1.0548`, and improves only 8/16
held-out `A` while worsening 8/16. Treat this as a sparse partial rectifier
component, not a sufficient circuit. Stop the single-rectifier search; full and
sample-uniform rescue still requires the remaining components.

Timestral shows a more causally complete instance of the common-direction
phenomenon. Its official symmetric inference has distinct plus and mirrored
branches whose
residual offsets are not sign-symmetric, so they must be analyzed separately.
Both branches have common-energy fraction about `0.86` and held-out alignment
about `0.92`; random/anti mean offsets align at cosine about `0.99`. Injecting
the branch-specific training offset at L2 reduces held-out bare NMSE from
`0.9937` to `0.00337/0.00356`, close to actual random/anti prefixes
(`0.00236/0.00249`). L3 also rescues (`0.00477/0.00503`) while norm-matched
Gaussian controls remain near baseline; L0–L2 controls can rescue partially or
strongly, so early-layer effects are not direction-specific. The common exit
direction in Timestral is therefore causal and much more complete, but its
specificity is confined to the middle blocks.

Timestral circuit attribution rejects a localized rectifier. At the clean L3
readout, L3 MLP has a sparse projection (`31%` module share; top 5 neurons cover
`68%` positive coverage and `98%` of the MLP net), but injecting or removing
top-k/all L3 MLP neurons barely changes behavior (injection `0.981–0.985`
versus bare `0.994`; anti removal `0.00264–0.00313` versus intact `0.00249`).
The largest attention head contributes only `6.2%`. Removing single modules
from anti has its largest effects at L0/L1 attention (`0.034/0.044` NMSE) and
L0/L1 MLP (`0.011/0.014`), but no removal approaches bare failure. Timestral's
common direction is causally distributed across redundant early modules; sparse
readout concentration is not circuit evidence.

Boundary-position probes support a clean local-feature population. With one
outlier among repeated random A patches, anti/zero/random at p0 all rescue
(`0.0025/0.0024/0.0024`), and random p4/p8/p12 rescue, but p13/p14/p15 degrade
to `0.0329/1.240/0.999`. Thus copying needs a repeated run after the boundary.
Top L0 neurons are persistent causal mismatch/history latches (neuron 719:
`-0.89` uniform, flipping to about `-0.09` after any mismatch). L2 neuron 1216
and L3 neuron 1299 are graded run-length accumulators; 1299 rises with
consecutive matching patches and its final value (`3.07/4.19/4.93` for run
length `1/2/3`) tracks failed/partial/good behavior. L3 neuron 1531 spikes only
on the outlier token. The common exit direction still aligns strongly at p14
(`cos=0.839`) despite behavioral failure, showing that the latch direction does
not encode the separate run-length threshold. The subsequent direct neuron edits
below test accumulator redundancy; run-length perturbation without moving the
outlier remains an optional discriminator, not a requirement for the scoped
distributed-population claim.

Direct single-neuron causal edits confirm redundancy. No-edit Timestral
inference is exact, while edited outputs change substantially. Replacing L0-719
and/or L3-1299 activations in bare with their anti A-run trajectories gives
NMSE `0.99358/0.98914/0.98895` versus bare `0.99368`; imposing them on p14
worsens `1.23996` to `1.24534/1.32138/1.32425`. Clamping anti activations back
to bare gives `0.002502/0.002675/0.002690` versus anti `0.002486`, while random
neuron controls stay at `0.002486–0.002492`. Neuron 1299 therefore has a small
selective causal contribution (`~7.6%` NMSE increase) but is neither sufficient
nor a behavioral threshold; 719 has essentially no individual effect.

## Final verification and narrative freeze

1. Run `uv run ruff check .`, `uv run ruff format --check .`, `uv run ty check`,
   and `uv run pytest` after implementation changes.
2. Rerun every affected experiment end to end from its default Makefile target;
   recompute headline metrics from archived predictions and inspect every new
   figure at final size.
3. Check that README, experiment READMEs, blog, plan, and audit log use the same
   current numbers and claim strength. Preserve negative/inconclusive results.
4. Request a final clean-context adversarial audit focused only on unresolved
   identification and external-validity gaps.
5. Freeze the story only after P0 items pass or are explicitly narrowed. The
   robust core is the observed double dissociation, coverage-dependent K=1
   fallback, cold-start recovery, and controlled toy causality—not a claim that
   every aligned sequence fails or that one baseline identifies a unique circuit.
