# Plan

## Status

Narrative, code, and experiments 00–05 consolidated and verified against a
clean-context adversarial audit (`agent-7`; all C1–C4 and M1–M7 resolved).
Core thesis lives in [`docs/README.md`](../docs/README.md): **Surface
Approximators, Not Dynamical Reasoners** (`Timestral-209M` vs `ci-proto`).

Old toy-pretraining and resampling-only scaffolds (`05_toy_pretraining`,
`06_alignment_backfire`, `model.py`, `corpus.py`, `alignment.py`) have been
removed (still recoverable from commit `a064e87` when building Must-Do 2/3).

Completed, audited, reproducible experiments (`P=32`, `horizon=32`, CPU):

- **Exp 00** (`experiments/00_copy_bands/`): pure-tone copy-band paradox
  replicated (Timestral copy median `0.117` / worst `b=15` `0.98` vs rotation
  `0.0014`; `ci-proto` `0.0030` vs `0.0057`).
- **Exp 01** (`experiments/01_single_token/`): diagonal-only attention masking
  leaves copy bands largely intact (median `R² = 0.968/0.967`, 9/15 > 0.95)
  while degrading rotation bands ~84× per-band median (93×/122× raw median);
  `ci-proto` copy error decays 22× with `L`. Causal `asinh` normalization leak
  noted as working hypothesis.
- **Exp 02** (`experiments/02_double_dissociation/`): `K=1..32` OOV motif
  double dissociation across `smooth` / detrended `walk` / `white`; Control A
  (fixed 96 patches: `ci-proto` `0.036 → 0.990`, Timestral `K=1: 0.980`,
  `K ≥ 2: 0.002–0.004`); Control B (`K=1` cycle sweep: `white` stays deadlocked
  `1.001 → 0.982`).
- **Exp 03** (`experiments/03_recall_cliff/`): tone arm falsifies pure-tone
  recall cliff (`L=2` `0.0030–0.0120` → `L=20` `0.0005–0.0021`; `ci-proto`
  short-`L` `b8/b7` gap up to `37.3×`); motif arm (`03b`) confirms exact
  `L=M+1` 1-gram KV recall cliff (`L=M` discriminator = `1.000`, `L=M+1` drops
  13–25× to `0.039–0.077`; `ci-proto` `0.98–1.00` for `M ≥ 8`).
- **Exp 04** (`experiments/04_lcm_cliff/`): two-tone LCM cliff falsified in
  all four arms (low at `L=4 ≪ LCM` and decaying smoothly with no LCM step).
- **Exp 05** (`experiments/05_cold_start_basin_and_dither/`): exact 32-pt
  orthogonal-projection harmonic contagion (`0.7·b4` subspace `0.0003 → 0.0670
  / 0.0988`, 223–329×; `+0.05 iid` restores `vs_mix` 19.2× to `0.0108`),
  paired moment-matched `iid`/`repK1`/`repK2` across all 5 bases including
  stationary `ar1_0.95`, cold-start basin parameterized by adjacent-patch RMS
  diff `d` (`linear_ramp`/`slow b=0.02` collapse at `d ≈ 0.02–0.06`; `iid` at
  `d ≈ 0.07–0.14`; `b=0.37` recovers by `L=5–8`), and scale-normalized
  `DC (+1/-1)` dithering (`src/retrieval/dither.py`, 62–313× recovery, 0.90–0.99
  DC pass-through gain, 7–138× loss under `no_sub`/`wrong_sign` ablations).

- **Exp 06** (`experiments/06_multimodel_replication/`, Must-Do 1 **DONE**):
  `TimesFM 3.0` (`R²_min = 0.999999999989` on 15/15 copy bands, 142–145×
  rotation collapse, `K=1` 1.04–1.40 → `K≥2` 0.008–0.020, 5–10× wider basin
  deadlocked through 50% `iid`, per-row `rand(1.0)` dithering cuts `repK1`
  55× / `b=15` 63×) + `Chronos-2` (bidirectional + `reg_token` positive
  control: `K=1..32` 0.002–0.003, exact `L=M+1` cliff).
- **Exp 07** (`experiments/07_controlled_pretraining/`, Must-Do 2 **DONE**):
  4-mixer × 2-notch × 2-seed (`8000` steps, GTX 1070) reproduces zero-confound
  double dissociation (`rope` `K=1: 0.83/0.92 → K=8: 0.026/0.028` vs `ssm`
  `K=1: 0.019–0.021 → K=8: 0.34/0.40`), causal notch relocation (`b=7.0: 1.266`
  → `b=8.0: 1.084`), and zero-data cures (`rope_bos` cuts `K=1` 330–380× and
  `b=7.0` 29×; `hybrid` cuts `b=8.0` 22×, wins `K=8` at `0.005–0.007`, and
  uniquely extrapolates to 3× training length `K=16` at `0.095–0.150`).
- **Exp 08** (`experiments/08_real_world_and_gated_dither/`, Must-Do 3 **DONE**):
  real MIT-BIH ECG beat-aligned `s=32` explodes `TimesFM 3.0` **50×**
  (`0.0213 → 1.0652`, R-peak `0.95 → 0.48`), rescued 21× by gated `rand`
  (`0.0510`, R-peak `0.91`); distortion-free denoising backfire (`Timestral`
  **123× worse** from `σ=0.15 → 0.00`, gated `DC` `0.0082`); multi-patch
  `H=32..128` sustains 10–107× gains; real NAB + `AR(1)` 0.0% triggers
  (`max_abs_diff = 0.0`).

## Next

All three Must-Do paper closers (`Exp 06`, `Exp 07`, `Exp 08`) are complete.

1. Walkthrough of all experiments (`Exp 00–08`) & `docs/AUDIT_AND_DECISION_LOG.md`
   with user (and optional clean-context audit of `Exp 06–08`).
2. Optional: `h2oai/timeh2o-v1` (once HF gated access is granted on the local
   account) and Circle Map ceiling.
