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

## Next (Frozen to Must-Do Paper Closers)

1. **Must-Do 1:** replicate core matrix on `google/timesfm-3.0-pytorch`,
   `amazon/chronos-2` (`use_reg_token=true` natural control), and (with HF
   auth) `h2oai/timeh2o-v1`.
2. **Must-Do 2:** 2-layer controlled pretraining (`2L-RoPE`, `2L-SSM`,
   `2L-RoPE + <BOS>/Sink`, `2L-Hybrid`) on local GTX 1070 via a dedicated
   CUDA-12 `.venv-gpu` with `sm_61`-compatible PyTorch.
3. **Must-Do 3:** real-world MIT-BIH ECG / event-stream alignment + pre-
   smoothing backfire and similarity-gated `DC (+1/-1)` wrapper on `H=32` and
   `H=96/128`.
4. **Optional / Scoped diagnostics:** Circle Map ceiling; fixed-stats `L=1` vs
   `L=16` check for Timestral; `ci-proto` `b8/b7` short-`L` asymmetry.
