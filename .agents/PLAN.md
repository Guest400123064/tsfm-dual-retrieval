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
- **Exp 07 v2** (`experiments/07_controlled_pretraining/`, Must-Do 2 **DONE**):
  60 runs (5 parameter-matched mixers `436,896–437,408` params × 4 carved
  notches `5/7/8/11` × 3 seeds, `3000` steps, `batch=128`, fixed `L=16`
  per-patch normalized random-phase motifs `K=1..7`): `rope` vs `GatedSSM`
  double dissociation (`K=1: 1.003 vs 0.023`, 43×; `K=7: 0.0019 vs 0.601`,
  316×); `rope` copy notches `0.974–1.258` vs OOV rotation `0.126–0.438`;
  **`hybrid_bos` ranks #1 on 4/4 notches (`0.029–0.046`, 24–42× lower)** and
  holds `K=1..7` at `0.0012–0.0017`.
- **Exp 08** (`experiments/08_real_world_and_gated_dither/`, Must-Do 3 **DONE**):
  stratified MIT-BIH ECG `s=32` / `s32_shift16` (`TimesFM 3.0`: `0.913 / 1.124`
  → subtraction-free `[-p_1]` prefix `0.0419 / 0.0379`, 22–30×, beating parity
  dither `0.081 / 0.051`; `H=128`: `1.021 → 0.0591`, 17×); distortion-free
  denoising sweep on both `pulse_comb_s32` (Timestral 123× backfire cured by
  `g(0.985)`) and `ecg_beat_s32`; long-context prefix dilution `L=4..128`
  (Timestral zero dilution to 4,096 steps; TimesFM 3.0 holds to `L=64`); NAB +
  `AR(1)` 0.0% trigger rate (`max_abs_diff = 0.0`).
- **Exp 09** (`experiments/09_circle_map_ceiling/`, Diag G **DONE**):
  iso-spectral Circle Map (`b=2.37`, `m=0..3`) — all 4 models beat local
  const-freq 10–123× in 35/36 cells (positive capability boundary contrasting
  with routing pathologies).

## Next

All experiments (`Exp 00–09`) and 3 clean-context audits are complete. Ready
for walkthrough of `docs/AUDIT_AND_DECISION_LOG.md` & `Exp 00–09` with user.
