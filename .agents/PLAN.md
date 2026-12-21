# Plan

## Status

- Repo setup done: `pyproject.toml`, `uv.lock`, `.venv`, `.pre-commit-config.yaml`,
  `.gitignore`, `.agents/AGENTS.md`.
- Experiment 00 (`experiments/00_copy_bands/`) complete: Timestral vs ci-proto
  pure-tone copy-band probe (60 bands × 16 phases, natural continuation).
  Copy paradox replicates on Timestral (integer-band notches, worst b=15 at
  NMSE 0.98); ci-proto shows no copy-band notch. Results in the experiment
  README.
- Shared code: `src/retrieval/` has `data.py` (pure-tone generator),
  `backends.py` (Timestral + ci-proto loaders), `plotting.py` (AAAI style).
- Experiment 01 (`experiments/01_single_token/`) complete: Prop. 1 holds for
  Timestral — L1 and diagonal-mask conditions are nearly identical to L16 on
  copy bands (median R² 0.97, khat stable at b=7/b=8) and ~100× worse on
  rotation bands; ci-proto shows smooth charging decay with L. Caveat:
  rotation-band floor is the parametric map (~0.15 median), not the
  pre-registered 0.8.
- Experiment 02 scaffolded (`experiments/02_double_dissociation/`): random OOV
  motif cycles, 3 constructions × K ∈ {1..32} × 64 seeds, oracle/persistence
  baselines; ready to run.
- Exp 5 assets ready: `src/retrieval/model.py` (toy attn NoPE/RoPE + complex
  SSM, shared everything else), notched pretraining samplers in `data.py`.
- Exp 6 draft plan at `experiments/06_alignment_backfire/README.md` (no code).
- Sweeps use `src/retrieval/checkpoint.py` for incremental per-cell caching.
- Master plan: [`docs/README.md`](../docs/README.md) (four-act storyline, hypotheses
  H1–H3, Experiments 1–6).
- Models for inference: TimesFM 2.5, Timestral, Chronos-Bolt, `ci-proto`
  (Mamba-3; installed via PyPI package `continuousintelligence`, import as
  `import continuousintelligence as ci`, weights load from HF
  `ContinuousIntelligence/ci-proto`).
- Hardware: local GPU is a GTX 1070 with driver 572.70 — too old for the installed
  torch cu13x builds, so all inference runs on CPU (`torch.cuda.is_available()`
  is False). ci-proto uses its portable `torch` backend here; the fused `mamba3`
  backend needs Ampere+.

## Next

- Pick the first experiment from `docs/README.md` (Experiment 1 appears first) and
  scaffold `experiments/<NN>_<slug>/` following the layout in
  [`AGENTS.md`](./AGENTS.md).
