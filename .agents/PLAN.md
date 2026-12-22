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
- Experiment 02 (`experiments/02_double_dissociation/`) complete: the double
  dissociation replicates on all three constructions. Timestral fails K=1
  (0.62 smooth / 1.00 white / 1.11 walk-detrended; three distinct fallback
  modes — attenuated copy / near-zero / constant level) but copies unseen
  motifs at ≤0.005 from K=2 on. ci-proto is best at K=1 and degrades
  monotonically with K (amplitude collapse, not waveform blur). Controls:
  fixed-96-patch K sweep (white) shows the K trend is not a long-context
  artifact; K=1 cycle-count sweep shows Timestral's K=1 failure is NOT
  length-invariant for smooth/walk (qualifies the strict zero-IDF reading,
  consistent with exp01's normalization leak). walk construction fixed to
  genuine linear detrending after audit. ci-proto internally pads contexts
  to power-of-two patch counts (documented in README caveats).
- Clean-context audits of exp01/exp02 done (two independent read-only
  subagents); exp01 README wording softened per audit (R² criterion 9/15,
  normalization leak in diag mask, no Timestral length sweep).
- Exp 5 assets ready: `src/retrieval/model.py` (toy attn NoPE/RoPE + complex
  SSM + alternating `alt`, shared everything else), notched pretraining
  samplers in `data.py`, mixture corpus in `corpus.py`; `05_toy_pretraining`
  has smoke/pretrain/evaluate scripts (micro-run verified, full runs pending).
- Experiment 03 (`experiments/03_recall_cliff/`) complete: the recall cliff
  does NOT exist — falsification criterion met. Timestral extrapolates both
  arms (b7/b8 + 1/M) to NMSE ~0.005–0.01 already at L=2 for all M, no step
  at L=M+1, no arm contrast → pure-tone continuation is parametric
  (frequency-complete from 2 patches), not n-gram retrieval. ci-proto shows
  smooth charging with an unexplained b8-vs-b7 asymmetry at short L (up to
  ~18×). Implication: exp04 LCM cliff likely only in oov arms.
- Exp 4 full sweep written (`04_lcm_cliff/scripts/sweep.py`): 4 arms crossing
  in-vocab vs OOV base bands × LCM 15/20, oracle_ls reference, not run yet.
- Exp 6 scripts written (not run): `alignment.py` (adjacent-cosine trigger +
  fixed α=30/32 wrapper + beat warp), `synthetic.py` (jittered comb, s grid),
  `ecg.py` (global + per-beat alignment).
- Exp 6 draft plan at `experiments/06_alignment_backfire/README.md`; data
  fetched (5 MIT-BIH sinus records + 3 NAB series, git-ignored `data/`).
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

- Clean-context audit of exp 01 + 02 (separate read-only subagents), then
  proceed to Experiment 3 (slow-rotation cliff) / 4 (multi-tone) /
  5 (toy models) per `docs/README.md`.
