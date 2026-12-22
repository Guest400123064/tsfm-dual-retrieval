# Experiment 05 — toy controlled pretraining: causal notch sculpting

## TLDR

Trains matched toy backbones (2-layer, hidden 128; attention NoPE / complex
diagonal SSM / alternating `alt`) from scratch on a fully controlled mixture
corpus with zero power inside a spectral notch (Arm-Notch7, Arm-Notch8), to
test H1 causally: the attention arm should keep generalizing to the unseen
OOV *rotation* band (b = 7.25) via its induction circuit while developing a
surgical failure at the equally unseen *copy* band (b = 7.0), relocatable to
b = 8 on command under Arm-Notch8; the SSM arm should bridge both.
**Pipeline written, smoke passed; full runs not started.**

## What it does

- Corpus (`src/retrieval/corpus.py`): mixture of (tone, cycle, noise) rows
  with default weights (0.6, 0.3, 0.1). Tones sample bands uniformly minus
  the arm's notch; cycles are K ∈ {1,2,4} random white motifs repeated
  (induction circuits only form on repeated-token statistics — a tone-only
  corpus would not grow them); noise rows stand in for broadband background.
- `scripts/pretrain.py`: one (arm, mixer, seed) run — AdamW, 20k steps,
  batch 64, lr 3e-3 — logging early readings every 1000 steps: `copy_k2`
  induction probe (K=2 white-motif copy NMSE; gates interpretability of the
  notch result) and band probes at 7.0 / 7.25 / 8.0 / 8.25. Finished runs
  are skipped (cheap resume).
- `scripts/evaluate.py`: canonical band-grid notch probe per checkpoint,
  median over seeds, `figs/notch_<arm>.png` with the notch shaded.
- `scripts/smoke.py`: quick trainability check of both mixers (passed: loss
  drops ~25× in 300 steps on CPU).

Falsification: no copy-band notch in the attention arm after verified
induction (copy_k2 ≈ 0), or a notch in the SSM arm, would break the
architectural attribution.

## Results

Smoke passed on CPU (attn 0.99 → 0.042, ssm 1.27 → 0.046; `outputs/smoke.json`).
Full runs pending — local torch has no CUDA on the GTX 1070 (sm_61
unsupported by cu130 wheels), so training is CPU-bound: ~15 min per
(arm, mixer, seed) run at 20k steps.

## How to run

```sh
make            # smoke + all arms/mixers/seeds + evaluation (long)
make smoke      # trainability check only
make pretrain ARMS=notch7 MIXERS="attn ssm" SEEDS="0 1"
```

Artifacts: `outputs/smoke.json`, `outputs/ckpt/*.pt`, `outputs/log_*.json`,
`outputs/eval_<arm>.json`, `figs/notch_<arm>.png`.
