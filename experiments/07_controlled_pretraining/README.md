# Experiment 07 — controlled 2-layer pretraining across 4 temporal mixers

## TLDR

**Role in main thesis:** Must-Do 2 zero-confound causal ablation
(`docs/README.md`). Holds the patch encoder (`P=32`, GLU), RMSNorm, SwiGLU
MLP, linear head, optimizer, and notched tone + random-motif mixture corpus
(`motif_ks=(2,4,8)`) strictly identical across four 2-layer mixers on the
local GTX 1070 (`.venv-gpu`, `torch==2.5.1+cu121`): `rope`, `ssm`,
`rope_bos`, and `hybrid` (Layer 0 SSM + Layer 1 RoPE), crossed with two
carved spectral notches (`notch7: [6.75, 7.5]` and `notch8: [7.75, 8.5]`).
*Status: full 8000-step × 2-seed sweep running in background; results table
and figure will be populated upon completion.*

## What it does

- Models (`src/retrieval/toy.py`): 2-layer causal forecasters (`D=128`,
  4 heads), varying only the temporal mixer (`rope` / `ssm` / `rope_bos` /
  `hybrid`). Unit tests (`tests/test_toy.py`) verify exact Proposition 1
  invariance on bare `rope` and symmetry breaking on the other three mixers.
- Corpus: 65% continuous tones `b ~ U(0.25, 15.5) \ notch` + 35% random white
  `K`-motif cycles (`K ∈ {2, 4, 8}`, excluding `K=1` to prevent single-patch
  identity shortcuts) with observation noise `σ = 0.25`, trained with full-
  sequence next-patch MSE loss.
- Evaluation: noiseless 60-band pure-tone grid + OOV white motif cycles
  `K ∈ {1, 2, 4, 8, 16}` (32 seeds).

## How to run

```sh
make STEPS=8000 SEEDS="0 1"
```

Artifacts: `outputs/results.json`, `figs/controlled_pretraining.png`.
