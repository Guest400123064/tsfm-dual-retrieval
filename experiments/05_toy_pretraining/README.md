# Experiment 05 — toy controlled pretraining (scaffold)

## TLDR

Scaffold only so far: a smoke test verifying that both toy backbones
(`src/retrieval/model.py`: causal attention NoPE vs complex diagonal linear
SSM, identical otherwise) train on the controlled notched single-tone
generator. Both pass; pretraining runs are not started yet.

## What it does

`scripts/smoke.py` trains each mixer for 300 Adam steps (batch 64, lr 3e-3)
on uniform-band single tones minus `NOTCH7` and fails unless next-patch MSE
drops below half its initial value. Runs on CUDA when available — note the
local GTX 1070 is unsupported by the installed cu130 torch build (no sm_61
kernels), so smoke currently runs on CPU here.

## Results

Smoke passed on CPU: attn 0.99 → 0.042, ssm 1.27 → 0.046 (next-patch MSE),
~13 s per mixer (`outputs/smoke.json`).

## How to run

```sh
make
```

Artifacts: `outputs/smoke.json`.
