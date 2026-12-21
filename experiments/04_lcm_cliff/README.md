# Experiment 04 — two-tone LCM(M1, M2) alignment cliff (scaffold)

## TLDR

Will test H1's lexical-retrieval prediction against Level-2 "Spectral BM25":
superpose two individually easy tones whose composite patch sequence repeats
only every LCM(M1, M2) patches. Attention TSFMs should stay elevated until
L = LCM + 1; ci-proto's independent oscillator channels should converge at
L ≪ LCM. Scaffold so far: generator + oracle smoke test passes.

## What it does

`scripts/smoke.py` verifies, for Pair A (b1 = 2+1/3, M1 = 3; b2 = 3+1/5,
M2 = 5; LCM = 15) and Pair B ((M1, M2) = (4, 5), LCM = 20):

- the composite patch sequence repeats exactly every LCM patches and at no
  smaller lag (both are near-copy-band superpositions: each component
  completes an integer number of cycles per M_i patches);
- `oracle_nn` retrieval is exact at L = LCM+1 (median NMSE < 1e-8) and fails
  at L = LCM — the task becomes retrieval-solvable exactly where the cliff
  is predicted;
- one forward pass per model (Timestral, ci-proto) at L = 8 and L = LCM+1 on
  Pair A runs without error.

## Results

Smoke passed (`outputs/smoke.json`): periodicity and oracle checks hold for
both pairs; model forward smoke numbers are sanity values only, not results.

## How to run

```sh
make
```

Artifacts: `outputs/smoke.json`. Full sweep (L grid, phases, both pairs,
controls mirroring Experiment 03) is not scaffolded yet.
