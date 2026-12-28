# Experiment 07 — parameter-matched controlled 2-layer pretraining (5 mixers × 4 notches)

## TLDR

**Role in main thesis:** Must-Do 2 causal closure (`docs/README.md`), upgraded
to v2 after Clean-Context Audit #3 (`agent-8`). Holding the patch encoder
(`P=32`, GLU), RMSNorm, SwiGLU MLP, linear head, optimizer, per-patch motif
normalization, and notched corpus strictly identical across **five
parameter-matched 2-layer mixers** (`436,896–437,408` params, within 0.12%)
× **four carved spectral notches** (`notch5`, `notch7`, `notch8`, `notch11`)
× **3 seeds** (`60` runs on GTX 1070, `3000` steps, `batch = 128`):

- **Parameter-matched fixed-`L` double dissociation (12 runs per mixer):**
  Evaluated at fixed `L = 16` (matching training length) on per-patch
  normalized random-phase non-divisor OOV motifs `K ∈ {1..7}` (zero `cyc[0]`,
  fixed-lag, or length-extrapolation confounds): bare `2L-RoPE` deadlocks on
  `K = 1` (`1.0029`) and copies `K = 2..7` (`0.0016–0.0020`), whereas
  parameter-matched `2L-GatedSSM` solves `K = 1` (`0.0234`, **43× better**)
  and degrades overall to `K = 7` (`0.6013`, **316× worse** than
  `2L-RoPE`), with a non-monotonic dip at `K = 6` retained in the results table.
- **Surgical notch relocation & zero-data architectural cure (4/4 notches):**
  Bare `2L-RoPE` fails on every carved OOV copy band (`b = 5, 7, 8, 11`:
  `0.974, 1.220, 1.258, 1.146`) while generalizing 2.9–9.1× better to the
  equally carved OOV rotation neighbors (`0.198, 0.418, 0.438, 0.126`).
  Without changing a single training sample, adding `<BOS>` (`2L-RoPE+<BOS>`)
  cuts `K = 1` **669×** (`0.0015`) and slashes all four carved copy notches
  **8–19×** (`0.064–0.138`); `2L-Hybrid` cuts them **9–29×** (`0.042–0.109`);
  and **`2L-Hybrid+<BOS>` ranks #1 on 4/4 carved notches** (`0.029–0.046`,
  **24–42× lower** than bare `2L-RoPE`) while holding `K = 1..7` at
  `0.0012–0.0017`.

## What it does

- **Models (`src/retrieval/toy.py`):** Five parameter-matched 2-layer causal
  forecasters (`D = 128`, 4 heads): `rope` (`436,896`), `rope_bos`
  (`437,024`), `hybrid` (`437,152`, Layer 0 `GatedComplexSSM` + Layer 1
  `CausalRoPEAttention`), `hybrid_bos` (`437,280`), and `ssm` (`437,408`,
  2L `GatedComplexSSM` with input-dependent sigmoid gate and unnormalized
  complex diagonal recurrence). `tests/test_toy.py` verifies exact
  Proposition 1 invariance on `rope`, symmetry breaking on all other four,
  and `<1%` parameter-count parity.
- **Corpus:** 65% continuous pure tones `b ~ U(0.25, 15.5) \ notch` (zero
  pure-tone power inside the carved interval; broadband motif noise remains
  present) + 35% per-patch normalized white `K`-motif cycles with non-divisor
  `K ∈ {2, 3, 4, 5, 6, 7}` and random cyclic phase offsets, observation noise
  `σ = 0.25`, next-patch MSE loss (`3000` AdamW steps, `batch = 128`, cosine
  LR `3e-3 → 1e-4`), 3 seeds × 4 notches (`[4.75, 5.5]`, `[6.75, 7.5]`,
  `[7.75, 8.5]`, `[10.75, 11.5]`).
- **Evaluation:** Noiseless 60-band pure-tone grid (`L = 16`, 16 phases) +
  64 per-patch normalized random-phase OOV white motifs per `K ∈ {1..7}` at
  fixed `L = 16`.

## Results

### A — Carved OOV copy & rotation bands across 4 notches (median [min, max] over 3 seeds)

| mixer (params) | `notch5` `b=5` / `5.25` | `notch7` `b=7` / `7.25` | `notch8` `b=8` / `8.25` | `notch11` `b=11` / `11.25` |
| --- | --- | --- | --- | --- |
| `rope` (`436,896`) | **0.974** / 0.198 | **1.220** / 0.418 | **1.258** / 0.438 | **1.146** / 0.126 |
| `ssm` (`437,408`) | 0.180 / 0.866 | 0.131 / 1.011 | 0.181 / 1.180 | 0.250 / 1.152 |
| `rope_bos` (`437,024`) | 0.071 / 0.110 | 0.064 / 0.090 | 0.082 / 0.081 | 0.138 / 0.070 |
| `hybrid` (`437,152`) | 0.109 / 0.156 | 0.042 / 0.042 | 0.057 / 0.106 | 0.047 / 0.072 |
| **`hybrid_bos`** (`437,280`) | **0.040** / **0.032** | **0.029** / 0.094 | **0.031** / **0.045** | **0.046** / **0.057** |

Seed ranges (`[min, max]`) for `hybrid_bos` on carved copy bands: `b=5`
`[0.040, 0.078]`, `b=7` `[0.005, 0.108]`, `b=8` `[0.029, 0.062]`, `b=11`
`[0.026, 0.072]` — non-overlapping with `rope`'s `[0.914, 1.357]` on every
arm.

### B — Fixed `L = 16` OOV white motifs `K = 1..7` (median over all 12 runs per mixer)

| mixer | `K=1` | `K=2` | `K=3` | `K=4` | `K=5` | `K=6` | `K=7` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rope` (bare) | **1.0029** | 0.0017 | 0.0017 | 0.0016 | 0.0016 | 0.0020 | 0.0019 |
| `ssm` (GatedComplexSSM) | **0.0234** | 0.0232 | 0.0354 | **0.2583** | **0.2710** | **0.1537** | **0.6013** |
| `rope_bos` | **0.0015** | 0.0012 | 0.0014 | 0.0012 | 0.0013 | 0.0014 | 0.0013 |
| `hybrid` | **0.0018** | 0.0015 | 0.0015 | 0.0017 | 0.0017 | 0.0017 | 0.0017 |
| **`hybrid_bos`** | **0.0017** | **0.0012** | **0.0014** | **0.0014** | **0.0013** | **0.0014** | **0.0014** |

- Note on compute parity: per-step GPU wall time is ~1.6–2.8× slower for
  Python-looped SSM layers (~85–150s vs ~50s for RoPE at 3000 steps) while
  parameter counts and training tokens seen (`3000 × 128 × 16 = 6.14M`
  patches) are strictly matched.

![controlled_pretraining](figs/controlled_pretraining.png)

## How to run

```sh
make            # defaults: STEPS=3000 BATCH=128 SEEDS="0 1 2" (uses .venv-gpu if present)
```

Artifacts: `outputs/results.json`, `figs/controlled_pretraining.png`.
