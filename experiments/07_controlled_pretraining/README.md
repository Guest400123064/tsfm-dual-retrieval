# Experiment 07 — controlled 2-layer pretraining across 4 temporal mixers

## TLDR

**Role in main thesis:** Must-Do 2 zero-confound causal closure
(`docs/README.md`). Holding the patch encoder (`P=32`, GLU), RMSNorm, SwiGLU
MLP, linear head, optimizer, and notched tone + random-motif mixture corpus
(`motif_ks=(2,4,8)`) strictly identical across four 2-layer mixers (`8000`
steps × 2 seeds on GTX 1070):

- **Zero-confound double dissociation:** On identical data, bare `2L-RoPE`
  deadlocks on unseen `K=1` white motifs (`0.829 / 0.920`) and copies
  `K=2..8` (`0.006–0.028`), whereas `2L-SSM` nails `K=1` (`0.019–0.021`,
  **40–48× lower**) and degrades **14×** on `K=8` (`0.342 / 0.399`).
- **Causal notch relocation & zero-data architectural cure:** Carving
  `[6.75, 7.5]` vs `[7.75, 8.5]` moves `2L-RoPE`'s copy-band spike on command
  (`b=7.0: 1.266 → 0.0015`; `b=8.0: 0.0013 → 1.084`). Without changing a
  single training sample, prepending one learned `<BOS>` token (`2L-RoPE +
  <BOS>`) cuts `K=1` **330–380×** (`0.0025 / 0.0024`) and slashes the carved
  copy notch **4–29×** (`b=7.0: 0.0433`, `b=8.0: 0.258`).
- **`2L-Hybrid` (1L SSM + 1L RoPE) wins across all regimes:** Cures `K=1`
  (`0.0036–0.0039`), slashes carved copy notches (`b=7.0: 0.196`, `b=8.0:
  0.0500` — **22× lower**), achieves the lowest `K=8` error (`0.0046–0.0070`),
  and is the *only* mixer that extrapolates to out-of-distribution context
  length `K=16` (`48` patches = 3× training length: **`0.095 / 0.150`** vs
  `1.25–1.58` for all other mixers).

## What it does

- **Models (`src/retrieval/toy.py`):** 2-layer causal forecasters (`D=128`,
  4 heads), varying only the temporal mixer: `rope`, `ssm`, `rope_bos` (+1
  learned `<BOS>` token prepended before Layer 0), and `hybrid` (Layer 0
  complex SSM + Layer 1 causal RoPE). `tests/test_toy.py` verifies exact
  Proposition 1 invariance on `rope` and symmetry breaking on the other three.
- **Corpus:** 65% continuous tones `b ~ U(0.25, 15.5) \ notch` + 35% random
  white `K`-motif cycles (`K ∈ {2, 4, 8}`, excluding `K=1` so `K=1` cannot
  cheat via a single-patch identity shortcut), observation noise `σ = 0.25`,
  full-sequence next-patch MSE loss, `8000` AdamW steps (cosine schedule),
  2 seeds per `(arm, mixer)` on GTX 1070 (`.venv-gpu`, `torch==2.5.1+cu121`).
- **Evaluation:** Noiseless 60-band pure-tone grid + OOV white motif cycles
  `K ∈ {1, 2, 4, 8, 16}` (32 seeds each).

## Results

Median NMSE over 2 seeds (`outputs/results.json`):

### Arm `notch7` (zero training power on `b ∈ [6.75, 7.5]`)

| mixer | `b=4.0` | `b=7.0` (OOV copy) | `b=7.25` (OOV rot) | `b=8.0` | `K=1` | `K=2` | `K=8` | `K=16` (3× len) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rope` (bare) | 0.0015 | **1.2659** | 1.2438 | 0.0013 | **0.8292** | 0.0055 | 0.0258 | 1.4058 |
| `ssm` (complex) | 0.0027 | 0.2325 | 0.5032 | 0.0031 | **0.0208** | 0.0148 | **0.3419** | 1.4965 |
| `rope_bos` (+1 token) | 0.0019 | **0.0433** | 0.4013 | 0.0012 | **0.0025** | 0.0021 | 0.0177 | 1.2817 |
| `hybrid` (SSM+RoPE) | 0.0016 | 0.1955 | **0.2741** | 0.0015 | **0.0039** | 0.0022 | **0.0070** | **0.0949** |

### Arm `notch8` (zero training power on `b ∈ [7.75, 8.5]`)

| mixer | `b=4.0` | `b=7.0` | `b=8.0` (OOV copy) | `b=8.25` (OOV rot) | `K=1` | `K=2` | `K=8` | `K=16` (3× len) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rope` (bare) | 0.0015 | 0.0015 | **1.0843** | 1.3865 | **0.9196** | 0.0230 | 0.0281 | 1.5226 |
| `ssm` (complex) | 0.0031 | 0.0021 | 0.4167 | 0.3864 | **0.0189** | 0.0154 | **0.3994** | 1.5844 |
| `rope_bos` (+1 token) | 0.0013 | 0.0014 | 0.2578 | 0.6986 | **0.0024** | 0.0020 | 0.0097 | 1.2473 |
| `hybrid` (SSM+RoPE) | 0.0011 | 0.0015 | **0.0500** | **0.0801** | **0.0036** | 0.0020 | **0.0046** | **0.1501** |

- **Caveat noted honestly:** In this small 2-layer (`D=128`) model, OOV
  rotation bands inside the carved notch (`b=7.25` / `b=8.25`) also remain
  elevated for `rope` (`1.24 / 1.39`) rather than dropping to `<0.01`, likely
  because the 128-d patch encoder itself has limited OOV spectral coverage.
  The sharp causal contrasts are nevertheless unambiguous: on identical data,
  `rope` vs `ssm` reproduces the exact `K=1` vs `K=8` double dissociation,
  and adding `<BOS>` or `1L SSM + 1L RoPE` cures `K=1` (200–380×) and sharply
  reduces both carved copy notches without altering the corpus.

![controlled_pretraining](figs/controlled_pretraining.png)

## How to run

```sh
make STEPS=8000 SEEDS="0 1"
```

Artifacts: `outputs/results.json`, `figs/controlled_pretraining.png`.
