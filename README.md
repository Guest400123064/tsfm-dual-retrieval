# tsfm-dual-retrieval

Mechanistic investigation of dual-engine dissociation, zero-IDF cold-start
deadlock, and training-free parity-carrier dithering in patched Time Series
Foundation Models (`Timestral` vs `ci-proto`).

See **[`docs/README.md`](docs/README.md)** for the full thesis, claims,
evidence tables, ruled-out alternative explanations, and roadmap.

## Experiments

| Dir | Role |
| --- | --- |
| [`experiments/00_copy_bands/`](experiments/00_copy_bands/README.md) | Hook: copy-band paradox replication (`Timestral` vs `ci-proto`) |
| [`experiments/01_single_token/`](experiments/01_single_token/README.md) | Claim 2: diagonal-only masking & `L=1` equivalence vs SSM charging |
| [`experiments/02_double_dissociation/`](experiments/02_double_dissociation/README.md) | Claim 1 + Control A/B: `K=1..32` OOV motif double dissociation |
| [`experiments/03_recall_cliff/`](experiments/03_recall_cliff/README.md) | Claim 1 + Diag A/C: `L=M+1` motif recall cliff vs `L=2` tone extrapolation |
| [`experiments/04_lcm_cliff/`](experiments/04_lcm_cliff/README.md) | Diag A: two-tone `L=4 ≪ LCM` refutation of literal patch-only parroting |
| [`experiments/05_cold_start_basin_and_dither/`](experiments/05_cold_start_basin_and_dither/README.md) | Claims 2 & 3 + Diag D/E: harmonic contagion, cold-start basin width, reversible `DC (+1/-1)` carrier dithering |

## Quick check

```sh
uv run pytest
```
