# tsfm-dual-retrieval

Mechanistic investigation of dual-engine dissociation, zero-IDF cold-start
deadlock, and training-free parity-carrier dithering in patched Time Series
Foundation Models (`Timestral` vs `ci-proto`).

See **[`docs/BLOG.md`](docs/BLOG.md)** for the full Distill-style narrative essay, **[`docs/README.md`](docs/README.md)** for the structured claims/evidence summary, and **[`docs/AUDIT_AND_DECISION_LOG.md`](docs/AUDIT_AND_DECISION_LOG.md)** for the full log of gaps caught and fixes applied.

## Experiments

| Dir | Role |
| --- | --- |
| [`experiments/00_copy_bands/`](experiments/00_copy_bands/README.md) | Hook: copy-band paradox replication (`Timestral` vs `ci-proto`) |
| [`experiments/01_single_token/`](experiments/01_single_token/README.md) | Claim 2: diagonal-only masking & `L=1` equivalence vs SSM charging |
| [`experiments/02_double_dissociation/`](experiments/02_double_dissociation/README.md) | Claim 1 + Control A/B: `K=1..32` OOV motif double dissociation |
| [`experiments/03_recall_cliff/`](experiments/03_recall_cliff/README.md) | Claim 1 + Diag A/C: `L=M+1` motif recall cliff vs `L=2` tone extrapolation |
| [`experiments/04_lcm_cliff/`](experiments/04_lcm_cliff/README.md) | Diag A: two-tone `L=4 ≪ LCM` refutation of literal patch-only parroting |
| [`experiments/05_cold_start_basin_and_dither/`](experiments/05_cold_start_basin_and_dither/README.md) | Claims 2 & 3 + Diag D/E: harmonic contagion, cold-start basin width, reversible `DC (+1/-1)` carrier dithering |
| [`experiments/06_multimodel_replication/`](experiments/06_multimodel_replication/README.md) | Must-Do 1: `TimesFM 3.0` (`R²=1.000`, 5–10× wider basin) & `Chronos-2` (bidirectional + `reg_token` positive control) |
| [`experiments/07_controlled_pretraining/`](experiments/07_controlled_pretraining/README.md) | Must-Do 2: 5 parameter-matched mixers × 4 carved notches × 3 seeds (`2L-RoPE`, `2L-GatedSSM`, `2L-RoPE+<BOS>`, `2L-Hybrid`, `2L-Hybrid+<BOS>`) |
| [`experiments/08_real_world_and_gated_dither/`](experiments/08_real_world_and_gated_dither/README.md) | Must-Do 3: real MIT-BIH ECG `s=32` backfire (with `s32_shift16` control), distortion-free denoising sweep, multi-patch `H=32..128`, NAB/`AR(1)` zero-regression |
| [`experiments/09_circle_map_ceiling/`](experiments/09_circle_map_ceiling/README.md) | Diag G (positive boundary): iso-spectral Circle Map (`m=0..3`) — all 4 models beat local const-freq 10–123×, sharpening the structural routing contrast |

See also [`docs/AUDIT_AND_DECISION_LOG.md`](docs/AUDIT_AND_DECISION_LOG.md) for the complete log of gaps caught and fixes applied.

## Quick check

```sh
uv run pytest
```
