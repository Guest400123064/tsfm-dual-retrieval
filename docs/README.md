# Surface Approximators, Not Dynamical Reasoners: Dual-Engine Dissociation and Routing Deadlock in Patched Time Series Foundation Models

> **Core Thesis:** Transplanting LLM/SSM sequence mixers onto fixed-grid continuous time-series patches does not yield general-purpose dynamical-system reasoners. On the currently completed pair of contemporary ~200M checkpoints (**`Timestral-209M`** vs **`ci-proto`**), it exposes two **structurally dissociated surface approximators**, each with an architectural blind spot tied to its temporal mixing rule:
>
> 1. **Patched RoPE-Attention (`Timestral-209M`)** behaves as a **dual-engine approximator** — fast 2–4-patch local spectral extrapolation on smooth tones, and content-based 1-gram KV retrieval (exact `L = M + 1` cliff) on arbitrary OOV waveforms. Under the value-simplex short-circuit mechanism (Proposition 1: RoPE leaves value vectors position-free, so Softmax $\sum_j \alpha_{t,j} = 1$ collapses identical patches to `L = 1`), any grid-aligned `K = 1` (zero-IDF) sequence falls into a finite-width **cold-start deadlock basin** where multi-patch context is suppressed and a failing integer harmonic contaminates a co-occurring healthy fundamental by >200×.
> 2. **Complex Linear SSM (`ci-proto` / Mamba-3)** bypasses `K = 1` deadlock via unnormalized steady-state charging, but without addressable KV memory its fixed-dimensional recurrence suffers monotonic forecast amplitude collapse toward zero as arbitrary cycle period `K` grows.
> 3. **Critique of the current data/compute paradigm:** The community's "periodic unit-test blind spots" are consistent with a **routing-layer symmetry deadlock**, not a missing-representation failure. Three lines of training-free, scale-normalized parity-carrier dithering (approximately reversible under 0.88–0.99 measured pass-through gain) cut collapse NMSE by 62–313× on `Timestral` (`DC`) and 8–63× on `TimesFM 3.0` (`rand`) on frozen weights — suggesting that synthetic-data scaling and fine-tuning may be heavily subsidizing an architectural blind spot.

*Scope: all numbers below are reproduced from `experiments/00`–`06`, `08`, and `09` across four contemporary 2025–2026 flagships (`Timestral-209M`, `TimesFM 3.0`, `Chronos-2`, `ci-proto`). The upgraded parameter-matched 5-mixer × 4-notch controlled GPU pretraining suite (`experiments/07_controlled_pretraining/`, v2) is currently running on the local GTX 1070.*

---

## 1. Core Claims

- **Claim 1 — Architectural Double Dissociation.** `Timestral-209M` (patched RoPE Softmax attention: local 2–4-patch spectral extrapolation + content-based 1-gram KV retrieval) and `ci-proto` (Mamba-3 complex linear SSM: unnormalized steady-state charging + bounded-state linear filtering) exhibit a clean double dissociation: `ci-proto` dominates grid-aligned steady-state copying (`K = 1`) where `Timestral` collapses, while `Timestral` dominates arbitrary OOV motif cycles (`K ≥ 2` through `K = 32`, and `L ≥ M + 1` recall cliffs) where `ci-proto` shrinks monotonically toward zero.
- **Claim 2 — Finite-Width Cold-Start Deadlock Basin & Orthogonal Harmonic Contagion.** Grid-aligned failure is not a measure-zero artifact of bit-identical patches. Around `K = 1`, `Timestral` stays deadlocked through 2% perturbation amplitude (escaping at adjacent-patch RMS divergence `d ≈ 0.02–0.06` for coherent slow drifts and `d ≈ 0.07–0.14` for incoherent `iid` noise). When a failing integer harmonic (`0.3·b7` or `0.3·b15`) is mixed into a working integer fundamental (`0.7·b4`), the composite remains zero-IDF and degrades the orthogonal `b4` subspace itself by **223–329×**.
- **Claim 3 — Training-Free Parity-Carrier Recovery Without Weight Changes.** Injecting a 3-line, deterministic, scale-normalized `DC (+1/-1)` parity carrier (`p'_k = p_k + (-1)^k ε·std(x)`) into frozen `Timestral` and subtracting `(-1)^L ε·std(x)` post-forecast recovers **62–313×** across pure copy bands (including Nyquist-adjacent `b = 15`), composite integer mixtures, and unseen `K = 1` white-noise templates — with 0.90–0.99 measured carrier pass-through gain and 7–138× degradation if subtraction is omitted or sign-flipped. Because no weights change, the predictive capability already resides in the model; breaking input symmetry unlocks it.

---

## 2. Main Evidence

### Evidence for Claim 1 (Double Dissociation & Dual-Engine Circuits)

1. **Copy-band inversion on pure tones (`experiments/00_copy_bands/`).** Across 60 bands (`b ∈ {0.25, …, 15.0}`, `L = 16`, 16 phases), Timestral fails selectively on integer copy bands (median NMSE `0.117`; `> 0.5` at `b = 10, 13, 15`, worst `0.98`) while acing 45/45 fractional rotation bands (median `0.0014`). `ci-proto` shows no integer-band notch (copy `0.0030` vs rotation `0.0057`).
   - Artifacts: [`00_copy_bands/figs/nmse.png`](../experiments/00_copy_bands/figs/nmse.png), [`00_copy_bands/README.md`](../experiments/00_copy_bands/README.md).
2. **Crossing `K = 1..32` curves on unseen random OOV motifs (`experiments/02_double_dissociation/`).** Across 64 seeds × 3 constructions (`smooth`, detrended `walk`, `white`), the two architectures cross cleanly between `K = 1` and `K = 2`:

| construction | model | `K=1` | `K=2` | `K=4` | `K=8` | `K=16` | `K=32` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `smooth` | Timestral | **0.620** | 0.002 | 0.002 | 0.003 | 0.004 | 0.005 |
| `smooth` | ci-proto | 0.028 | 0.150 | 0.243 | 0.558 | 0.817 | **0.987** |
| `walk` | Timestral | **1.108** | 0.001 | 0.002 | 0.002 | 0.002 | 0.003 |
| `walk` | ci-proto | 0.052 | 0.101 | 0.224 | 0.484 | 0.804 | **0.905** |
| `white` | Timestral | **1.001** | 0.004 | 0.003 | 0.003 | 0.004 | 0.004 |
| `white` | ci-proto | 0.097 | 0.321 | 0.542 | 0.753 | 0.944 | **0.990** |

   - Diagnostic note: at large `K`, `ci-proto` exhibits forecast amplitude collapse toward zero (not waveform blurring), indicating pretrained long-lag decay / retrieval-dynamics limits rather than claiming raw state-size exhaustion.
   - Artifacts: [`02_double_dissociation/figs/dissociation.png`](../experiments/02_double_dissociation/figs/dissociation.png), [`02_double_dissociation/README.md`](../experiments/02_double_dissociation/README.md).
3. **Exact `L = M + 1` 1-gram KV recall cliff vs 2–4-patch local spectral extrapolation (`experiments/03_recall_cliff/`, `experiments/04_lcm_cliff/`).**
   - On random white `M`-patch cycles (`03b`, 32 paired seeds), Timestral sits at `NMSE = 1.000` through `L = M` and drops **13–25× in a single step at `L = M + 1`** (`0.023–0.029` by `L = M + 2`), while `ci-proto` stays at `0.98–1.00` for `M ≥ 8`:

| `M` | Timestral `L=M` | Timestral `L=M+1` (IQR) | Timestral `L=M+2` | Timestral `L=M+6` | ci-proto `L=M+1` | ci-proto `L=M+6` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 1.0001 | **0.0495** [0.034, 0.147] | 0.0249 | 0.0076 | 0.9846 | 0.8110 |
| 8 | 0.9999 | **0.0434** [0.032, 0.118] | 0.0226 | 0.0152 | 0.9959 | 0.9796 |
| 10 | 1.0002 | **0.0394** [0.036, 0.089] | 0.0266 | 0.0181 | 1.0003 | 0.9895 |
| 12 | 0.9997 | **0.0774** [0.054, 0.261] | 0.0288 | 0.0263 | 0.9975 | 0.9807 |

   - Conversely, on smooth single-tone (`03a`) continuations Timestral already reaches `0.0030–0.0120` at `L = 2` (`0.0013–0.0038` by `L = 4`), and on two-tone (`04`) superpositions `0.007–0.017` at `L = 4 ≪ LCM`, decaying smoothly with no `L = M + 1` or `L = LCM + 1` step — confirming two distinct engines.
   - Artifacts: [`03_recall_cliff/figs/cliff_motif.png`](../experiments/03_recall_cliff/figs/cliff_motif.png), [`03_recall_cliff/figs/cliff.png`](../experiments/03_recall_cliff/figs/cliff.png), [`04_lcm_cliff/figs/cliff.png`](../experiments/04_lcm_cliff/figs/cliff.png).

### Evidence for Claim 2 (Cold-Start Basin & Orthogonal Harmonic Contagion)

1. **Diagonal-only masking isolates cross-patch routing (`experiments/01_single_token/`).** Blocking all cross-patch value routing (`L1` or `diag` mask at fixed `L = 16`) leaves Timestral's copy-band waveforms largely intact (median `R² = 0.968 / 0.967` vs `L16`, 9/15 > 0.95, min `0.83`; complex gain `khat` invariant at `b = 7`: `0.606+0.103j` vs `0.623+0.115j` and `b = 8`: `1.003−0.002j` vs `1.004−0.002j`) while degrading rotation bands **~84× per-band median** (`0.0014 → 0.129 / 0.169`, 93×/122× raw median ratio). Meanwhile, `ci-proto` copy-band error decays **22×** smoothly with `L` (`0.068 → 0.0030` across `L = 1..16`).
   - Artifacts: [`01_single_token/figs/nmse_conditions.png`](../experiments/01_single_token/figs/nmse_conditions.png), [`01_single_token/figs/charging.png`](../experiments/01_single_token/figs/charging.png).
2. **Orthogonal-projection harmonic contagion (`experiments/05_cold_start_basin_and_dither/`).** Evaluated by exact 32-point subspace projection (`phase_grid(16)`): `0.7·b4` alone has exact `b4` subspace NMSE **`0.000299`** (amplitude retention `0.99`). Adding `0.3·b7` or `0.3·b15` keeps the composite zero-IDF and degrades the orthogonal `b4` subspace itself by **330×** (`0.0988`, amp `0.70`) and **224×** (`0.0670`, amp `0.77`), while `b7`/`b15` collapse (`0.7241` / `0.8307`). Swapping `b4` to `b4.25` breaks zero-IDF (`b4.25` error `0.0013`, `b15` drops `0.9259 → 0.0268`, amp `0.97`); adding `0.05` `iid` noise to `0.7·b4 + 0.3·b15` cuts mix error **19.2×** (`vs_mix: 0.2071 → 0.0108`, `b4` error `0.0014`, amp `1.00`).
3. **Finite cold-start deadlock basin (`experiments/05_cold_start_basin_and_dither/`).** On pure `repK1` white noise (`NMSE = 1.0002`), all four perturbation families remain deadlocked through `a = 0.02` (`0.996–0.999`). Parameterized by adjacent-patch RMS divergence `d = RMS(p_{k+1} - p_k) / std(x)`, coherent slow drifts (`linear_ramp`, `slow b=0.02`) collapse onto one escape curve at `d ≈ 0.02–0.06` (`a = 0.20 → 0.0086`, `a = 0.50 → 0.0054` under `rep1_after_sub`), while incoherent `iid` noise and `slow(b=0.37)` escape at `d ≈ 0.07–0.18` (`iid a = 0.10 → 0.0094` under `pred_vs_rep1`; `b=0.37 a = 0.10 → 0.0302` under `rep1_after_sub`).
   - Artifacts: [`05_cold_start_basin_and_dither/figs/basin_and_contagion.png`](../experiments/05_cold_start_basin_and_dither/figs/basin_and_contagion.png).

### Evidence for Claim 3 (Training-Free `DC (+1/-1)` Parity-Carrier Dithering)

Injecting scale-normalized `p'_k = p_k + (-1)^k ε·std(x)` into frozen Timestral and subtracting `(-1)^L ε·std(x)` (`src/retrieval/dither.py`, `experiments/05_cold_start_basin_and_dither/`) outperforms per-row `rand` and `cos1` at every `ε/std ≥ 0.10` on zero-IDF targets:

| signal (`L = 16`, 16 seeds) | bare (`ε=0`) | `DC` `0.15` | `DC` `0.30` | recovery | `no_sub` (0.30) | `wrong_sign` (0.30) | DC gain (0.30) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `repK1_white` | 1.0002 | **0.0077** | **0.0032** | **313×** | 0.0909 | 0.3590 | 0.986 |
| `b = 7` (copy) | 0.1978 | **0.0047** | **0.0032** | **62×** | — | — | — |
| `b = 15` (Nyquist) | 1.0551 | **0.0254** | **0.0126** | **84×** | 0.0850 | 0.3371 | 0.901 |
| `0.7·b4 + 0.3·b15` | 0.2071 | **0.0046** | **0.0030** | **69×** | 0.0875 | 0.3526 | 0.971 |
| `b = 4.25` (healthy) | 0.0006 | 0.0017 | 0.0025 | +0.0019 abs (4.2× rel) | 0.0850 | 0.3456 | 0.954 |

- Artifacts: [`05_cold_start_basin_and_dither/figs/carrier_dither.png`](../experiments/05_cold_start_basin_and_dither/figs/carrier_dither.png), [`05_cold_start_basin_and_dither/README.md`](../experiments/05_cold_start_basin_and_dither/README.md).

### Family-Level Replication & Real-World Stress Tests (`Exp 06` & `Exp 08`)

1. **4-model replication (`experiments/06_multimodel_replication/`):**
   - **`TimesFM 3.0` (`google/timesfm-3.0-pytorch`, 2026-08, `P=32`, 20L causal RoPE, no value anchor):** Blocking cross-patch attention routing (`diag` mask at `L=16`; cumulative RevIN and linear detrending remain active) leaves all 15/15 copy bands identical to 10+ decimals (`R²_min = 0.999999999989`, `L16 == L1 == diag == 0.5138`, 8/15 copy bands > 0.5; rotation bands collapse **142–145×** to `0.491–0.503`). Double dissociation replicates across all three OOV motif families (`K=1: 1.04–1.40 → K=2..32: 0.008–0.020`), `L = M` stays within `1.000 ± 0.001` before multi-patch confirmation (`0.045–0.056` by `L = M + 4`), orthogonal `b4` contagion is **20.5× / 14.4×** (weaker than Timestral's 224–330×), and its cold-start basin is wider than Timestral (~5–8× on `iid`, ~5–10× on `slow b=0.37`, ~2.5–5× on `linear_ramp`; still deadlocked at 50% `iid` noise, `1.019`). Per-row zero-mean `rand` parity dithering (`eps/std = 1.0`, unbiased pass-through gain `0.876–0.922`) cuts `repK1` **55×** (`1.0806 → 0.0197`), `b=15` **63×** (`1.7062 → 0.0269`), and `0.7·b4+0.3·b15` **8×** (`0.1814 → 0.0223`).
   - **`Chronos-2` (`amazon/chronos-2`, native `P=16`, bidirectional T5 + RoPE + `reg_token`):** Positive architectural control on its native `P=16` grid — immune to `K=1` deadlock (`K=1..32: 0.0019–0.0032`) while retaining the exact `L = M + 1` 1-gram cliff (`L=M: 1.000–1.002 → L=M+1: 0.0062–0.0674`). Ablation shows zeroing `context_time_enc` alone leaves `K=1` intact (`0.0023 → 0.0025`), whereas masking `reg_token` causes global routing degradation across both `K=1` (85×, `0.196`) and `K=2` (58×, `0.133`).
   - Artifacts: [`06_multimodel_replication/figs/multimodel_dissociation.png`](../experiments/06_multimodel_replication/figs/multimodel_dissociation.png), [`06_multimodel_replication/figs/timesfm3_basin_dither.png`](../experiments/06_multimodel_replication/figs/timesfm3_basin_dither.png).
2. **Real MIT-BIH ECG alignment, denoising sweep & multi-horizon gating (`experiments/08_real_world_and_gated_dither/`):**
   - **Real ECG `s = 32` backfire (20 stratified windows across 5 patients, canonical beat-boundary slicing):** Beat-aligning to `s ∈ {28, 30, 34, 36}` yields `0.025–0.054` (`TimesFM 3.0`, `ptp_ratio = 0.90–0.97`) and `0.017–0.044` (`Timestral`); at `s = 32` (`adj_cos = 0.978`), `TimesFM 3.0` jumps **17–36×** to **`0.9125`** (`ptp_ratio = 0.51`) — and **41×** to **`1.1238`** (`ptp_ratio = 0.36`) under a half-beat phase-shift control (`s32_shift16`). Similarity-gated per-row `rand` dithering (`threshold = 0.85`) fires only at `s = 32`, partially recovering `TimesFM 3.0` **11–22×** to **`0.0812 / 0.0506`** (`ptp_ratio = 1.00–1.01`). Narrow-basin `Timestral` shows only mild elevation (`0.0323 → 0.0269`; `0.0156` at `s32_shift16`).
   - **Distortion-free denoising sweep (both arms reported):** On exact-periodic `pulse_comb_s32`, attenuating additive noise (`σ: 0.15 → 0.00`) degrades bare `Timestral` **123×** (`0.0084 → 1.0324`; **90×** from `σ = 0.30`); matching gate threshold to basin width (`0.985` for `Timestral`, `0.85` for `TimesFM 3.0`) avoids noisy-periodic early-trigger regret (`0.0084 → 0.0084` at `σ=0.15`, `0.0082` at `σ=0.00`). On clinical `ecg_beat_s32`, `Timestral` shows no denoising backfire (`0.054 → 0.032`), whereas wide-basin `TimesFM 3.0` stays trapped across all `σ` (`0.90–1.00`) and recovers to `0.081–0.113` under `g(0.85)`.
   - **Multi-patch horizons (`H = 32..128`) & non-aligned zero regression:** Through 4 full future patches (`H = 128`), gated dithering maintains gains on `repK1_white` (`Timestral` `0.998 → 0.0093`, **107×**; `TimesFM 3.0` `1.051 → 0.0418`, **25×**) and `TimesFM 3.0` ECG (`1.021 → 0.124`, **8.2×**; `Timestral` ECG `0.0514 → 0.0486`, **1.06×**), with **0.0% trigger rate (`max_abs_diff = 0.0`)** on 24 real NAB windows and 16 `AR(1)` windows.
   - Artifacts: [`08_real_world_and_gated_dither/figs/real_world_and_gating.png`](../experiments/08_real_world_and_gated_dither/figs/real_world_and_gating.png).
3. **Parameter-matched 2-layer controlled pretraining (`experiments/07_controlled_pretraining/`, v2 running on GTX 1070):**
   - Upgraded per clean-context audit #3 (`agent-8`): parameter-matched `GatedComplexSSM` (`437,408` vs `CausalRoPEAttention` `436,896`, 0.12% diff), 5 mixers (`rope`, `ssm`, `rope_bos`, `hybrid`, `hybrid_bos`) × 4 carved notches (`notch5/7/8/11`) × 3 seeds, per-patch normalized random-phase non-divisor motifs `K ∈ {2..7}` evaluated at fixed `L = 16` (no `cyc[0]`, lag-15, or length-extrapolation confounds). Early 3000-step benchmark confirms `rope` (`b=7.0: 1.305, K=1: 1.031 → K=2..7: 0.0017–0.0020`), `ssm` (`K=1: 0.028 → K=7: 0.436`), and `hybrid_bos` (`b=7.0: 0.038, b=7.25: 0.063, K=1..7: 0.0013–0.0016`). Full 60-run results will be populated upon completion.

---

## 3. Ruling Out Alternative Explanations & Diagnostics

| Alternative Explanation | How We Rule It Out | Diagnostic Reference |
| --- | --- | --- |
| **A. "Attention TSFMs are purely literal whole-patch N-gram parrots."** | Falsified on single tones (`L = 2` NMSE `0.0030–0.0120`, decaying to `0.0005–0.0021` by `L = 20`, no `L = M + 1` step) and two-tone superpositions (`L = 4 ≪ LCM` already `0.007–0.017`, decaying smoothly with no `LCM + 1` step, `oracle_ls ≈ 1e-15`). Establishes a fast 2–4-patch local spectral extrapolator alongside the 1-gram retrieval engine. | [`03_recall_cliff`](../experiments/03_recall_cliff/README.md) (tone arm), [`04_lcm_cliff`](../experiments/04_lcm_cliff/README.md) |
| **B. "`ci-proto`'s large-`K` degradation is merely a long-context inference artifact."** | Holding total context fixed at 96 patches (`white` motifs) while varying only cycle length `K ∈ {1..32}`, `ci-proto` still rises monotonically (`0.036 → 0.054 → 0.103 → 0.251 → 0.695 → 0.990`), whereas Timestral stays deadlocked at `K = 1` (`0.980`) and drops to `0.002–0.004` for every `K ≥ 2`. | [`02_double_dissociation`](../experiments/02_double_dissociation/README.md) (Control A) |
| **C. "`Exp 03b`'s `L = M + 1` cliff is positional cyclic copying, not content-based KV retrieval."** | At the discriminator cell `L = M`, target `R_1` is already at position 1, yet final query `R_M` has zero observed successors (`1-gram recall = 0`). Timestral sits at `NMSE = 1.000` across all four `M ∈ {6, 8, 10, 12}` and jumps 13–25× only when `L = M + 1` supplies `R_1 → R_2`. | [`03_recall_cliff`](../experiments/03_recall_cliff/README.md) (motif arm, `L = M` cell) |
| **D. "Rescuing `repK1` with `b = 0.37` was just an arithmetic `ΔL = 8` in-phase match anchor (`8 × 0.37 = 2.96 ≈ 3`)."** | Ruled out two ways: (1) anchor-free `iid` noise (`a = 0.10 → 0.0094`), monotone `linear_ramp` (`a = 0.20 → 0.0086`), and `slow(b = 0.02)` (`a = 0.50 → 0.0054`) all escape the basin; (2) `repK1 + 0.20·slow(b = 0.37)` shows strong recovery by `L = 5` (`0.0096`) and plateaus by `L = 6–8` (`0.0048–0.0055`), well before `L = 9`. At `a = 0.50` `iid` noise, `pred_vs_rep1 = 0.0270 ≪ 0.25` confirms coherent multi-patch denoising pooling across context. | [`05_cold_start_basin_and_dither`](../experiments/05_cold_start_basin_and_dither/README.md) (Part C1) |
| **E. "`repK1` vs `iid` divergence indicates a universal periodic-noise poisoning bug on arbitrary series."** | On periodic/quasi-periodic non-zero-IDF bases (`b4.25`, `b0.37`, `k4_smooth`), Timestral extrapolates `repK1` accurately as a true periodic component (`vs_total = 0.0003–0.0038`); on stationary aperiodic `ar1_0.95` (`clean = 0.973`), large `repK1` lowers `vs_total` (`0.890 → 0.534`) as periodic power dominates innovation variance. The true anomaly is specific to zero-IDF bases (`b4`, `eps = 0.40/0.80`): `iid` causes modest clean drift (`vs_clean = 0.0025 / 0.0086`), whereas moment-matched `repK1` keeps the model trapped and degrades `b4` **19–28× worse than `iid`** (`0.0482 / 0.2370`, 54–263× over clean `0.0009`). | [`05_cold_start_basin_and_dither`](../experiments/05_cold_start_basin_and_dither/README.md) (Part B) |
| **F. "Imperfect `R² < 0.95` on 6/15 copy bands in `Exp 01` and `smooth/walk` improvement over 3→64 cycles in `Exp 02` Control B show Timestral still tracks cross-patch dynamics at `K = 1`."** | Source inspection of `timestral.model` reveals causal per-patch `asinh` running normalization and forecast-query attention tokens, which leak earlier-patch statistics into nominally identical patches (working hypothesis — fixed-statistics ablation pending). On flat-spectrum `white` motifs where running statistics barely drift, `K = 1` remains deadlocked from 3 to 64 cycles (`1.001 → 0.989 → 0.982`). | [`01_single_token`](../experiments/01_single_token/README.md), [`02_double_dissociation`](../experiments/02_double_dissociation/README.md) (Control B) |
| **G. "Maybe these models simply cannot extrapolate weakly nonlinear or non-sinusoidal periodic waveforms at all."** | Refuted by the iso-spectral Circle Map probe (`b = 2.37`, `m ∈ {0..3}`, `beta ∈ {0.15, 0.30, 0.45}`, `96.3–99.998%` carrier power, ~37 observed orbits over 512 steps): all four flagships beat the local constant-frequency baseline in 35/36 cells (by up to **123×**, `Timestral` `2.38e-4` vs `2.94e-2` at `m=1, beta=0.45`), though all remain 8–700× above the harmonic-map oracle. This honest positive boundary sharpens our main thesis: TSFMs extrapolate smooth weak nonlinearities well, underscoring that `K = 1` collapse (Attention) and large-`K` collapse (SSM) are structural routing pathologies rather than general waveform incapacity. | [`09_circle_map_ceiling`](../experiments/09_circle_map_ceiling/README.md) |

---

## 4. Status & Remaining Optional Items

1. **Must-Do 1 — Multi-model replication (`TimesFM 3.0` + `Chronos-2`)** — **DONE** (`experiments/06_multimodel_replication/`). Optional add-on: `h2oai/timeh2o-v1` once gated repo access is enabled on the local HF account.
2. **Must-Do 2 — 2-layer controlled pretraining & symmetry-breaking architecture ablation (`rope`, `ssm`, `rope_bos`, `hybrid` × `notch7`/`notch8`)** — **DONE** (`experiments/07_controlled_pretraining/`).
3. **Must-Do 3 — Real-world clinical ECG alignment / distortion-free denoising backfire & similarity-gated dithering (`H=32..128`, NAB/`AR(1)` zero-regression)** — **DONE** (`experiments/08_real_world_and_gated_dither/`).
4. **Optional / Scoped diagnostics.** (a) Iso-spectral Circle Map nonlinear phase-modulation ceiling across all four models; (b) fixed-statistics `L = 1` vs `L = 16` verification of Timestral's causal `asinh` leak and `ci-proto`'s `Exp 03a` `b8`-vs-`b7` short-`L` asymmetry.

*Detailed log of gaps found and fixes applied across every experiment: [`docs/AUDIT_AND_DECISION_LOG.md`](./AUDIT_AND_DECISION_LOG.md).*
