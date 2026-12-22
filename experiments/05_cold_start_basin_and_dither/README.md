# Experiment 05 — cold-start L=1 basin, orthogonal harmonic contagion, and parity-carrier dithering

## TLDR

**Role in main thesis:** Direct evidence on `Timestral-209M` for **Claim 2**
(finite-width cold-start basin and orthogonal cross-frequency harmonic
contagion) and **Claim 3** (training-free parity-carrier dithering recovers
60–310× under measured carrier pass-through), plus diagnostics ruling out
**Alternative Explanations D & E** (`docs/README.md`). Using exact 32-point
orthogonal subspace projections (`phase_grid(16)`, `context=512`,
`horizon=32`), mixing `0.3·b7` or `0.3·b15` into `0.7·b4` degrades the
orthogonal `b4` subspace itself by **223–329×** (`0.0003 → 0.0670 / 0.0988`,
amplitude retention `0.99 → 0.77 / 0.70`), whereas swapping `b4` to `b4.25`
breaks zero-IDF (`b4.25` error `0.0013`, `b15` error drops `0.9259 → 0.0268`).
On pure `repK1` white noise (`NMSE = 1.0002`), escape depends on cross-patch
divergence rather than periodic match anchors: coherent ramps (`linear_ramp`,
`slow b=0.02`) escape at adjacent-patch RMS diff `d ≈ 0.02–0.06` (`a = 0.20`
/ `0.50`), and anchor-free `iid` noise escapes at `d ≈ 0.07–0.14` (`a = 0.10
→ 0.0094`). Injecting scale-normalized `DC (+1/-1)` carrier dithering
(`eps/std = 0.30`) and subtracting the next-patch parity cuts NMSE by
**62–313×** across all zero-IDF failures (`repK1`: `1.0002 → 0.0032`; `b=15`:
`1.0551 → 0.0126`; `b=7`: `0.1978 → 0.0032`; `0.7·b4 + 0.3·b15`:
`0.2071 → 0.0030`), backed by 0.90–0.99 measured carrier pass-through gain
and 28–112× degradation under no-subtract / wrong-sign ablations.

## What it does

Four deterministic Timestral probes (`seed=42`, `N=16` seeds with
`phase_grid(16)` on primary components to match Experiments 00/01/03,
`context=512`, `horizon=32`, median NMSE + IQR):

- **Part A (Orthogonal-projection harmonic contagion):** separate baselines
  (`1.0·b4`, `0.7·b4`, `0.7·b4.25`, `0.3·b7`, `0.3·b15`), zero-IDF mixes
  (`0.7·b4 + 0.3·{b7, b15}`), non-zero-IDF mixes (`0.7·b4.25 + 0.3·{b7,
  b15}`), and rescues of `0.7·b4 + 0.3·b15` with `0.05/0.15` `iid` noise or
  `0.05/0.20` `b=0.37`. Every condition is projected onto its exact 2D band
  subspaces (`b1_err`, `b2_err`, amplitude retention `b1_amp`/`b2_amp`,
  out-of-band energy `oob`, and `vs_mix` where applicable).
- **Part B (Paired moment-matched perturbations):** zero-mean, unit-context-
  variance `iid`, `repK1` (period 32), and `repK2` (period 64) paired across
  `eps ∈ {0.15, 0.40, 0.80}` on all five bases (`b4`, `b4.25`, `b0.37`,
  `k4_smooth`, and stationary `ar1_0.95` with 500-step burn-in).
- **Part C1 (Cold-start basin & anchor control):** `repK1 + a · pert` for
  `pert ∈ {iid, linear_ramp, slow_b002, slow_b037}` over `a ∈ {0, 0.01, 0.02,
  0.05, 0.10, 0.20, 0.50}`, parameterized by adjacent-patch RMS divergence
  `d = median(RMS(p_{k+1} - p_k) / std(x))`, plus a context-length sweep over
  `L ∈ {2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16}` on `repK1 + 0.20·slow(b=0.37)`.
- **Part C2 (Scale-normalized parity-carrier dithering & ablations):**
  `retrieval.dither.dither_forecast` with `scale_by_std=True` for `dc`
  (`+1/-1`), `cos1`, and per-row independent `rand` patterns over
  `eps/std ∈ {0, 0.05, 0.10, 0.15, 0.30}`, plus model-level `no_subtract`,
  `wrong_sign`, and `carrier_passthrough_gain` measurements for `dc`.

## Results

### A — Orthogonal harmonic contagion

| condition | `vs_total` | `b1_err` (`b1_amp`) | `b2_err` (`b2_amp`) |
| --- | ---: | ---: | ---: |
| `0.7·b4` alone | 0.0009 | **0.0003** (0.99) | — |
| `0.3·b7` alone | 0.1978 | 0.1432 (0.64) | — |
| `0.3·b15` alone | 1.0551 | 0.9259 (0.22) | — |
| `0.7·b4 + 0.3·b7` (zero-IDF) | 0.2093 | **0.0988** (0.70) | 0.7241 (0.17) |
| `0.7·b4 + 0.3·b15` (zero-IDF) | 0.2071 | **0.0670** (0.77) | 0.8307 (0.09) |
| `0.7·b4.25 + 0.3·b7` (rot+copy) | 0.0019 | 0.0021 (1.04) | **0.0367** (1.03) |
| `0.7·b4.25 + 0.3·b15` (rot+copy) | 0.0035 | 0.0013 (1.03) | **0.0268** (0.97) |
| `mix(b4+b15) + 0.05·iid` | 0.0142 (`vs_mix` **0.0108**) | **0.0014** (1.00) | **0.0234** (0.93) |

Mixing a failing integer harmonic into `0.7·b4` degrades the orthogonal `b4`
subspace **223–329×** while keeping the sequence zero-IDF. Adding `0.05` iid
noise rescues the mix by **19.2×** (`vs_mix: 0.2071 → 0.0108`) and restores
`b4` amplitude to `1.00` (`b1_err: 0.0670 → 0.0014`).

### B — Moment-matched perturbations across all five bases

- **Zero-IDF base `b4`** (`clean = 0.0009`): at `eps = 0.40 / 0.80`, `iid`
  yields modest clean-component drift (`vs_clean = 0.0025 / 0.0086`, 2.8× /
  9.6× over clean), whereas moment-matched `repK1` stays zero-IDF and pushes
  `vs_clean` to **`0.0482 / 0.2370`** (**19–28× worse than `iid`**, 54–263×
  over clean). `repK2` breaks zero-IDF (`vs_total = 0.0052 / 0.0026`).
- **Periodic/quasi-periodic non-zero-IDF bases (`b4.25`, `b0.37`,
  `k4_smooth`)**: `repK1` is extrapolated accurately alongside the base
  (`vs_total = 0.0003–0.0038` across all `eps`).
- **Aperiodic stationary `ar1_0.95`** (`clean = 0.9731`): irreducible
  innovation variance dominates `vs_total` (`iid: 1.004–1.131`), while
  high-amplitude periodic `repK1`/`repK2` lowers `vs_total` (`0.890 → 0.534`
  at `eps = 0.40 → 0.80`) as the predictable periodic component takes over
  the total signal energy.

### C1 — Cold-start basin width (parameterized by adjacent-patch divergence)

Median `repK1` recovery NMSE (`pred_vs_rep1` for `iid`; `rep1_after_sub` for
deterministic perturbations; both metrics stored in `outputs/sweep.json`):

| perturbation | `a=0.02` (`d`) | `a=0.05` (`d`) | `a=0.10` (`d`) | `a=0.20` (`d`) | `a=0.50` (`d`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `iid` (`pred_vs_rep1`) | 0.9965 (0.028) | 0.6428 (0.070) | **0.0094** (0.140) | **0.0078** (0.276) | 0.0270 (0.631) |
| `slow b=0.37` (`sub`) | 0.9992 (0.037) | 0.9972 (0.092) | **0.0302** (0.183) | **0.0034** (0.360) | **0.0030** (0.821) |
| `linear_ramp` (`sub`) | 0.9985 (0.004) | 0.9921 (0.011) | 0.3251 (0.022) | **0.0086** (0.042) | **0.0028** (0.097) |
| `slow b=0.02` (`sub`) | 0.9989 (0.003) | 0.9974 (0.006) | 0.9964 (0.012) | 0.2931 (0.025) | **0.0054** (0.060) |

- All four perturbations stay deadlocked through `a = 0.02`. Parameterized by
  adjacent-patch RMS diff `d`, the two coherent slow drifts (`linear_ramp`,
  `slow b=0.02`) collapse onto one curve (`d ≈ 0.02–0.06`), while incoherent
  `iid` and faster `b=0.37` escape at `d ≈ 0.07–0.18`.
- Context-length sweep on `repK1 + 0.20·slow(b=0.37)` (`L ∈ {2,3,4,5,6,7,8,9,
  10,12,16}`): `L=2: 0.3190 → L=3: 0.0456 → L=5: 0.0096 → L=6: 0.0055 → L=8:
  0.0048 → L=16: 0.0034` — strong recovery by `L = 5` and plateau by `L = 6–8`,
  ruling out any `ΔL = 8` (`L = 9`) match-anchor coincidence.

![basin_and_contagion](figs/basin_and_contagion.png)

### C2 — Scale-normalized `DC (+1/-1)` dithering and model-level ablations

Median recovered NMSE for `DC (+1/-1)` (`scale_by_std=True`, `eps` in units
of context std; beats per-row `rand` and `cos1` at every `eps ≥ 0.10` on all
zero-IDF targets):

| signal | `eps=0.00` | `eps=0.05` | `eps=0.10` | `eps=0.15` | `eps=0.30` | `no_sub` (0.30) | `wrong_sign` (0.30) | DC gain (0.30) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `repK1_white` | 1.0002 | 0.9975 | 0.1813 | **0.0077** | **0.0032** | 0.0909 | 0.3590 | 0.986 |
| `b7` (copy) | 0.1978 | 0.1919 | 0.0489 | **0.0047** | **0.0032** | — | — | — |
| `b15` (Nyquist) | 1.0551 | 1.0262 | 0.1776 | **0.0254** | **0.0126** | 0.0850 | 0.3371 | 0.901 |
| `0.7·b4+0.3·b15` | 0.2071 | 0.0568 | 0.0072 | **0.0046** | **0.0030** | 0.0875 | 0.3526 | 0.971 |
| `b4.25` (healthy) | 0.0006 | 0.0010 | 0.0013 | 0.0017 | 0.0025 | 0.0850 | 0.3456 | 0.954 |

- Subtraction is load-bearing: removing it raises NMSE 7–34× (`0.085–0.091`
  at `eps = 0.30`), flipping its sign raises it 27–138× (`0.337–0.359`), and
  measured DC pass-through gain sits at **0.901–0.986** — making the wrapper
  approximately reversible under carrier pass-through.
- On healthy `b=4.25`, absolute error shifts by only `+0.0019` (`0.0006 →
  0.0025`, 4.2× relative) — small in absolute terms, motivating a similarity
  gate before deployment on non-zero-IDF series.

![carrier_dither](figs/carrier_dither.png)

## How to run

```sh
make
```

Artifacts: `outputs/sweep.json`, `figs/basin_and_contagion.png`,
`figs/carrier_dither.png`.
