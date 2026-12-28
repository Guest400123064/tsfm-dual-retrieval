# Experiment 09 — near-iso-spectral circle-map phase-modulation probe

## TLDR

On a carrier-dominant circle map (`96.3–99.998%` of power on carrier), the four
patched TSFMs beat local constant-frequency extrapolation in **35/36** model
cells by **1.309–123×**, but none matches the harmonic-map oracle. This is a
positive capability boundary: smooth multi-harmonic extrapolation can explain
the result, so it does **not** show that the models identify the latent
nonlinear phase map. `Timestral-209M` and `TimesFM 3.0` stay near their `m=0`
floor; `Chronos-2` stays at its `~7e-4` carrier floor and is the one exception
on the weakest modulation (`m=3, beta=0.15`).

## What it does

Tests whether nonlinear phase modulation defeats local constant-frequency
extrapolation while carrier power stays concentrated. Beating that baseline
does not distinguish latent phase-map inference from harmonic extrapolation.

- **Generator** (`scripts/sweep.py`): constant-envelope oscillator sampled
  each step (companion `tsfm-freq-bias` form),
  `theta(t+1) = theta(t) + omega + gamma * sum_{j=1..m} sin(j*theta(t)+phi_j)`,
  `x(t) = cos(theta(t))`, `omega = 2*pi*b/32`, `b = 2.37` cycles/patch
  (incommensurate; no patch repeats over `L = 16`), fixed harmonic phases
  (`map_seed = 2028`), and `gamma = (beta/3)*omega*sqrt(2/m)`. The `1/3`
  scale keeps every map strictly advancing and orientation-preserving on the
  requested `beta` grid; literal `gamma = beta*sqrt(2/m)` locks for
  `beta >= 0.30`. `m = 0` is bit-identical across `beta`.
- **Data:** `16` phases per cell, `context = 512`, `horizon = 32`, float64
  phase integration, context RMS `sqrt(0.5)`.
- **Controls:** `harmonic_oracle` (fits the `m`-harmonic phase map from
  unwrapped `arccos(x)` phase), `local_const_freq` (last-two-patch linear
  phase), `global_linear_phase` (full-context linear phase), and
  `global_const_freq` (carrier-only least squares).
- **Spectral check:** Hann-windowed `16,384`-sample FFT, carrier power within
  `+/-4` bins of the realized peak.

## Results

### Spectral concentration and map validity

| `m` | carrier % (`beta=0.15 / 0.30 / 0.45`) | min advance | min derivative |
| ---: | ---: | ---: | ---: |
| 0 | 99.998 / 99.998 / 99.998 | 0.4653 | 1.0000 |
| 1 | 99.593 / 98.374 / 96.341 | 0.3666 | 0.9013 |
| 2 | 99.792 / 99.217 / 98.320 | 0.3726 | 0.8199 |
| 3 | 99.853 / 99.464 / 98.893 | 0.3849 | 0.6991 |

Map extrema occur at `beta = 0.45`; off-carrier power is `0.002–3.66%`.

### Median NMSE (16 rows; lower is better)

| `m` | `beta` | harmonic oracle | local const-freq | global carrier LS | Timestral | TimesFM 3.0 | Chronos-2 | ci-proto |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.15 | 1.51e-08 | 3.67e-08 | 4.31e-16 | 0.000149 | 9.36e-05 | 0.000711 | 0.000302 |
| 0 | 0.30 | 1.51e-08 | 3.67e-08 | 4.31e-16 | 0.000149 | 9.36e-05 | 0.000711 | 0.000302 |
| 0 | 0.45 | 1.51e-08 | 3.67e-08 | 4.31e-16 | 0.000149 | 9.36e-05 | 0.000711 | 0.000302 |
| 1 | 0.15 | 1.53e-06 | 0.00290 | 0.0920 | 9.17e-05 | 0.000120 | 0.00122 | 0.000395 |
| 1 | 0.30 | 4.16e-06 | 0.0130 | 1.17 | 0.000245 | 0.000469 | 0.00124 | 0.000611 |
| 1 | 0.45 | 2.90e-05 | 0.0294 | 1.35 | 0.000238 | 0.000323 | 0.00150 | 0.000395 |
| 2 | 0.15 | 8.28e-08 | 0.00166 | 0.0799 | 9.21e-05 | 0.000140 | 0.00127 | 0.000394 |
| 2 | 0.30 | 1.65e-06 | 0.00650 | 1.04 | 0.000215 | 0.000415 | 0.00142 | 0.000940 |
| 2 | 0.45 | 6.53e-06 | 0.0144 | 1.56 | 0.000326 | 0.000391 | 0.00192 | 0.00117 |
| 3 | 0.15 | 3.10e-08 | 0.00119 | 0.0694 | 0.000105 | 0.000154 | 0.00128 | 0.000351 |
| 3 | 0.30 | 6.15e-07 | 0.00450 | 0.898 | 0.000184 | 0.000426 | 0.00158 | 0.000969 |
| 3 | 0.45 | 2.50e-06 | 0.00900 | 1.64 | 0.000363 | 0.000947 | 0.00170 | 0.00111 |

`global_linear_phase` matches local const-freq (`2.86e-3–2.94e-2` for `m>0`);
fixed-carrier LS fails because nonlinearity shifts realized frequency from
`2.369` to `2.316–2.328` cycles/patch.

- Oracle NMSE `<=2.9e-5` confirms identifiability from context.
- All models beat local const-freq in 35/36 `(m>0, model, cell)` cases (up to
  `123x`, Timestral `m=1, beta=0.45`); the exception is Chronos-2 at `m=3,
  beta=0.15` (`0.93x`), where modulation is below its `m=0` floor.
- Still none matches the oracle: best models are `8–60x` above it at `m=1,
  beta=0.45` and `50–700x` above at `m=2..3, beta=0.45`. Errors generally grow
  with `m` and `beta`; Timestral/TimesFM 3.0 lead, Chronos-2 trails.

![Near-iso-spectral circle map capability probe](figs/circle_map_ceiling.png)

## How to run

```sh
make        # runs scripts/sweep.py then scripts/plot.py
make clean  # removes outputs/ and figs/
```

Parameters live at the top of `scripts/sweep.py` (`CARRIER = 2.37`,
`M_GRID = (0,1,2,3)`, `BETA_GRID = (0.15,0.30,0.45)`, `N_ROWS = 16`,
`SEED = 2027`, `MAP_SEED = 2028`). Model forecasts checkpoint per cell under
`outputs/cells/` via `retrieval.checkpoint.cached_array`. Artifacts:
`outputs/sweep.json`, `figs/circle_map_ceiling.png`.
