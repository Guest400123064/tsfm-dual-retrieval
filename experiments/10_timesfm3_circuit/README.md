## TLDR

Per-position forecasting shows an exact bare `K=1` fixed point and a gradual anti-phase recovery, consistent with a charge-like output transient. A descriptive geometry atlas finds a candidate shared trajectory that retains `A`-specific information under anti-phase, but zero/random controls prevent a unique mechanism claim. Causal tracing localizes the final readout to `L18H0` at the last context token, not reactivation of content-addressed induction.

## What it does

The score definitions follow [Olsson et al.'s induction-head analysis](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/); causal validation follows the ablation/patching evidence ladder used in [Interpretability in the Wild](https://arxiv.org/abs/2211.00593).

- Discovery uses NLP-style repeated random cycles (`K=4`, `L=16`) whose base and successor-swapped forecasts are both accurate. All 320 sequence-attention heads receive a zero-output ablation on eight seeds.
- Two frozen sets are kept distinct: the top eight heads by causal copy effect, and the top eight by NLP-style input successor attention. Eight layer-matched random noncandidate heads provide controls; successor-attention heads are never silently relabeled as causal-copy heads.
- Sixteen held-out seeds test cumulative ablation and bidirectional head-output patching. The initial patches mix the final input token and two forecast queries. A follow-up separates those regions, scans `L1H7` over every input position, and patches the last-context residual layer by layer. Source inspection confirms that `H=32` stitching reads the last context token, not forecast queries.
- A non-periodic two-support `A→B/A→Q` battery is a held-out transfer control, never a selection set. If its behavior is not solved, periodic successor copying is not promoted to content-addressed induction.
- The frozen head sets are then tested on `repK1` with bare, anti-phase, and zero prefixes. Prefix↔bare patching tests whether the rescue is mediated by the same heads.
- `K=1` successor attention is not used for discovery: every historical successor is identical there. Attention entropy and previous/first-token mass are diagnostics only.
- A final-head screening reads the next-`A` forecast at every context token for bare, anti-phase, and zero-prefix `repK1`. Positions are aligned by the number of observed `A` patches, and the final readout is checked against the official forecast.
- A geometry atlas repeats 16 held-out white-noise `A` patches under bare, anti-phase, zero, and independent random prefixes. It traces residual, pre-RoPE Q/K/V, and post-RoPE Q/K at every layer and aligned `A` position. Metrics cover RMS, position variation, cross-`A` shared states/steps, step size/coherence, and effective rank. Layer-time heatmaps retain the full 20-layer × 16-position grid instead of averaging over time.

“Same circuit” requires held-out retrieval effects, selective disruption of prefix rescue, and bidirectional transfer exceeding controls. Otherwise the result is narrowed to behavioral routing recovery or another mechanism.

## Results

- Held-out cycle NMSE is `0.0099/0.0097` (base/swap). Ablating `L1H7` gives `0.0579/0.0486`; ablating `L18H0` gives `0.8603/0.8437`. `L18H0` patching reaches `1.7399/1.7199`, close to direct cross-forecast error `1.9248/1.9201`; `L1H7` patching stays at `0.0105/0.0103`, so the successor head alone is not sufficient.
- The non-periodic battery remains unsolved (`0.6017/0.6657`). This blocks a content-addressed induction claim for TimesFM 3.0.
- On `repK1`, bare/anti-phase/zero NMSE is `1.0423/0.0120/0.6117`. Ablating `L18H0` under anti-phase gives `0.7345`; `L1H7` gives `0.0517`, while the eight-head successor set gives `0.0918` versus `0.1485` for controls—no selective successor-set necessity.
- `L18H0` prefix→bare patching partially rescues to `0.6616`; bare→prefix removes rescue (`1.0135`). `L1H7` gives `1.0612/0.0125`, no corresponding transfer.
- Forecast-query interventions are identity operations up to floating-point error. Last-context patching exactly reproduces the `L18H0` suffix effects; last-context ablation raises base/swap NMSE to `0.9323/0.9150` and anti-phase NMSE to `1.1904`. The original forecast-query attention was therefore not output-causal.
- At the causal last-context query, bare→anti-phase sharpens `L18H0` previous-token attention from `0.1312` to `0.4084` and lowers entropy from `2.6168` to `1.3909`. The supported claim is **shared previous-token readout engagement**, with only partial prefix→bare sufficiency.
- `L1H7` is not position-localized: every single-input-site ablation stays within `0.0094–0.0122` NMSE and every patch within `0.0097–0.0105`, despite the full-head ablation reaching `0.0579/0.0486`. This supports distributed upstream successor processing, not a classical local induction pathway.
- Last-context full-residual patches transfer increasingly across depth: prefix→bare / bare→prefix NMSE is `0.1498/0.8730` at layer 3, `0.0638/1.5109` at layer 10, and exactly the clean targets `0.0120/1.0423` at layer 19. Full-vector patches can be out of distribution, so this localizes transferable prefix information rather than proving a sufficient circuit.
- Bare next-`A` error is constant across every position (within-seed range `≤1.1e-6`). Anti-phase medians move from `1.0605/0.9674` at `A1/A2` to `0.2401/0.0324` at `A3/A4`, then stabilize near `0.012`; all 16 seeds cross NMSE `<0.05` by `A3–A5`. This supports a gradual, charge-like output transient, not yet a specific internal state variable.
- Zero prefix recovers transiently (`0.0470/0.0152/0.0147` at `A2/A3/A4`) before rising to `0.6117` at `A16`. Full-position readouts match independently truncated forecasts within `2.8e-5` maximum absolute error, excluding full-context preprocessing leakage as an explanation of the curves.
- Geometry final NMSE is `1.0423/0.0120/0.6117/0.0681` for bare/anti-phase/zero/random. Bare residual and pre-RoPE Q/K/V have maximum position deviation `≤2.4e-12`; post-RoPE Q/K variation primarily reflects position rotation, not a content trajectory.
- Every prefix creates residual trajectories: maximum layer-mean shared-step fractions are `0.506/0.655/0.633` for anti-phase/zero/random (independent-direction baseline `1/16 = 0.0625`). Shared trajectory alone therefore does not explain rescue.
- At layer 18, anti-phase residual effective rank rises `2.53 → 10.55` by `A5` and stays near `10.5`, versus `1.09/1.12` at `A16` for zero/random. This is a candidate common update retaining `A`-specific degrees of freedom. However, random also rescues, and bare layer-19 rank is high (`10.08`) despite failure. RMS stabilizes rather than charging monotonically. None of these descriptive statistics identifies a charge, counter, or copy manifold.

## How to run

```bash
make
make clean  # remove generated results and cached cells
```

Defaults: 8 discovery seeds, 16 held-out seeds, top 8 heads. Override the main screen with `python -u scripts/sweep.py --n-discovery 8 --n-eval 16 --top-k 8`; the path trace and geometry atlas use `--n-eval 16`. Cells are checkpointed under `outputs/cells/` and `outputs/path_cells/`; geometry is checkpointed after each arm in `outputs/geometry_sweep.json`.

![Circuit evidence](figs/circuit_evidence.png)

![Position and residual evidence](figs/path_evidence.png)

![Per-position forecast screening](figs/position_readout.png)

![Geometry across depth](figs/geometry_depth.png)

![Residual geometry across positions](figs/geometry_position.png)

Layer-time views: [position deviation](figs/geometry_time_position_deviation.png) (log color; values `≤1e-6` share the floor), [shared step](figs/geometry_time_shared_step.png), [shared state](figs/geometry_time_shared_state.png), and [effective rank](figs/geometry_time_effective_rank.png).
