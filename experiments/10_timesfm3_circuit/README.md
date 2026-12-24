## TLDR

Per-position forecasting shows an exact bare `K=1` fixed point and a gradual anti-phase recovery; freezing running statistics removes most zero-prefix decay. Random- and anti-minus-bare offsets are nearly parallel and give similar partial rescue when matched to anti RMS, supporting a shared exit direction without identifying a complete circuit. Causal tracing localizes the final readout to `L18H0` at the last context token, not reactivation of content-addressed induction.

## What it does

The score definitions follow [Olsson et al.'s induction-head analysis](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/); causal validation follows the ablation/patching evidence ladder used in [Interpretability in the Wild](https://arxiv.org/abs/2211.00593).

- Discovery uses NLP-style repeated random cycles (`K=4`, `L=16`) whose base and successor-swapped forecasts are both accurate. All 320 sequence-attention heads receive a zero-output ablation on eight seeds.
- Two frozen sets are kept distinct: the top eight heads by causal copy effect, and the top eight by NLP-style input successor attention. Eight layer-matched random noncandidate heads provide controls; successor-attention heads are never silently relabeled as causal-copy heads.
- Sixteen held-out seeds test cumulative ablation and bidirectional head-output patching. The initial patches mix the final input token and two forecast queries. A follow-up separates those regions, scans `L1H7` over every input position, and patches the last-context residual layer by layer. Source inspection confirms that `H=32` stitching reads the last context token, not forecast queries.
- A non-periodic two-support `A→B/A→Q` battery is a held-out transfer control, never a selection set. If its behavior is not solved, periodic successor copying is not promoted to content-addressed induction.
- The frozen head sets are then tested on `repK1` with bare, anti-phase, and zero prefixes. Prefix↔bare patching tests whether the rescue is mediated by the same heads.
- `K=1` successor attention is not used for discovery: every historical successor is identical there. Attention entropy and previous/first-token mass are diagnostics only.
- A final-head screening reads the next-`A` forecast at every context token under six arms: bare, bare plus zero's post-RevIN gain, zero, zero with statistics frozen after the first real `A`, random, and anti-phase. Positions are aligned by observed `A` count and checked against independently truncated official forecasts.
- A geometry atlas repeats 16 held-out white-noise `A` patches under bare, anti-phase, zero, and independent random prefixes. It traces residual, pre-RoPE Q/K/V, and post-RoPE Q/K at every layer and aligned `A` position. Metrics cover RMS, position variation, cross-`A` shared states/steps, step size/coherence, and effective rank. Layer-time heatmaps retain the full 20-layer × 16-position grid instead of averaging over time.
- Common-offset interventions estimate mean random/anti-minus-bare residuals on one batch and add each layer's offset separately to unseen bare inputs. They scan random L5 strength, compare random/anti directions, and rescale the random direction to anti RMS; fixed Gaussian directions with matched RMS provide controls.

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
- Bare plus zero's normalized gain remains at NMSE `1.07–1.13`, so gain alone does not rescue copying. Zero recovers transiently (`0.0470/0.0152/0.0147` at `A2/A3/A4`) before rising to `0.6117` at `A16`; freezing statistics lowers `A16` to `0.0567`. All six full-position readouts match independently truncated forecasts within `2.8e-5` maximum absolute error.
- Geometry final NMSE is `1.0423/0.0120/0.6117/0.0681` for bare/anti-phase/zero/random on the training batch. Bare residual and pre-RoPE Q/K/V have maximum position deviation `≤2.4e-12`; post-RoPE Q/K variation primarily reflects position rotation, not a content trajectory.
- Every prefix creates residual trajectories: maximum layer-mean shared-step fractions are `0.506/0.655/0.633` for anti-phase/zero/random (independent-direction baseline `1/16 = 0.0625`). Shared trajectory alone therefore does not explain rescue.
- At layer 18, anti-phase residual effective rank rises `2.53 → 10.55` by `A5` and stays near `10.5`, versus `1.09/1.12` at `A16` for zero/random. This is a candidate common update retaining `A`-specific degrees of freedom. However, random also rescues, and bare layer-19 rank is high (`10.08`) despite failure. RMS stabilizes rather than charging monotonically. None of these descriptive statistics identifies a charge, counter, or copy manifold.
- Random/anti mean offsets are nearly parallel (layers 2–18 mean cosine `0.9977`). Anti has higher middle-layer common energy (`0.9811` versus `0.8940`) and RMS (`19.00` versus `12.02`), supporting a shared approximately rank-1 exit component within each layer/position cell.
- Random-derived L5 median NMSE is `1.0349/0.5182/0.5076/0.9219` at `0.5/1/2/4×`, versus bare `1.0548`. Anti-derived L1 reaches `0.2131`; random direction rescaled to anti RMS reaches `0.2325`, while its Gaussian control gives `1.3167`. Actual anti remains much better at `0.00975`, so no offset is a sufficient copy circuit.
- Actual random-prefix rescue is batch-dependent: median NMSE is `0.0681` on seeds `91000..91015` but `0.4964` (IQR `0.0304–1.3655`) on `92000..92015`. Official unhooked forecasts match all traced held-out baselines within `6.1e-6`.

## How to run

```bash
make
make clean  # remove generated results and cached cells
```

Defaults: 8 discovery seeds, 16 held-out seeds, top 8 heads. Override the main screen with `python -u scripts/sweep.py --n-discovery 8 --n-eval 16 --top-k 8`; the follow-ups use 16 seeds. Cells are checkpointed under `outputs/cells/`, `outputs/path_cells/`, and `outputs/offset_cells/`; geometry is checkpointed after each arm.

![Circuit evidence](figs/circuit_evidence.png)

![Position and residual evidence](figs/path_evidence.png)

![Zero and running-statistics controls](figs/position_readout_controls.png)

![Common-offset direction and transfer](figs/remediation_offset.png)

![Geometry across depth](figs/geometry_depth.png)

![Residual geometry across positions](figs/geometry_position.png)

Layer-time views: [position deviation](figs/geometry_time_position_deviation.png) (log color; values `≤1e-6` share the floor), [shared step](figs/geometry_time_shared_step.png), [shared state](figs/geometry_time_shared_state.png), and [effective rank](figs/geometry_time_effective_rank.png).
