## TLDR

Per-position forecasting shows an exact bare `K=1` fixed point and a gradual anti-phase recovery; freezing running statistics removes most zero-prefix decay. Random- and anti-minus-bare offsets share a common direction in both models. TimesFM 3.0 single-layer transfer is partial (best anti-derived L1 NMSE `0.2131` versus bare `1.0548` and actual anti `0.00975`), while Timestral L3 injection is near-complete (`0.00477/0.00503` versus bare `0.9937`) with matched Gaussian controls at baseline; L0–L2 controls are not direction-specific. Sparse head/neuron attribution does not yield a sufficient local circuit: TimesFM top-50 FFN injection is bimodal and insufficient, and Timestral module/neuron edits reveal distributed redundancy. Causal tracing localizes TimesFM's final readout to `L18H0` at the last context token, not reactivation of content-addressed induction.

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
- A cached-only cross-position analysis retains every layer's full $16\times16$ cosine matrix between training-mean offsets, adjacent-position cosine, mean cosine by lag, and offset RMS. It tests temporal stability without another model inference.
- Rectifier attribution decomposes the L1 residual into input skip plus six post-norm sequence-attention, variate-attention, and FFN contributions. It computes exact RMSNorm-aware FFN neuron contributions, ranks neurons on the training batch, measures held-out concentration, and causally injects top-k versus random-k neuron contributions into held-out bare.
- The Timestral extension keeps its official symmetric plus/mirrored forward branches separate, estimates random/anti-minus-bare common directions in each branch, scans every block with branch-specific held-out injections, and uses norm-matched Gaussian directions as controls.
- Timestral circuit attribution reconstructs L0–L3 from attention and SwiGLU outputs, projects every module/head/neuron contribution onto the L3 readout, and causally tests top-k neuron injection into bare, per-sample top-k neuron removal from anti, and single-module removal from anti.
- A boundary screen places one outlier at positions `0/4/8/12/13/14/15` among repeated patches, measures forecast recovery and exit-direction alignment, and tracks top L0–L3 MLP neurons across token positions.
- Direct neuron interventions replace the post-SwiGLU activations entering `w3` for L0-719 and L3-1299 in both symmetric branches. They test anti-to-bare sufficiency, artificial run activation at p14, and anti-to-bare clamping necessity, with random L0/L3 neuron controls.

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
- Cross-position analysis at TimesFM L5 gives random/anti off-diagonal mean cosine `0.9976/0.9977` and minimum `0.9855/0.9871`: direction is nearly time-invariant there. Random RMS peaks at `11.53` then falls to `6.62`, whereas anti rises from `11.05` to a `15.35` plateau before ending at `14.40`. Timestral plus L3 instead has off-diagonal mean `0.9394/0.9496`, minimum `0.6490/0.7203`, but adjacent mean `0.9913/0.9951`; RMS rises `3.91 → 5.25` and `4.28 → 5.85`. Mirror-branch results are similar. Thus Timestral's direction rotates slowly with lag rather than forming one global temporal vector; neither model supports an all-layer global rank-1 claim.
- Random-derived L5 median NMSE is `1.0349/0.5182/0.5076/0.9219` at `0.5/1/2/4×`, versus bare `1.0548`. Anti-derived L1 reaches `0.2131`; random direction rescaled to anti RMS reaches `0.2325`, while its Gaussian control gives `1.3167`. Actual anti remains much better at `0.00975`, so no offset is a sufficient copy circuit.
- Actual random-prefix rescue is batch-dependent: median NMSE is `0.0681` on seeds `91000..91015` but `0.4964` (IQR `0.0304–1.3655`) on `92000..92015`. Official unhooked forecasts match all traced held-out baselines within `6.1e-6`.
- L1 FFN carries `45.2%` of the held-out exit projection and L0 FFN `29.7%`; L1 sequence attention carries `19.1%`. Residual decomposition error is `0`, and module differences reconstruct the actual residual difference within `2.29e-5`.
- L1 FFN neuron contributions are concentrated but not extremely sparse: top `10/50/100` neurons cover `55.6/70.2/81.4%` of positive held-out mass (Gini `0.921`). L0 needs `50/100/200` for `51.4/67.1/86.2%`.
- Causal L1 neuron injection gives median NMSE `0.8955/0.6942/0.6935/0.6941/0.6989` for top `10/50/100/500/1280`, versus bare `1.0548` and random-neuron controls `1.0534–1.0604`. Top 50 already reproduces the full all-FFN effect, showing a selective sparse component.
- This component is not sufficient: top-50 injection improves 8/16 held-out `A` below `0.5` and worsens 8/16 above bare (IQR `0.1939–1.3293`). All-FFN injection reaches only `0.6989`, versus full-L1 offset `0.2131` and actual anti `0.00975`.
- Timestral also has a highly concentrated common direction in both symmetric-forward branches: common-energy fraction is about `0.86`, held-out alignment about `0.92`, and random/anti mean-offset cosine mean `0.991`. Branch residuals are not sign-symmetric (plus versus negated-mirror residual cosine about `-0.94`), so they must be retained separately.
- Injecting Timestral's branch-specific offset at L2 lowers held-out bare median NMSE `0.9937 → 0.00337/0.00356` for random/anti-derived directions, near actual random/anti prefixes (`0.00236/0.00249`). L3 gives `0.00477/0.00503`. Norm-matched Gaussian controls stay at `0.971–0.997` from L3 onward.
- Timestral's L0–L2 causal effects are not direction-specific: matched Gaussian controls reach `0.274/0.011` at L0, `0.034/0.021` at L1, and `0.263/0.038` at L2. L3 is the first block combining near-complete rescue with baseline-level controls. Effects vanish from L14 onward; L23 is an identity operation. Zero-add crosscheck matches official forecasts exactly (`0.0`).
- Timestral L3 exit projection is led by L3 MLP (`30.9%`); all four MLPs carry about `74%`. The largest of 60 attention heads contributes only `6.2%`, and top 3/5/10 heads contribute `13.4/16.4/22.4%`, showing no sparse head circuit.
- L3 MLP neurons look highly sparse: top `5/10/100` cover `67.6/71.0/83.7%` of positive held-out projection (Gini `0.854`). Yet injecting top `5/10/50/100/500/2048` into bare gives `0.9850/0.9816/0.9815/0.9816/0.9811/0.9848` versus bare `0.9937` and random-neuron controls `0.9936–0.9937`; even all 2048 are nearly inert.
- Removing top `5/10/50/100/2048` L3 MLP neurons from intact anti gives `0.00264/0.00275/0.00283/0.00276/0.00312` versus anti `0.00249`; random removals stay at `0.00240–0.00255`. Module ablation is largest for L0/L1 attention (`0.0337/0.0442`) and L0/L1 MLP (`0.0113/0.0142`), but no single removal approaches bare failure (`0.994`). Timestral's causal dependence is distributed, not a localized rectifier circuit.
- One outlier at p0 as anti/zero/random all rescues (`0.00249/0.00245/0.00236`); random outliers at p4/p8/p12 also work (`0.00235/0.00335/0.00701`), while p13/p14/p15 degrade to `0.0329/1.240/0.999`. Copy therefore requires roughly three repeated A patches after the boundary.
- Final L3 residual alignment remains high even when behavior fails: exit-direction cosine is `0.901/0.880/0.839` at p12/p13/p14, versus `0.176` at p15. The common direction captures an opened boundary latch but not the separate run-length threshold.
- L0 neuron 719 is a persistent causal mismatch latch: constant `-0.89` under bare, flipping to about `-0.09` after any mismatch and staying there. L2 neuron 1216 and L3 neuron 1299 are graded accumulators: 1299 rises with consecutive matching A patches and ends at `3.07/4.19/4.93` for run length `1/2/3`, tracking failed/partial/good behavior. L3 neuron 1531 spikes on the outlier itself. These are clean, distinct primitive features feeding the shared axis rather than polysemantic “copy neurons”.
- Direct single-neuron edits are mostly inert. Replacing 719/1299/both activations in bare with their anti trajectories gives NMSE `0.99358/0.98914/0.98895` versus bare `0.99368`; imposing them on p14 worsens `1.23996` to `1.24534/1.32138/1.32425`. Clamping anti activations to bare gives `0.002502/0.002675/0.002690` versus anti `0.002486`, while random-neuron controls remain `0.002486–0.002492`. Neuron 1299 has a small selective causal contribution (`~7.6%` NMSE increase) but is not sufficient or a behavioral switch; 719 has no meaningful individual effect.

## How to run

```bash
make
make clean  # remove generated results and cached cells
```

Defaults: 8 discovery seeds, 16 held-out seeds, top 8 heads. Override the main screen with `python -u scripts/sweep.py --n-discovery 8 --n-eval 16 --top-k 8`; the follow-ups use 16 seeds. Cells are checkpointed under `outputs/cells/`, `outputs/path_cells/`, `outputs/offset_cells/`, `outputs/rectifier_cells/`, `outputs/timestral_cells/`, `outputs/timestral_module_cells/`, `outputs/timestral_boundary_cells/`, and `outputs/timestral_neuron_cells/`; geometry is checkpointed after each arm.

![Circuit evidence](figs/circuit_evidence.png)

![Position and residual evidence](figs/path_evidence.png)

![Zero and running-statistics controls](figs/position_readout_controls.png)

![Common-offset direction and transfer](figs/remediation_offset.png)

![Cross-position direction and magnitude](figs/cross_time_direction.png)

![Rectifier module, neuron, and causal attribution](figs/rectifier_attribution.png)

![Timestral common direction and causal transfer](figs/timestral_common_direction.png)

![Timestral circuit attribution and causal checks](figs/timestral_circuit_attribution.png)

![Timestral boundary and run-length screen](figs/timestral_boundary_screen.png)

![Timestral neuron interventions](figs/timestral_neuron_interventions.png)

![Geometry across depth](figs/geometry_depth.png)

![Residual geometry across positions](figs/geometry_position.png)

Layer-time views: [position deviation](figs/geometry_time_position_deviation.png) (log color; values `≤1e-6` share the floor), [shared step](figs/geometry_time_shared_step.png), [shared state](figs/geometry_time_shared_state.png), and [effective rank](figs/geometry_time_effective_rank.png).
