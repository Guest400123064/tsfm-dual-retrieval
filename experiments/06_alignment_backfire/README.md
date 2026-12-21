# Experiment 06 — real-world patch-alignment backfire & training-free de-alignment

> Draft plan. No code yet; build order: synthetic chain first, then real data.

## TLDR

Tests whether real quasi-periodic series suffer "patch-alignment backfire":
when the dominant cycle is resampled to exactly 32 samples, the fundamental
and every harmonic lock onto integer copy bands and attention TSFMs distort
the waveform (blunted ECG R-peaks / event spikes), and whether a fixed-ratio,
training-free de-alignment wrapper removes the distortion.

## What it does (planned)

**Stage 1 — synthetic chain (no data dependency).** Quasi-periodic synthetic
signal (harmonic comb + jittered cycle lengths). Resample the dominant cycle
to `s ∈ {28, 30, 32, 34, 36}` samples; at `s = 32` all harmonics sit on
integer copy bands. Evaluate Timestral (and later TimesFM 2.5) NMSE and
waveform fidelity versus `s`, then apply the de-alignment wrapper.

**Stage 2 — real data.**

- ECG: MIT-BIH records. Use the shipped beat annotations (median RR interval)
  as the dominant period — ground truth, no estimator confound. Two alignment
  levels:
  - *global*: single resample factor `s / median_RR`, preserves natural
    beat-to-beat jitter;
  - *per-beat*: warp every beat to exactly 32 samples — maximal token
    identity, the cleanest backfire scenario.
- Event-stream counts: public server/network metric series (NAB / Yahoo S5
  candidates); dominant lag via autocorrelation peak. Global alignment only.

**De-alignment wrapper (training-free, ~5 lines).** Trigger: adjacent-patch
cosine similarity indicates near-identical tokens (low continuous IDF). Action:
resample context by fixed α = 30/32 (shifts all integer harmonics into
rotation bands), run the frozen TSFM, resample the forecast back by 32/30.
The factor is fixed — the wrapper deliberately avoids per-signal period
estimation.

**Falsification criterion.** If natural cycle jitter already supplies enough
cross-patch phase diversity at `s = 32` to prevent the short-circuit,
characterize the jitter threshold σ_jitter below which backfire activates
(per-beat alignment gives the σ → 0 endpoint).

## Results

Not run.

## How to run

Not runnable yet. Raw data stays out of git (ignored `data/` path or outside
the repo); MIT-BIH via the `wfdb` package or manual PhysioNet download —
decide when Stage 2 starts.
