# Experiment 06 — real-world patch-alignment backfire & training-free de-alignment

> Draft plan. No code yet; build order: synthetic chain first, then real data.

## TLDR

Tests whether real quasi-periodic series suffer "patch-alignment backfire":
when the dominant cycle is resampled to exactly 32 samples, the fundamental
and every harmonic lock onto integer copy bands and attention TSFMs distort
the waveform (blunted ECG R-peaks / event spikes), and whether a fixed-ratio,
training-free de-alignment wrapper removes the distortion.

## What it does (planned)

**Stage 1 — synthetic chain (`scripts/synthetic.py`, written, not run).**
Jittered harmonic comb (period 320 + 8 harmonics, 1% cycle-length jitter).
Resample the dominant cycle to `s ∈ {28, 30, 32, 34, 36}` samples; at `s = 32`
all harmonics sit on integer copy bands. Timestral NMSE vs `s`, with and
without the de-alignment wrapper (`src/retrieval/alignment.py`).

**Stage 2 — real data (`scripts/ecg.py`, written, not run).**

- ECG: MIT-BIH records (fetched, see Data). Two alignment levels:
  - *global*: single resample factor `s / median_RR`, preserves natural
    beat-to-beat jitter;
  - *per-beat*: warp every beat to exactly 32 samples — maximal token
    identity, the cleanest backfire scenario.
- Event-stream counts: NAB series fetched; analysis script not written yet
  (dominant lag via autocorrelation peak).

**De-alignment wrapper (training-free, implemented in
`src/retrieval/alignment.py`).** Trigger: cosine similarity between the last
two adjacent patches ≥ 0.999 (near-identical tokens, low continuous IDF;
adjacency so healthy rotation bands do not fire). Action: resample context by
fixed α = 30/32 (shifts all integer harmonics into rotation bands), run the
frozen TSFM, resample the forecast back by 32/30. The factor is fixed — the
wrapper deliberately avoids per-signal period estimation.

**Falsification criterion.** If natural cycle jitter already supplies enough
cross-patch phase diversity at `s = 32` to prevent the short-circuit,
characterize the jitter threshold σ_jitter below which backfire activates
(per-beat alignment gives the σ → 0 endpoint).

## Results

Not run.

## Data

Fetched by `make data` into the git-ignored `data/` (9.7 MB):

- `data/mitdb/`: five clean sinus-rhythm MIT-BIH records (100, 103, 112, 115,
  121) via `wfdb` from PhysioNet — 30 min each at 360 Hz with `.atr` beat
  annotations; median RR spans 256–359 samples (0.71–1.00 s). Note aligning
  one beat to 32 samples implies an effective rate of ~32–45 Hz, so the
  alignment study must check QRS harmonic content survives the resampling.
- `data/nab/`: three NAB event-count series (`ec2_cpu_utilization_5f5533`,
  `ec2_network_in_257a54`, `occupancy_t4013`; ~2.5–4k rows each) from the
  numenta/NAB GitHub repo. Dominant lag via autocorrelation peak, decided at
  Stage 2.

## How to run

`make data` fetches the raw data (network required, one-off). No analysis
targets yet.
