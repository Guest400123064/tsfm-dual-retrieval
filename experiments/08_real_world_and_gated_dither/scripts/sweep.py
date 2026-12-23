"""Exp 08: Real ECG alignment, denoising backfire, and similarity-gated dithering."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import wfdb

from retrieval.backends import forecast, load_model
from retrieval.checkpoint import cached_array
from retrieval.data import PATCH, phase_grid
from retrieval.dither import (
    adjacent_patch_cosine,
    gated_dither_forecast,
    gated_prefix_anchor_forecast,
    prefix_anchor_forecast,
)

DATA = Path(__file__).resolve().parent.parent / "data"
ECG_RECORDS = ("100", "103", "112", "115", "121")
NAB_FILES = (
    "ec2_cpu_utilization_5f5533.csv",
    "ec2_network_in_257a54.csv",
    "occupancy_t4013.csv",
)
SEED = 42
GATE_THRESHOLD = 0.85


def _nmse_stats(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    per_row = np.mean((pred - target) ** 2, axis=1) / np.maximum(
        np.mean(target**2, axis=1), 1e-12
    )
    q25, med, q75 = np.percentile(per_row, [25, 50, 75])
    return {"median": float(med), "q25": float(q25), "q75": float(q75)}


def _ptp_ratio(pred: np.ndarray, target: np.ndarray) -> float:
    """Median ratio of predicted peak-to-peak range to target peak-to-peak range."""
    p_amp = np.ptp(pred, axis=1)
    t_amp = np.maximum(np.ptp(target, axis=1), 1e-8)
    return float(np.median(p_amp / t_amp))


def _resample_1d(sig: np.ndarray, out_len: int) -> np.ndarray:
    xp = np.linspace(0.0, 1.0, len(sig))
    x = np.linspace(0.0, 1.0, out_len)
    return np.interp(x, xp, sig)


def _load_ecg_beats(
    n_beats: int = 22,
    windows_per_rec: int = 4,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract stratified clean sinus-rhythm beat windows across each MIT-BIH record."""
    raw_beats: list[tuple[np.ndarray, np.ndarray]] = []
    for name in ECG_RECORDS:
        rec = wfdb.rdrecord(str(DATA / "mitdb" / name))
        ann = wfdb.rdann(str(DATA / "mitdb" / name), "atr")
        sig = rec.p_signal[:, 0].astype(np.float64)
        normal_mask = np.isin(ann.symbol, ["N", "L", "R", "j"])
        beat_samples = ann.sample[normal_mask]
        # Compute median RR strictly on normal beat annotations (exclude +, ~, |).
        med_rr = float(np.median(np.diff(beat_samples)))

        # Collect all valid non-overlapping candidate start indices across the record.
        valid_starts: list[int] = []
        idx = 10
        while idx + n_beats + 1 < len(beat_samples):
            b_idx = beat_samples[idx : idx + n_beats + 1]
            rrs = np.diff(b_idx)
            if np.all((rrs > 0.75 * med_rr) & (rrs < 1.25 * med_rr)):
                valid_starts.append(idx)
                idx += n_beats + 5
            else:
                idx += 1

        # Stratified selection evenly spanning the record.
        picks = np.linspace(0, len(valid_starts) - 1, windows_per_rec, dtype=int)
        for p in picks:
            st = valid_starts[int(p)]
            raw_beats.append((sig, beat_samples[st : st + n_beats + 1]))
    return raw_beats


def _build_beat_aligned_ecg(
    raw_beats: list[tuple[np.ndarray, np.ndarray]],
    s_per_beat: int,
    ctx_len: int = 512,
    hor_len: int = 32,
    phase_shift: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp each beat to ``s_per_beat`` and slice from canonical beat boundary 0."""
    xs, ys = [], []
    for sig, b_idx in raw_beats:
        pieces = [
            _resample_1d(sig[b_idx[k] : b_idx[k + 1]], s_per_beat)
            for k in range(len(b_idx) - 1)
        ]
        full = np.concatenate(pieces)
        win = full[phase_shift : phase_shift + ctx_len + hor_len]
        if len(win) < ctx_len + hor_len:
            raise ValueError(
                f"segment too short ({len(win)}) for s={s_per_beat}, H={hor_len}"
            )
        mu = float(win[:ctx_len].mean())
        sd = max(float(win[:ctx_len].std()), 1e-8)
        win = (win - mu) / sd
        xs.append(win[:ctx_len])
        ys.append(win[ctx_len:])
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


def _load_nab_windows(n_per_file: int = 8) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    ctx_len, hor_len = 512, 128
    for fname in NAB_FILES:
        vals = []
        with open(DATA / "nab" / fname) as f:
            reader = csv.DictReader(f)
            for row in reader:
                vals.append(float(row["value"]))
        arr = np.asarray(vals, dtype=np.float64)
        stride = max((len(arr) - ctx_len - hor_len) // n_per_file, 1)
        for i in range(n_per_file):
            st = i * stride
            seg = arr[st : st + ctx_len + hor_len]
            sd = float(seg[:ctx_len].std())
            if sd < 1e-6:
                continue
            seg = (seg - seg[:ctx_len].mean()) / sd
            xs.append(seg[:ctx_len])
            ys.append(seg[ctx_len:])
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


def _make_stationary_ar1(n_rows: int = 16, ctx_len: int = 512, hor_len: int = 128):
    rng = np.random.default_rng(SEED)
    burn = 500
    total = ctx_len + hor_len
    xs, ys = [], []
    for _ in range(n_rows):
        z = np.zeros(burn + total)
        e = rng.standard_normal(burn + total)
        for step in range(1, burn + total):
            z[step] = 0.95 * z[step - 1] + e[step]
        seg = z[burn:]
        seg = (seg - seg[:ctx_len].mean()) / seg[:ctx_len].std()
        xs.append(seg[:ctx_len])
        ys.append(seg[ctx_len:])
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cache_dir = args.output.parent / "cells"
    raw_beats = _load_ecg_beats(n_beats=22, windows_per_rec=4)
    # Single canonical s=32 beat-aligned ECG dataset reused across Parts A, B, and C.
    ecg_s32_x, ecg_s32_y_long = _build_beat_aligned_ecg(
        raw_beats, s_per_beat=32, ctx_len=512, hor_len=128, phase_shift=0
    )
    nab_x, nab_y = _load_nab_windows()
    ar1_x, ar1_y = _make_stationary_ar1()

    print(
        f"loaded ECG windows={len(ecg_s32_x)} (stratified), "
        f"NAB={len(nab_x)}, AR1={len(ar1_x)}"
    )

    tim = load_model("timestral")
    tfm = load_model("timesfm3")

    def _run_bare(mname: str, model, key: str, x: np.ndarray, horizon: int):
        return cached_array(
            cache_dir,
            f"v2_{mname}_{key}_bare_H{horizon}",
            lambda: forecast(mname, model, x, batch=16, horizon=horizon),
        )

    def _run_gated(
        mname: str,
        model,
        key: str,
        x: np.ndarray,
        eps: float,
        kind: str,
        threshold: float,
        horizon: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        trig = adjacent_patch_cosine(x) >= threshold
        pred = cached_array(
            cache_dir,
            f"v2_{mname}_{key}_gate_{kind}_t{int(threshold * 1000)}_H{horizon}",
            lambda: gated_dither_forecast(
                lambda a: forecast(mname, model, a, batch=16, horizon=horizon),
                x,
                eps=eps,
                threshold=threshold,
                kind=kind,
                horizon=horizon,
                scale_by_std=True,
                seed=SEED,
            )[0],
        )
        return pred, trig

    def _run_gated_prefix(
        mname: str,
        model,
        key: str,
        x: np.ndarray,
        kind: str,
        threshold: float,
        horizon: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        trig = adjacent_patch_cosine(x) >= threshold
        pred = cached_array(
            cache_dir,
            f"v2_{mname}_{key}_pref_{kind}_t{int(threshold * 1000)}_H{horizon}",
            lambda: gated_prefix_anchor_forecast(
                lambda a: forecast(mname, model, a, batch=16, horizon=horizon),
                x,
                threshold=threshold,
                kind=kind,
                horizon=horizon,
            )[0],
        )
        return pred, trig

    # Part A: Beat-aligned MIT-BIH ECG from canonical beat boundary 0
    print("=== Part A: Real MIT-BIH beat-aligned ECG (canonical beat start) ===")
    ecg_out: dict[str, dict] = {}
    grid_specs = [
        ("s28", 28, 0),
        ("s30", 30, 0),
        ("s32", 32, 0),
        ("s32_shift16", 32, 16),
        ("s34", 34, 0),
        ("s36", 36, 0),
    ]
    for label, s_per_beat, shift in grid_specs:
        if label == "s32":
            gx, gy = ecg_s32_x, ecg_s32_y_long[:, :32]
        else:
            gx, gy = _build_beat_aligned_ecg(
                raw_beats,
                s_per_beat=s_per_beat,
                ctx_len=512,
                hor_len=32,
                phase_shift=shift,
            )
        cos_med = float(np.median(adjacent_patch_cosine(gx)))
        ecg_out[label] = {"adj_cos_median": cos_med}
        for mname, model, eps, kind in (
            ("timestral", tim, 0.25, "dc"),
            ("timesfm3", tfm, 1.00, "rand"),
        ):
            p_bare = _run_bare(mname, model, f"ecg_{label}", gx, 32)
            p_gate, trig = _run_gated(
                mname, model, f"ecg_{label}", gx, eps, kind, GATE_THRESHOLD, 32
            )
            p_pref, _ = _run_gated_prefix(
                mname, model, f"ecg_{label}", gx, "neg_first", GATE_THRESHOLD, 32
            )
            ecg_out[label][mname] = {
                "bare_nmse": _nmse_stats(p_bare, gy),
                "gated_nmse": _nmse_stats(p_gate, gy),
                "prefix_nmse": _nmse_stats(p_pref, gy),
                "bare_ptp_ratio": _ptp_ratio(p_bare, gy),
                "gated_ptp_ratio": _ptp_ratio(p_gate, gy),
                "prefix_ptp_ratio": _ptp_ratio(p_pref, gy),
                "trigger_rate": float(np.mean(trig)),
            }
        tb = ecg_out[label]["timestral"]["bare_nmse"]["median"]
        tg = ecg_out[label]["timestral"]["gated_nmse"]["median"]
        fb = ecg_out[label]["timesfm3"]["bare_nmse"]["median"]
        fg = ecg_out[label]["timesfm3"]["gated_nmse"]["median"]
        fpb = ecg_out[label]["timesfm3"]["bare_ptp_ratio"]
        fpg = ecg_out[label]["timesfm3"]["gated_ptp_ratio"]
        print(
            f"  {label:11s} (cos={cos_med:.3f}) | tim {tb:.4f}->{tg:.4f} | "
            f"tfm3 {fb:.4f}->{fg:.4f} (ptp {fpb:.2f}->{fpg:.2f})"
        )

    # Part B: Distortion-free denoising sweep (sigma: 0.50 -> 0.00, threshold=0.85
    # plus high-threshold=0.985 sensitivity check for Timestral's narrow basin).
    print("=== Part B: Distortion-free denoising sweep (both arms) ===")
    rng = np.random.default_rng(SEED)
    comb_1d = np.zeros(PATCH)
    comb_1d[8] = 4.0
    comb_1d[7] = -1.2
    comb_1d[9] = -1.2
    comb_1d[14:19] = 0.6
    comb_1d = (comb_1d - comb_1d.mean()) / comb_1d.std()
    comb_clean = np.tile(comb_1d, (16, 17))
    for i in range(16):
        comb_clean[i] = np.roll(comb_clean[i], 2 * i)

    denoise_out: dict[str, dict] = {}
    for sig_name, clean_x, clean_y in (
        ("pulse_comb_s32", comb_clean[:, :512], comb_clean[:, 512:]),
        ("ecg_beat_s32", ecg_s32_x, ecg_s32_y_long[:, :32]),
    ):
        noise_u = rng.standard_normal(clean_x.shape)
        denoise_out[sig_name] = {}
        for sigma in (0.50, 0.30, 0.15, 0.05, 0.00):
            obs_x = (clean_x + sigma * noise_u).astype(np.float32)
            cos_s = float(np.median(adjacent_patch_cosine(obs_x)))
            entry: dict[str, object] = {"adj_cos_median": cos_s}
            for mname, model, eps, kind in (
                ("timestral", tim, 0.25, "dc"),
                ("timesfm3", tfm, 1.00, "rand"),
            ):
                p_bare = _run_bare(
                    mname, model, f"denoise_{sig_name}_s{sigma:.2f}", obs_x, 32
                )
                p_g85, t85 = _run_gated(
                    mname,
                    model,
                    f"denoise_{sig_name}_s{sigma:.2f}",
                    obs_x,
                    eps,
                    kind,
                    GATE_THRESHOLD,
                    32,
                )
                m_entry: dict[str, object] = {
                    "bare_vs_clean": _nmse_stats(p_bare, clean_y),
                    "gated_vs_clean": _nmse_stats(p_g85, clean_y),
                    "trigger_rate": float(np.mean(t85)),
                }
                if mname == "timestral":
                    p_g985, t985 = _run_gated(
                        mname,
                        model,
                        f"denoise_{sig_name}_s{sigma:.2f}",
                        obs_x,
                        eps,
                        kind,
                        0.985,
                        32,
                    )
                    m_entry["gated_t985_vs_clean"] = _nmse_stats(p_g985, clean_y)
                    m_entry["trigger_rate_t985"] = float(np.mean(t985))
                entry[mname] = m_entry
            denoise_out[sig_name][f"sigma_{sigma:.2f}"] = entry
            tb = entry["timestral"]["bare_vs_clean"]["median"]  # type: ignore[index]
            tg = entry["timestral"]["gated_vs_clean"]["median"]  # type: ignore[index]
            tg2 = entry["timestral"]["gated_t985_vs_clean"]["median"]  # type: ignore[index]
            fb = entry["timesfm3"]["bare_vs_clean"]["median"]  # type: ignore[index]
            fg = entry["timesfm3"]["gated_vs_clean"]["median"]  # type: ignore[index]
            print(
                f"  {sig_name:14s} s={sigma:.2f} (cos={cos_s:.3f}) | "
                f"tim {tb:.4f} / g85={tg:.4f} / g985={tg2:.4f} | "
                f"tfm3 {fb:.4f} / g85={fg:.4f}"
            )

    # Part C: Multi-patch horizons H in {32, 64, 96, 128} & zero-regression controls
    print("=== Part C: Multi-patch horizons (H=32..128) & zero-regression ===")
    p1 = rng.standard_normal((16, PATCH))
    p1 = (p1 - p1.mean(axis=1, keepdims=True)) / p1.std(axis=1, keepdims=True)
    rep1_long = np.tile(p1, (1, (512 + 128) // PATCH)).astype(np.float32)

    multi_h: dict[str, dict] = {}
    for tname, tx, ty_full in (
        ("repK1_white", rep1_long[:, :512], rep1_long[:, 512:]),
        ("ecg_beat_s32", ecg_s32_x, ecg_s32_y_long),
    ):
        multi_h[tname] = {}
        for hor in (32, 64, 96, 128):
            ty = ty_full[:, :hor]
            multi_h[tname][f"H{hor}"] = {}
            for mname, model, eps, kind in (
                ("timestral", tim, 0.25, "dc"),
                ("timesfm3", tfm, 1.00, "rand"),
            ):
                p_bare = _run_bare(mname, model, f"multih_{tname}", tx, hor)
                p_gate, trig = _run_gated(
                    mname, model, f"multih_{tname}", tx, eps, kind, GATE_THRESHOLD, hor
                )
                p_pref, _ = _run_gated_prefix(
                    mname,
                    model,
                    f"multih_{tname}",
                    tx,
                    "neg_first",
                    GATE_THRESHOLD,
                    hor,
                )
                multi_h[tname][f"H{hor}"][mname] = {
                    "bare": _nmse_stats(p_bare, ty),
                    "gated": _nmse_stats(p_gate, ty),
                    "prefix": _nmse_stats(p_pref, ty),
                    "trigger_rate": float(np.mean(trig)),
                }
            print(
                f"  multiH {tname:14s} H={hor:3d} | "
                f"tim {multi_h[tname][f'H{hor}']['timestral']['bare']['median']:.4f}->"
                f"{multi_h[tname][f'H{hor}']['timestral']['gated']['median']:.4f} | "
                f"tfm3 {multi_h[tname][f'H{hor}']['timesfm3']['bare']['median']:.4f}->"
                f"{multi_h[tname][f'H{hor}']['timesfm3']['gated']['median']:.4f}"
            )

    zero_reg: dict[str, dict] = {}
    for dname, dx, dy in (("nab_real", nab_x, nab_y), ("ar1_0.95", ar1_x, ar1_y)):
        cos_vals = adjacent_patch_cosine(dx)
        zero_reg[dname] = {
            "n_windows": len(dx),
            "adj_cos_median": float(np.median(cos_vals)),
            "adj_cos_max": float(np.max(cos_vals)),
        }
        for hor in (32, 96):
            zero_reg[dname][f"H{hor}"] = {}
            for mname, model, eps, kind in (
                ("timestral", tim, 0.25, "dc"),
                ("timesfm3", tfm, 1.00, "rand"),
            ):
                p_bare = _run_bare(mname, model, f"zreg_{dname}", dx, hor)
                p_gate, trig = _run_gated(
                    mname, model, f"zreg_{dname}", dx, eps, kind, GATE_THRESHOLD, hor
                )
                zero_reg[dname][f"H{hor}"][mname] = {
                    "bare": _nmse_stats(p_bare, dy[:, :hor]),
                    "gated": _nmse_stats(p_gate, dy[:, :hor]),
                    "trigger_rate": float(np.mean(trig)),
                    "max_abs_diff": float(np.max(np.abs(p_gate - p_bare))),
                }
        print(
            f"  zero_reg {dname:10s} (cos max={zero_reg[dname]['adj_cos_max']:.3f}) | "
            f"H32 trig={zero_reg[dname]['H32']['timestral']['trigger_rate']:.2f} "
            f"max_diff={zero_reg[dname]['H32']['timestral']['max_abs_diff']:.2e}"
        )

    # Part D: Long-context dilution boundary for 1-patch prefix anchor (L=4..128)
    print("=== Part D: 1-patch prefix dilution across L=4..128 ===")
    phi = phase_grid(16)[:, None]
    p1_w = rng.standard_normal((16, PATCH))
    p1_w = (p1_w - p1_w.mean(axis=1, keepdims=True)) / p1_w.std(axis=1, keepdims=True)
    prefix_dilution: dict[str, dict] = {}
    for mname, model in (("timestral", tim), ("timesfm3", tfm)):
        prefix_dilution[mname] = {}
        for sname in ("repK1_white", "b15"):
            prefix_dilution[mname][sname] = {}
            for n_patches in (4, 8, 16, 32, 64, 128):
                ctx_len = n_patches * PATCH
                if sname == "repK1_white":
                    full = np.tile(p1_w, (1, n_patches + 1))
                else:
                    u = np.arange(ctx_len + PATCH)
                    full = np.sqrt(2.0) * np.cos(2.0 * np.pi * 15.0 * u / PATCH + phi)
                lx = full[:, :ctx_len].astype(np.float32)
                ly = full[:, ctx_len:].astype(np.float32)
                pb = _run_bare(mname, model, f"dil_{sname}_L{n_patches}", lx, PATCH)
                pn = cached_array(
                    cache_dir,
                    f"v2_{mname}_dil_{sname}_L{n_patches}_neg",
                    lambda lx=lx, mn=mname, md=model: prefix_anchor_forecast(
                        lambda a: forecast(mn, md, a, batch=16, horizon=PATCH),
                        lx,
                        kind="neg_first",
                    ),
                )
                pz = cached_array(
                    cache_dir,
                    f"v2_{mname}_dil_{sname}_L{n_patches}_zero",
                    lambda lx=lx, mn=mname, md=model: prefix_anchor_forecast(
                        lambda a: forecast(mn, md, a, batch=16, horizon=PATCH),
                        lx,
                        kind="zero",
                    ),
                )
                entry_d: dict[str, object] = {
                    "bare": _nmse_stats(pb, ly),
                    "neg_first": _nmse_stats(pn, ly),
                    "zero": _nmse_stats(pz, ly),
                }
                if mname == "timesfm3" and n_patches >= 32:
                    p32 = cached_array(
                        cache_dir,
                        f"v2_{mname}_dil_{sname}_L{n_patches}_neg_r32",
                        lambda lx=lx, mn=mname, md=model: prefix_anchor_forecast(
                            lambda a: forecast(mn, md, a, batch=16, horizon=PATCH),
                            lx,
                            kind="neg_first",
                            ratio=1 / 32,
                        ),
                    )
                    p16 = cached_array(
                        cache_dir,
                        f"v2_{mname}_dil_{sname}_L{n_patches}_neg_r16",
                        lambda lx=lx, mn=mname, md=model: prefix_anchor_forecast(
                            lambda a: forecast(mn, md, a, batch=16, horizon=PATCH),
                            lx,
                            kind="neg_first",
                            ratio=1 / 16,
                        ),
                    )
                    p_placebo = cached_array(
                        cache_dir,
                        f"v1_{mname}_dil_{sname}_L{n_patches}_position_placebo_r32",
                        lambda lx=lx, mn=mname, md=model: prefix_anchor_forecast(
                            lambda a: forecast(mn, md, a, batch=16, horizon=PATCH),
                            lx,
                            kind="position_placebo",
                            ratio=1 / 32,
                        ),
                    )
                    entry_d["neg_ratio_32"] = _nmse_stats(p32, ly)
                    entry_d["neg_ratio_16"] = _nmse_stats(p16, ly)
                    entry_d["position_placebo_32"] = _nmse_stats(p_placebo, ly)
                prefix_dilution[mname][sname][f"L{n_patches}"] = entry_d
            print(
                f"  dil {mname:9s} {sname:11s} L16/64/128 neg="
                f"{prefix_dilution[mname][sname]['L16']['neg_first']['median']:.4f}/"
                f"{prefix_dilution[mname][sname]['L64']['neg_first']['median']:.4f}/"
                f"{prefix_dilution[mname][sname]['L128']['neg_first']['median']:.4f}"
            )

    payload = {
        "design": {
            "models": [
                "timestral (DC eps=0.25)",
                "timesfm3 (per-row rand eps=1.00)",
            ],
            "gate_threshold": GATE_THRESHOLD,
            "narrow_basin_gate_threshold": 0.985,
            "prefix_anchor": "neg_first (2*mu - p_1) vs zero control",
            "ecg_sampling": (
                "stratified across full record, beat-only median RR, "
                "canonical beat boundary 0"
            ),
            "seed": SEED,
        },
        "ecg_beat_alignment": ecg_out,
        "denoising_backfire": denoise_out,
        "multi_horizon": multi_h,
        "zero_regression": zero_reg,
        "prefix_dilution": prefix_dilution,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
