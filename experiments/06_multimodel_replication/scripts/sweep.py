"""Exp 06: Multi-model replication (TimesFM 3.0 + Chronos-2) of core matrix."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from retrieval.backends import forecast, forecast_timesfm3_diagonal, load_model
from retrieval.checkpoint import cached_array
from retrieval.data import PATCH, band_grid, phase_grid, pure_tone_contexts
from retrieval.dither import dither_forecast
from retrieval.motifs import CONSTRUCTIONS, motif
from retrieval.probe import band_basis, khat

CONTEXT = 512
HORIZON = PATCH
SEED = 42


def _nmse_stats(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    per_row = np.mean((pred - target) ** 2, axis=1) / np.mean(target**2, axis=1)
    q25, med, q75 = np.percentile(per_row, [25, 50, 75])
    return {"median": float(med), "q25": float(q25), "q75": float(q75)}


def _r2(a: np.ndarray, b: np.ndarray) -> float:
    ss_res = float(np.mean((a - b) ** 2))
    ss_tot = float(np.mean((b - b.mean()) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _unit_rows_ctx(x: np.ndarray, ctx_len: int | None = None) -> np.ndarray:
    ref = x if ctx_len is None else x[:, :ctx_len]
    mu = ref.mean(axis=1, keepdims=True)
    sd = ref.std(axis=1, keepdims=True)
    return (x - mu) / sd


def _band_proj(y: np.ndarray, band: float) -> np.ndarray:
    basis = band_basis(y.shape[1], band, k=PATCH)
    coef, *_ = np.linalg.lstsq(basis, y.T, rcond=None)
    return (basis @ coef).T


def _adj_patch_diff(x_ctx: np.ndarray, patch: int = PATCH) -> float:
    patches = x_ctx.reshape(len(x_ctx), -1, patch)
    diffs = patches[:, 1:, :] - patches[:, :-1, :]
    rms_diff = np.sqrt(np.mean(diffs**2, axis=(1, 2)))
    ctx_std = np.std(x_ctx, axis=1)
    return float(np.median(rms_diff / np.maximum(ctx_std, 1e-8)))


def _make_motif_cycles(
    kind: str, k_period: int, n_seeds: int, patch: int, n_cycles: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for seed in range(n_seeds):
        rng = np.random.default_rng(10_000 * k_period + seed)
        cyc = np.concatenate([motif(kind, rng, n=patch) for _ in range(k_period)])
        full = np.tile(cyc, n_cycles + 1)
        ctx = n_cycles * k_period * patch
        xs.append(full[:ctx])
        ys.append(full[ctx : ctx + patch])
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


def _make_partial_cycles(
    m_period: int, n_patches: int, n_seeds: int, patch: int
) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    reps = (n_patches + 1 + m_period - 1) // m_period
    for seed in range(n_seeds):
        rng = np.random.default_rng(20_000 * m_period + seed)
        cyc = np.concatenate([motif("white", rng, n=patch) for _ in range(m_period)])
        full = np.tile(cyc, reps)
        ctx = n_patches * patch
        xs.append(full[:ctx])
        ys.append(full[ctx : ctx + patch])
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


def _run_exp01_timesfm3(tfm, cache_dir: Path) -> dict:
    print("=== Part 1: TimesFM 3.0 Exp 01 (60-band L16 vs L1 vs diag) ===")
    bands = band_grid()
    phases = phase_grid(16)
    x16, y = pure_tone_contexts(bands, phases, context=CONTEXT, horizon=HORIZON)
    x1 = x16[:, -PATCH:]

    p16 = cached_array(
        cache_dir,
        "tfm3_exp01_L16",
        lambda: forecast("timesfm3", tfm, x16, batch=32, horizon=HORIZON),
    )
    p1 = cached_array(
        cache_dir,
        "tfm3_exp01_L1",
        lambda: forecast("timesfm3", tfm, x1, batch=32, horizon=HORIZON),
    )
    pdiag = cached_array(
        cache_dir,
        "tfm3_exp01_diag",
        lambda: forecast_timesfm3_diagonal(tfm, x16, batch=32, horizon=HORIZON),
    )

    n_phase = len(phases)
    per_band = {}
    copy_nmse: dict[str, list[float]] = {"L16": [], "L1": [], "diag": []}
    rot_nmse: dict[str, list[float]] = {"L16": [], "L1": [], "diag": []}
    r2_l1_copy, r2_diag_copy = [], []

    for idx, b in enumerate(bands):
        sl = slice(idx * n_phase, (idx + 1) * n_phase)
        yb = y[sl]
        b_key = f"{b:.2f}"
        entry: dict[str, object] = {"is_copy": bool(float(b).is_integer())}
        for cname, pred in (("L16", p16[sl]), ("L1", p1[sl]), ("diag", pdiag[sl])):
            nm = float(np.mean((pred - yb) ** 2) / np.mean(yb**2))
            entry[f"nmse_{cname}"] = nm
            (copy_nmse if entry["is_copy"] else rot_nmse)[cname].append(nm)
        r2_l1 = _r2(p1[sl], p16[sl])
        r2_dg = _r2(pdiag[sl], p16[sl])
        entry["r2_L1_vs_L16"] = r2_l1
        entry["r2_diag_vs_L16"] = r2_dg
        if entry["is_copy"]:
            r2_l1_copy.append(r2_l1)
            r2_diag_copy.append(r2_dg)
        if b in (7.0, 8.0, 15.0):
            for cname, pred in (("L16", p16[sl]), ("L1", p1[sl]), ("diag", pdiag[sl])):
                ks = [khat(pred[i], yb[i], float(b)) for i in range(n_phase)]
                km = complex(np.mean(ks))
                entry[f"khat_{cname}"] = [float(km.real), float(km.imag)]
        per_band[b_key] = entry

    summary = {
        "copy_median_nmse": {k: float(np.median(v)) for k, v in copy_nmse.items()},
        "rotation_median_nmse": {k: float(np.median(v)) for k, v in rot_nmse.items()},
        "copy_r2_L1_median": float(np.median(r2_l1_copy)),
        "copy_r2_L1_min": float(np.min(r2_l1_copy)),
        "copy_r2_L1_gt_095": int(sum(v > 0.95 for v in r2_l1_copy)),
        "copy_r2_diag_median": float(np.median(r2_diag_copy)),
        "copy_r2_diag_min": float(np.min(r2_diag_copy)),
        "copy_r2_diag_gt_095": int(sum(v > 0.95 for v in r2_diag_copy)),
        "copy_fail_gt_05_L16": [
            float(b)
            for b in bands
            if float(b).is_integer() and per_band[f"{b:.2f}"]["nmse_L16"] > 0.5
        ],
    }
    print("  TimesFM 3.0 Exp 01 summary:", summary)
    return {"summary": summary, "bands": per_band}


def _run_exp02(tfm, ch2, cache_dir: Path) -> dict:
    print("=== Part 2: Exp 02 OOV Motifs (TimesFM 3.0 P=32 + Chronos-2 P=16) ===")
    k_grid = (1, 2, 4, 8, 16, 32)
    n_seeds = 32
    out: dict[str, dict] = {"timesfm3": {}, "chronos2": {}}
    for mname, model, patch in (("timesfm3", tfm, 32), ("chronos2", ch2, 16)):
        for kind in CONSTRUCTIONS:
            out[mname][kind] = {}
            for k_period in k_grid:
                xs, ys = _make_motif_cycles(kind, k_period, n_seeds, patch=patch)
                pred = cached_array(
                    cache_dir,
                    f"exp02_{mname}_{kind}_K{k_period}",
                    lambda xs=xs, mname=mname, model=model, patch=patch: forecast(
                        mname, model, xs, batch=16, horizon=patch
                    ),
                )
                stats = _nmse_stats(pred, ys)
                out[mname][kind][f"K{k_period}"] = stats
                print(f"  {mname:8s} {kind:6s} K={k_period:2d}: {stats['median']:.4f}")
    return out


def _run_exp03(tfm, ch2, cache_dir: Path) -> dict:
    print("=== Part 3: Exp 03b Motif Cliff (TimesFM 3.0 + Chronos-2) + 03a Tone ===")
    m_grid = (6, 8, 10, 12)
    n_seeds = 24
    motif_out: dict[str, dict] = {"timesfm3": {}, "chronos2": {}}
    for mname, model, patch in (("timesfm3", tfm, 32), ("chronos2", ch2, 16)):
        for m_period in m_grid:
            mkey = f"M{m_period}"
            motif_out[mname][mkey] = {}
            l_grid = (
                m_period - 2,
                m_period - 1,
                m_period,
                m_period + 1,
                m_period + 2,
                m_period + 4,
            )
            for n_patches in l_grid:
                xs, ys = _make_partial_cycles(m_period, n_patches, n_seeds, patch=patch)
                pred = cached_array(
                    cache_dir,
                    f"exp03b_{mname}_M{m_period}_L{n_patches}",
                    lambda xs=xs, mname=mname, model=model, patch=patch: forecast(
                        mname, model, xs, batch=16, horizon=patch
                    ),
                )
                stats = _nmse_stats(pred, ys)
                motif_out[mname][mkey][f"L{n_patches}"] = stats
                print(
                    f"  03b {mname:8s} M={m_period:2d} L={n_patches:2d}: "
                    f"{stats['median']:.4f}"
                )

    # 03a pure-tone check on TimesFM 3.0 (b = 7 + 1/M)
    phases = phase_grid(16)
    tone_out: dict[str, dict] = {}
    for m_period in m_grid:
        b = 7.0 + 1.0 / m_period
        mkey = f"M{m_period}"
        tone_out[mkey] = {}
        for n_patches in (2, 3, 4, 6, 8, 12, 16):
            xs, ys = pure_tone_contexts(
                [b], phases, context=n_patches * PATCH, horizon=HORIZON
            )
            pred = cached_array(
                cache_dir,
                f"exp03a_timesfm3_M{m_period}_L{n_patches}",
                lambda xs=xs: forecast("timesfm3", tfm, xs, batch=16, horizon=HORIZON),
            )
            stats = _nmse_stats(pred, ys)
            tone_out[mkey][f"L{n_patches}"] = stats
            print(
                f"  03a timesfm3 M={m_period:2d} L={n_patches:2d}: "
                f"{stats['median']:.4f}"
            )
    return {"motif_cliff": motif_out, "timesfm3_tone_b7": tone_out}


def _run_exp05_timesfm3(tfm, cache_dir: Path) -> dict:
    print("=== Part 4: TimesFM 3.0 Exp 05 (contagion, wide basin, dither) ===")
    rng = np.random.default_rng(SEED)
    n_seeds = 16
    total = CONTEXT + HORIZON
    t = np.arange(total)
    phi = phase_grid(n_seeds)[:, None]
    phi2 = rng.uniform(0.0, 2.0 * np.pi, (n_seeds, 1))

    s_b4 = np.sqrt(2.0) * np.cos(2.0 * np.pi * 4.0 * t / PATCH + phi)
    s_b425 = np.sqrt(2.0) * np.cos(2.0 * np.pi * 4.25 * t / PATCH + phi)
    s_b7 = np.sqrt(2.0) * np.cos(2.0 * np.pi * 7.0 * t / PATCH + phi2)
    s_b15 = np.sqrt(2.0) * np.cos(2.0 * np.pi * 15.0 * t / PATCH + phi2)
    s_b037 = np.sqrt(2.0) * np.cos(2.0 * np.pi * 0.37 * t / PATCH + phi)

    p1 = _unit_rows_ctx(rng.standard_normal((n_seeds, PATCH)))
    rep1 = np.tile(p1, (1, total // PATCH))
    iid_base = _unit_rows_ctx(rng.standard_normal((n_seeds, total)), ctx_len=CONTEXT)
    ramp_1d = t / CONTEXT - 0.5
    ramp = np.broadcast_to(
        (ramp_1d / np.std(ramp_1d[:CONTEXT]))[None, :], (n_seeds, total)
    )

    def _pred_cached(key: str, x: np.ndarray) -> np.ndarray:
        return cached_array(
            cache_dir,
            f"exp05_tfm3_{key}",
            lambda x=x: forecast("timesfm3", tfm, x, batch=16, horizon=HORIZON),
        )

    # A. Orthogonal harmonic contagion
    mix_b4_b7 = 0.7 * s_b4 + 0.3 * s_b7
    mix_b4_b15 = 0.7 * s_b4 + 0.3 * s_b15
    mix_b425_b7 = 0.7 * s_b425 + 0.3 * s_b7
    mix_b425_b15 = 0.7 * s_b425 + 0.3 * s_b15

    harm_specs = [
        ("0.7b4_alone", 0.7 * s_b4, 4.0, 0.7 * s_b4, None, None),
        ("0.3b7_alone", 0.3 * s_b7, 7.0, 0.3 * s_b7, None, None),
        ("0.3b15_alone", 0.3 * s_b15, 15.0, 0.3 * s_b15, None, None),
        ("0.7b4+0.3b7", mix_b4_b7, 4.0, 0.7 * s_b4, 7.0, 0.3 * s_b7),
        ("0.7b4+0.3b15", mix_b4_b15, 4.0, 0.7 * s_b4, 15.0, 0.3 * s_b15),
        ("0.7b4.25+0.3b7", mix_b425_b7, 4.25, 0.7 * s_b425, 7.0, 0.3 * s_b7),
        ("0.7b4.25+0.3b15", mix_b425_b15, 4.25, 0.7 * s_b425, 15.0, 0.3 * s_b15),
    ]
    harmonic: dict[str, dict] = {}
    for label, sig, b1, c1, b2, c2 in harm_specs:
        x = sig[:, :CONTEXT].astype(np.float32)
        y = sig[:, CONTEXT:].astype(np.float32)
        pred = _pred_cached(f"harm_{label}", x)
        p1_hat = _band_proj(pred, b1)
        y1 = c1[:, CONTEXT:]
        amp1 = float(
            np.median(np.sqrt(np.mean(p1_hat**2, axis=1) / np.mean(y1**2, axis=1)))
        )
        entry: dict[str, object] = {
            "vs_total": _nmse_stats(pred, y),
            "b1_err": _nmse_stats(p1_hat, y1),
            "b1_amp": amp1,
        }
        if b2 is not None and c2 is not None:
            p2_hat = _band_proj(pred, b2)
            y2 = c2[:, CONTEXT:]
            amp2 = float(
                np.median(np.sqrt(np.mean(p2_hat**2, axis=1) / np.mean(y2**2, axis=1)))
            )
            entry["b2_err"] = _nmse_stats(p2_hat, y2)
            entry["b2_amp"] = amp2
        tot_m = _nmse_stats(pred, y)["median"]
        b1_m = _nmse_stats(p1_hat, y1)["median"]
        harmonic[label] = entry
        print(f"  harm {label:16s} tot={tot_m:.4f} b1={b1_m:.4f}")

    # B. Wide cold-start basin width on pure repK1
    basin_perts = {"iid": iid_base, "linear_ramp": ramp, "slow_b037": s_b037}
    amps = (0.0, 0.1, 0.2, 0.5, 0.8, 1.0, 1.5)
    basin: dict[str, dict] = {}
    for pname, pert in basin_perts.items():
        basin[pname] = {}
        for amp in amps:
            full = rep1 + amp * pert
            x_ctx = full[:, :CONTEXT].astype(np.float32)
            pred = _pred_cached(f"basin_{pname}_{amp:.2f}", x_ctx)
            basin[pname][f"{amp:.2f}"] = {
                "adj_patch_diff": _adj_patch_diff(x_ctx),
                "vs_total": _nmse_stats(pred, full[:, CONTEXT:]),
                "rep1_after_sub": _nmse_stats(
                    pred - amp * pert[:, CONTEXT:], rep1[:, CONTEXT:]
                ),
                "pred_vs_rep1": _nmse_stats(pred, rep1[:, CONTEXT:]),
            }
            mkey = "pred_vs_rep1" if pname == "iid" else "rep1_after_sub"
            print(
                f"  basin {pname:11s} a={amp:.2f} "
                f"(d={basin[pname][f'{amp:.2f}']['adj_patch_diff']:.3f}): "
                f"{basin[pname][f'{amp:.2f}'][mkey]['median']:.4f}"
            )

    # C. Scale-normalized parity-carrier dithering + ablations
    dither_targets = {
        "repK1_white": rep1,
        "b7": s_b7,
        "b15": s_b15,
        "0.7b4+0.3b15": mix_b4_b15,
        "b4.25_healthy": s_b425,
    }
    eps_grid = (0.0, 0.5, 0.8, 1.0, 1.5)
    rand_patterns = _unit_rows_ctx(rng.standard_normal((n_seeds, PATCH)))
    dither_out: dict[str, dict] = {}
    for kind in ("dc", "rand"):
        dither_out[kind] = {}
        for tname, sig in dither_targets.items():
            dither_out[kind][tname] = {}
            x = sig[:, :CONTEXT].astype(np.float32)
            y = sig[:, CONTEXT:].astype(np.float32)
            pats = rand_patterns if kind == "rand" else None
            for eps in eps_grid:
                pred = cached_array(
                    cache_dir,
                    f"exp05_tfm3_dither_{kind}_{tname}_{eps:.2f}",
                    lambda x=x, eps=eps, kind=kind, pats=pats: dither_forecast(
                        lambda a: forecast(
                            "timesfm3", tfm, a, batch=16, horizon=HORIZON
                        ),
                        x,
                        eps=eps,
                        kind=kind,
                        patch=PATCH,
                        horizon=HORIZON,
                        scale_by_std=True,
                        patterns=pats,
                    ),
                )
                dither_out[kind][tname][f"{eps:.2f}"] = _nmse_stats(pred, y)
            print(
                f"  dither {kind:4s} {tname:14s}: "
                + " ".join(
                    f"{e:.1f}={dither_out[kind][tname][f'{e:.2f}']['median']:.4f}"
                    for e in eps_grid
                )
            )

    # Ablations for DC (eps=1.5) and per-row rand (eps=1.0); unbiased carrier
    # pass-through gain computed from (pred_dither_nosub - pred_bare).
    ablations: dict[str, dict] = {}
    for tname in ("repK1_white", "b15", "0.7b4+0.3b15", "b4.25_healthy"):
        sig = dither_targets[tname]
        x = sig[:, :CONTEXT].astype(np.float32)
        y = sig[:, CONTEXT:].astype(np.float32)
        ctx_std = x.std(axis=1)
        pred_bare = cached_array(
            cache_dir,
            f"exp05_tfm3_dither_dc_{tname}_0.00",
            lambda x=x: forecast("timesfm3", tfm, x, batch=16, horizon=HORIZON),
        )
        pred_dc_ns = cached_array(
            cache_dir,
            f"exp05_tfm3_ablate_dc_nosub_{tname}_1.50",
            lambda x=x: dither_forecast(
                lambda a: forecast("timesfm3", tfm, a, batch=16, horizon=HORIZON),
                x,
                eps=1.5,
                kind="dc",
                scale_by_std=True,
                subtract_sign=0.0,
            ),
        )
        delta_dc = (1.5 * ctx_std)[:, None]
        gain_dc = float(
            np.median(np.mean(pred_dc_ns - pred_bare, axis=1) / (1.5 * ctx_std))
        )

        pred_rd_ns = cached_array(
            cache_dir,
            f"exp05_tfm3_ablate_rand_nosub_{tname}_1.00",
            lambda x=x: dither_forecast(
                lambda a: forecast("timesfm3", tfm, a, batch=16, horizon=HORIZON),
                x,
                eps=1.0,
                kind="rand",
                patterns=rand_patterns,
                scale_by_std=True,
                subtract_sign=0.0,
            ),
        )
        delta_rd = (1.0 * ctx_std)[:, None] * rand_patterns
        gain_rd = float(
            np.median(
                np.mean((pred_rd_ns - pred_bare) * rand_patterns, axis=1)
                / (1.0 * ctx_std)
            )
        )
        ablations[tname] = {
            "dc_1.50": {
                "recovered": _nmse_stats((pred_dc_ns - delta_dc).astype(np.float32), y),
                "no_subtract": _nmse_stats(pred_dc_ns, y),
                "wrong_sign": _nmse_stats(
                    (pred_dc_ns + delta_dc).astype(np.float32), y
                ),
                "carrier_passthrough_gain": gain_dc,
            },
            "rand_1.00": {
                "recovered": _nmse_stats((pred_rd_ns - delta_rd).astype(np.float32), y),
                "no_subtract": _nmse_stats(pred_rd_ns, y),
                "wrong_sign": _nmse_stats(
                    (pred_rd_ns + delta_rd).astype(np.float32), y
                ),
                "carrier_passthrough_gain": gain_rd,
            },
        }
    return {
        "harmonic_contagion": harmonic,
        "basin_width": basin,
        "carrier_dither": dither_out,
        "dither_ablations": ablations,
    }


def _run_chronos2_ablation(ch2, cache_dir: Path) -> dict:
    print("=== Part 5: Chronos-2 Architectural Ablation (time_enc & reg_token) ===")
    m = ch2.model
    n_seeds = 32
    patch = 16
    x1, y1 = _make_motif_cycles("white", 1, n_seeds, patch=patch, n_cycles=16)
    x2, y2 = _make_motif_cycles("white", 2, n_seeds, patch=patch, n_cycles=8)

    orig_prep_ctx = m._prepare_patched_context
    orig_enc_fwd = m.encoder.forward

    def _zero_time_ctx(context, context_mask=None):
        patched, attn_mask, loc_scale = orig_prep_ctx(context, context_mask)
        patched = patched.clone()
        patched[..., :patch] = 0.0
        return patched, attn_mask, loc_scale

    def _mask_reg_enc(inputs_embeds=None, attention_mask=None, **kwargs):
        if attention_mask is not None:
            attention_mask = attention_mask.clone()
            # reg_token sits immediately before the single horizon patch (-2)
            attention_mask[:, -2] = 0.0
        return orig_enc_fwd(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask, **kwargs
        )

    out: dict[str, dict] = {}
    configs = [
        ("baseline", False, False),
        ("zero_ctx_time_enc", True, False),
        ("mask_reg_token", False, True),
        ("zero_time_and_mask_reg", True, True),
    ]
    for cname, zt, mr in configs:
        m._prepare_patched_context = _zero_time_ctx if zt else orig_prep_ctx
        m.encoder.forward = _mask_reg_enc if mr else orig_enc_fwd
        try:
            p1 = cached_array(
                cache_dir,
                f"ch2_ablate_{cname}_K1",
                lambda: forecast("chronos2", ch2, x1, batch=16, horizon=patch),
            )
            p2 = cached_array(
                cache_dir,
                f"ch2_ablate_{cname}_K2",
                lambda: forecast("chronos2", ch2, x2, batch=16, horizon=patch),
            )
        finally:
            m._prepare_patched_context = orig_prep_ctx
            m.encoder.forward = orig_enc_fwd
        out[cname] = {"K1": _nmse_stats(p1, y1), "K2": _nmse_stats(p2, y2)}
        print(
            f"  ch2 {cname:24s} | K1={out[cname]['K1']['median']:.4f} "
            f"| K2={out[cname]['K2']['median']:.4f}"
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.time()
    cache_dir = args.output.parent / "cells"
    tfm = load_model("timesfm3")
    ch2 = load_model("chronos2")

    payload = {
        "design": {
            "models": ["timesfm3 (P=32)", "chronos2 (P=16)"],
            "seed": SEED,
            "metric": "NMSE = mean((prediction-target)^2) / mean(target^2)",
        },
        "exp01_timesfm3": _run_exp01_timesfm3(tfm, cache_dir),
        "exp02_motifs": _run_exp02(tfm, ch2, cache_dir),
        "exp03_cliff_and_tone": _run_exp03(tfm, ch2, cache_dir),
        "exp05_timesfm3": _run_exp05_timesfm3(tfm, cache_dir),
        "chronos2_ablation": _run_chronos2_ablation(ch2, cache_dir),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {args.output} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
