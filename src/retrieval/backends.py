"""Pretrained forecasters."""

from __future__ import annotations

import numpy as np
import torch

TIMESTRAL_ID = "mistralai/Timestral-209M"
CIPROTO_ID = "ContinuousIntelligence/ci-proto"
TIMESFM3_ID = "google/timesfm-3.0-pytorch"
CHRONOS2_ID = "amazon/chronos-2"

MODEL_IDS = {
    "timestral": TIMESTRAL_ID,
    "ciproto": CIPROTO_ID,
    "timesfm3": TIMESFM3_ID,
    "chronos2": CHRONOS2_ID,
}


def load_model(name: str, context: int = 512, batch: int = 16, device: str = "cpu"):
    """Load one of the supported forecasters."""
    del context, batch
    if name == "timestral":
        from timestral import TimestralForecaster

        return TimestralForecaster.from_pretrained(TIMESTRAL_ID, device=device)
    if name == "ciproto":
        import continuousintelligence as ci

        # Batch rows are independent univariate contexts; disable cross-series
        # sharing so batched inference cannot leak between them.
        return ci.load_model(
            CIPROTO_ID,
            tta_overrides={"static_groups": 0, "joint_neighbours": 0, "chunk_joint": 0},
        )
    if name == "timesfm3":
        import timesfm

        return timesfm.TimesFM3Forecaster.from_pretrained(TIMESFM3_ID, device=device)
    if name == "chronos2":
        from chronos import Chronos2Pipeline

        return Chronos2Pipeline.from_pretrained(CHRONOS2_ID, device_map=device)
    raise ValueError(f"unknown model: {name}")


def forecast(
    name: str,
    model,
    x: np.ndarray,
    batch: int = 16,
    horizon: int = 32,
) -> np.ndarray:
    """Median forecast of ``horizon`` steps for every row of ``x``."""
    if name == "timestral":
        out = []
        for i in range(0, len(x), batch):
            result = model.forecast(x[i : i + batch], prediction_length=horizon)
            median = result.median
            if median.ndim == 3:
                median = median[:, 0, :]
            out.append(median.detach().cpu().numpy()[:, :horizon])
        return np.concatenate(out, axis=0)

    if name == "ciproto":
        levels = np.asarray(model.quantiles, dtype=float)
        mid = int(np.argmin(np.abs(levels - 0.5)))
        out = []
        for i in range(0, len(x), batch):
            chunk = torch.from_numpy(np.asarray(x[i : i + batch], dtype=np.float32))
            prediction = model.forecast(chunk, horizon=horizon)
            out.append(prediction[:, mid, :].detach().cpu().numpy())
        return np.concatenate(out, axis=0)

    if name == "timesfm3":
        out = []
        for i in range(0, len(x), batch):
            rows = [np.asarray(r, dtype=np.float32) for r in x[i : i + batch]]
            preds = list(model.predict_batch(rows, horizon=horizon))
            out.append(np.stack([p.forecast for p in preds], axis=0).astype(np.float32))
        return np.concatenate(out, axis=0)

    if name == "chronos2":
        out = []
        for i in range(0, len(x), batch):
            rows = [np.asarray(r, dtype=np.float32) for r in x[i : i + batch]]
            q_list, _ = model.predict_quantiles(
                rows, prediction_length=horizon, quantile_levels=[0.5]
            )
            out.append(
                np.stack(
                    [q[0, :, 0].detach().cpu().numpy() for q in q_list], axis=0
                ).astype(np.float32)
            )
        return np.concatenate(out, axis=0)

    raise ValueError(f"unknown model: {name}")


def forecast_timestral_diagonal(
    model,
    x: np.ndarray,
    batch: int = 16,
    horizon: int = 32,
) -> np.ndarray:
    """Timestral forecast with all cross-patch value routing blocked."""
    import timestral.model as timestral_model

    def diagonal_mask(
        context_len: int, horizon: int, key_valid: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        # ponytail: ignores key_valid — fully observed contexts here; honor it
        # if missing patches ever appear
        rows = key_valid.shape[0]
        n = context_len + horizon
        mask = (
            torch.eye(n, dtype=torch.bool, device=device)[None, None]
            .expand(rows, 1, n, n)
            .clone()
        )
        mask[:, :, context_len:, context_len - 1] = True
        return mask

    original = timestral_model.build_forecast_time_mask
    timestral_model.build_forecast_time_mask = diagonal_mask  # ty: ignore[invalid-assignment]
    try:
        return forecast("timestral", model, x, batch=batch, horizon=horizon)
    finally:
        timestral_model.build_forecast_time_mask = original


def forecast_timesfm3_diagonal(
    model,
    x: np.ndarray,
    batch: int = 16,
    horizon: int = 32,
) -> np.ndarray:
    """TimesFM 3.0 forecast with all cross-patch value routing blocked."""
    import timesfm3.torch.transformer as t3_transformer

    patch = int(model.config.input_patch_length)
    n_ctx = x.shape[1] // patch

    def diagonal_mask(
        query_length: int,
        num_all_masked_kv: torch.Tensor,
        query_index_offset: torch.Tensor | None = None,
        kv_length: int | None = None,
        causal: bool = True,
    ) -> torch.Tensor:
        del query_index_offset, causal
        kv_len = query_length if kv_length is None else kv_length
        rows = num_all_masked_kv.shape[0]
        device = num_all_masked_kv.device
        mask = (
            torch.eye(query_length, kv_len, dtype=torch.bool, device=device)[None, None]
            .expand(rows, 1, -1, -1)
            .clone()
        )
        if query_length > n_ctx:
            mask[:, :, n_ctx:, n_ctx - 1] = True
        return mask

    original = t3_transformer.make_attn_mask
    t3_transformer.make_attn_mask = diagonal_mask  # ty: ignore[invalid-assignment]
    try:
        return forecast("timesfm3", model, x, batch=batch, horizon=horizon)
    finally:
        t3_transformer.make_attn_mask = original
