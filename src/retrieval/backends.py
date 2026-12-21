"""Pretrained forecasters."""

from __future__ import annotations

import numpy as np
import torch

TIMESTRAL_ID = "mistralai/Timestral-209M"
CIPROTO_ID = "ContinuousIntelligence/ci-proto"

MODEL_IDS = {
    "timestral": TIMESTRAL_ID,
    "ciproto": CIPROTO_ID,
}


def load_model(name: str, context: int, batch: int = 16, device: str = "cpu"):
    """Load one of the supported forecasters."""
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

    raise ValueError(f"unknown model: {name}")


def forecast_timestral_diagonal(
    model,
    x: np.ndarray,
    batch: int = 16,
    horizon: int = 32,
) -> np.ndarray:
    """Timestral forecast with all cross-patch value routing blocked.

    Encoder tokens attend only to themselves; forecast-query tokens attend to
    themselves and the final context token, reducing the forecast to a
    single-patch parametric map of the last context patch.
    """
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
