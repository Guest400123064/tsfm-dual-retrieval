"""Attention tracing and causal head interventions for TimesFM 3.0."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

Head = tuple[int, int]


def zero_prefix_normalized_gain(length: int) -> np.ndarray:
    """Effective normalized-patch gains induced by one zero-variance prefix."""
    if length <= 0:
        raise ValueError("length must be positive")
    t = np.arange(1, length + 1, dtype=np.float64)
    return np.sqrt((t + 1) / t)


def rms_norm_linear_contributions(
    x: np.ndarray,
    raw: np.ndarray,
    weight: np.ndarray,
    norm_weight: np.ndarray,
    readout: np.ndarray,
    eps: float | None = None,
) -> np.ndarray:
    """Project each input channel of RMSNorm(Linear(x)) onto a readout.

    Parameters are batch/token activations, the unnormalized linear output, the
    linear weight, the RMSNorm weight, and one readout vector per token.
    """
    x, raw, weight = np.asarray(x), np.asarray(raw), np.asarray(weight)
    norm_weight, readout = np.asarray(norm_weight), np.asarray(readout)
    if (
        x.ndim != 3
        or x.shape[:-1] != raw.shape[:-1]
        or weight.shape != (raw.shape[-1], x.shape[-1])
        or norm_weight.shape != (raw.shape[-1],)
        or readout.shape != raw.shape[1:]
    ):
        raise ValueError("incompatible RMSNorm linear contribution shapes")
    epsilon = np.finfo(raw.dtype).eps if eps is None else eps
    scale = 1.0 / np.sqrt(np.mean(raw**2, axis=-1, keepdims=True) + epsilon)
    projected_weight = np.einsum("oi,o,to->ti", weight, norm_weight, readout)
    return x * projected_weight[None] * scale


@contextmanager
def timesfm3_forward_controls(
    forecaster: Any,
    *,
    context_patches: int,
    prefix_patches: int = 0,
    normalized_gain: np.ndarray | None = None,
    freeze_after: int | None = None,
):
    """Temporarily control TimesFM preprocessing without changing its weights."""
    import timesfm3.torch.model as t3_model

    core = forecaster.model
    original_forward = core.forward
    original_revin = t3_model.util.revin
    gain = None if normalized_gain is None else np.asarray(normalized_gain)
    if context_patches <= 0 or not 0 <= prefix_patches <= context_patches:
        raise ValueError("invalid context/prefix patch counts")
    if gain is not None:
        if gain.shape != (context_patches - prefix_patches,):
            raise ValueError("normalized gain must cover every non-prefix patch")
        if np.any(gain <= 0):
            raise ValueError("normalized gain must be positive")

    def controlled_forward(*args, **kwargs):
        if freeze_after is not None:
            kwargs["freeze_after"] = freeze_after
        return original_forward(*args, **kwargs)

    def controlled_revin(
        x: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        reverse: bool = False,
    ) -> torch.Tensor:
        output = original_revin(x, mu, sigma, reverse=reverse)
        if gain is None or reverse or x.ndim != 4:
            return output
        if x.shape[2] < context_patches:
            return output
        scale = torch.as_tensor(gain, dtype=output.dtype, device=output.device).view(
            1, 1, -1, 1
        )
        output = output.clone()
        output[:, :, prefix_patches:context_patches] *= scale
        return output

    try:
        core.forward = controlled_forward
        if gain is not None:
            t3_model.util.revin = controlled_revin  # ty: ignore[invalid-assignment]
        yield
    finally:
        core.forward = original_forward
        t3_model.util.revin = original_revin


@dataclass
class CircuitTrace:
    prediction: np.ndarray
    attention: np.ndarray | None
    head_outputs: dict[Head, np.ndarray]
    residuals: np.ndarray | None = None
    projections: dict[str, np.ndarray] | None = None


def token_slice(
    n_tokens: int, context: int | None, region: str, suffix: int = 3
) -> slice:
    """Aligned intervention positions for input and forecast tokens."""
    if region == "all":
        return slice(None)
    if region == "suffix":
        if suffix <= 0 or n_tokens < suffix:
            raise ValueError("suffix must fit the token length")
        return slice(-suffix, None)
    if context is None or context <= 0 or n_tokens < context:
        raise ValueError("a valid context length is required for this region")
    if region == "last_input":
        return slice(context - 1, context)
    if region == "context":
        return slice(0, context)
    if region == "forecast":
        return slice(context, None)
    if region == "forecast_first":
        return slice(context, context + 1)
    if region.startswith("input:"):
        position = int(region.split(":", 1)[1])
        if not 0 <= position < context:
            raise ValueError("input position out of range")
        return slice(position, position + 1)
    raise ValueError(f"unknown token region: {region}")


def edit_head_input(
    x: torch.Tensor,
    head: int,
    head_dim: int,
    *,
    ablate: bool = False,
    source: torch.Tensor | None = None,
    suffix: int = 3,
    region: str = "suffix",
    ablate_region: str = "all",
    context: int | None = None,
) -> torch.Tensor:
    """Zero or position-patch one head before the output projection."""
    if x.ndim != 3 or x.shape[-1] % head_dim:
        raise ValueError("x must be (batch, tokens, heads * head_dim)")
    if not 0 <= head < x.shape[-1] // head_dim:
        raise ValueError("head index out of range")
    out = x.clone()
    view = out.view(*out.shape[:2], -1, head_dim)
    if ablate:
        positions = token_slice(x.shape[1], context, ablate_region, suffix)
        view[:, positions, head].zero_()
    if source is not None:
        if source.ndim != 3 or source.shape[0] != x.shape[0]:
            raise ValueError("source must be (batch, tokens, head_dim)")
        if source.shape[-1] != head_dim:
            raise ValueError("source has incompatible head_dim")
        target_positions = token_slice(x.shape[1], context, region, suffix)
        source_context = (
            source.shape[1] - 2 if region not in ("all", "suffix") else None
        )
        source_positions = token_slice(source.shape[1], source_context, region, suffix)
        view[:, target_positions, head] = source[:, source_positions].to(
            device=x.device, dtype=x.dtype
        )
    return out


def successor_sources(query: int, period: int) -> list[int]:
    """Historical successors of earlier occurrences of the query patch."""
    if query < period or period <= 0:
        return []
    return list(range(query % period + 1, query, period))


def duplicate_sources(query: int, period: int) -> list[int]:
    """Earlier occurrences of the query patch itself."""
    if query < period or period <= 0:
        return []
    return list(range(query % period, query, period))


def attention_scores(attention: np.ndarray, length: int, period: int) -> dict[str, Any]:
    """NLP-style induction, duplicate, and previous-token scores per head."""
    a = np.asarray(attention, dtype=np.float64)
    if a.ndim != 5 or a.shape[0] == 0 or a.shape[2] == 0:
        raise ValueError("attention must be (layers, batch, heads, tokens, tokens)")
    if length < period or period <= 0 or a.shape[-1] <= length:
        raise ValueError("incompatible context length or period")

    def score(query: int, sources: list[int]) -> np.ndarray:
        if not sources:
            return np.zeros(a.shape[:3:2], dtype=np.float64)
        return a[:, :, :, query, sources].sum(axis=-1).mean(axis=1)

    metrics: dict[str, Any] = {
        "input_successor": [],
        "input_duplicate": [],
        "input_previous": [],
    }
    for query in range(period, length):
        metrics["input_successor"].append(
            score(query, successor_sources(query, period))
        )
        metrics["input_duplicate"].append(
            score(query, duplicate_sources(query, period))
        )
        metrics["input_previous"].append(score(query, [query - 1]))
    for name, values in metrics.items():
        metrics[name] = np.stack(values).mean(axis=0)

    # The forecast query follows the final input patch; its valid historical
    # successors are therefore scored from the final input query position.
    final = length - 1
    metrics["forecast_successor"] = score(length, successor_sources(final, period))
    metrics["forecast_duplicate"] = score(length, duplicate_sources(final, period))
    metrics["forecast_previous"] = score(length, [length - 1])
    return metrics


def position_readout_timesfm3(forecaster: Any, x: np.ndarray) -> np.ndarray:
    """Decode the next patch at every input position with the official head."""
    from retrieval.backends import forecast

    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("x must be a nonempty 2D array")
    core = forecaster.model
    n_context = x.shape[1] // core.input_patch_len
    captured = []

    def capture(output):
        logits = output["logits"]
        median = forecaster.config.median_quantile_index
        captured.append(
            logits[:, 0, :n_context, : core.input_patch_len, median]
            .detach()
            .float()
            .cpu()
            .numpy()
            .copy()
        )

    original_forward = core.forward
    original_batch_size = forecaster.config.per_core_batch_size

    def capturing_forward(*args, **kwargs):
        output = original_forward(*args, **kwargs)
        capture(output)
        return output

    try:
        core.forward = capturing_forward
        forecaster.config.per_core_batch_size = len(x)
        prediction = forecast("timesfm3", forecaster, x, batch=len(x), horizon=32)
    finally:
        core.forward = original_forward
        forecaster.config.per_core_batch_size = original_batch_size
    if len(captured) != 1:
        raise RuntimeError("expected one TimesFM3 forward pass")
    positions = captured[0]
    error = float(np.max(np.abs(positions[:, -1] - prediction)))
    if error > 1e-4:
        raise RuntimeError(f"position readout differs from official forecast: {error}")
    return positions


def run_timesfm3(
    forecaster: Any,
    x: np.ndarray,
    *,
    horizon: int = 32,
    ablate: Iterable[Head] = (),
    patch: dict[Head, np.ndarray] | None = None,
    patch_suffix: int = 3,
    patch_region: str = "suffix",
    ablate_region: str = "all",
    residual_patch: dict[int, np.ndarray] | None = None,
    residual_add: dict[int, np.ndarray] | None = None,
    residual_region: str = "last_input",
    trace_attention: bool = False,
    trace_heads: Iterable[Head] = (),
    trace_residuals: bool = False,
    trace_projections: bool = False,
) -> CircuitTrace:
    """Run the official forecaster with temporary, fully restored interventions."""
    import timesfm3.torch.transformer as t3_transformer

    from retrieval.backends import forecast

    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or len(x) == 0:
        raise ValueError("x must be a nonempty 2D array")
    core = forecaster.model
    layers = list(core.transformer_stack.layers)
    ablate_set = set(ablate)
    trace_set = set(trace_heads)
    patch = patch or {}
    residual_patch = residual_patch or {}
    residual_add = residual_add or {}
    n_context = x.shape[1] // core.input_patch_len
    if ablate_set & patch.keys():
        raise ValueError("a head cannot be ablated and patched in the same run")
    for layer, head in (*ablate_set, *trace_set, *patch):
        if not 0 <= layer < len(layers):
            raise ValueError(f"invalid layer: {layer}")
        if not 0 <= head < layers[layer].seq_attn.num_heads:
            raise ValueError(f"invalid head: {layer}/{head}")
    if residual_patch.keys() & residual_add.keys():
        raise ValueError("a residual layer cannot be replaced and added to together")
    if any(
        layer not in range(len(layers)) for layer in (*residual_patch, *residual_add)
    ):
        raise ValueError("invalid residual layer")

    attention: list[np.ndarray | None] = [None] * len(layers)
    residuals: list[np.ndarray | None] = [None] * len(layers)
    projection_names = ("q", "k", "v", "q_rope", "k_rope")
    projections: dict[str, list[np.ndarray | None]] = {
        name: [None] * len(layers) for name in projection_names
    }
    head_outputs: dict[Head, np.ndarray] = {}
    current: list[int | None] = [None]
    handles = []
    sdpa_states = []
    original_functional = t3_transformer.F
    original_batch_size = forecaster.config.per_core_batch_size

    def seq_pre(layer: int):
        def hook(_module, _args):
            current[0] = layer

        return hook

    def seq_post(_module, _args, _output):
        current[0] = None

    def out_pre(layer: int):
        def hook(module, args):
            value = args[0]
            attn = layers[layer].seq_attn
            head_dim = attn.head_dim
            if trace_set:
                heads = value.detach().view(*value.shape[:2], -1, head_dim)
                for head_layer, head in trace_set:
                    if head_layer == layer:
                        head_outputs[head_layer, head] = (
                            heads[:, :, head].float().cpu().numpy().copy()
                        )
            needs_edit = any(h[0] == layer for h in ablate_set | patch.keys())
            if not needs_edit:
                return None
            edited = value
            for head_layer, head in sorted(ablate_set | patch.keys()):
                if head_layer != layer:
                    continue
                source = patch.get((layer, head))
                edited = edit_head_input(
                    edited,
                    head,
                    head_dim,
                    ablate=(layer, head) in ablate_set,
                    source=None
                    if source is None
                    else torch.from_numpy(np.asarray(source)),
                    suffix=patch_suffix,
                    region=patch_region,
                    ablate_region=ablate_region,
                    context=n_context,
                )
            return (edited,)

        return hook

    def projection_output(layer: int, name: str):
        def hook(_module, _args, value):
            array = value.detach()[:, :n_context].float().cpu().numpy()
            projections[name][layer] = array.reshape(
                array.shape[0], array.shape[1], -1
            ).copy()

        return hook

    def layer_output(layer: int):
        def hook(_module, _args, output):
            value = output[0]
            if value.shape[1] != 1:
                raise RuntimeError("residual tracing expects univariate inputs")
            if trace_residuals:
                residuals[layer] = value[:, 0].detach().float().cpu().numpy().copy()
            source = residual_patch.get(layer)
            addition = residual_add.get(layer)
            if source is None and addition is None:
                return None
            target_positions = token_slice(
                value.shape[2], n_context, residual_region, patch_suffix
            )
            edited = value.clone()
            if source is not None:
                source_tensor = torch.from_numpy(np.asarray(source))
                if source_tensor.ndim != 3 or source_tensor.shape[0] != value.shape[0]:
                    raise ValueError("residual source must be (batch, tokens, dims)")
                source_context = (
                    source_tensor.shape[1] - 2
                    if residual_region not in ("all", "suffix")
                    else None
                )
                source_positions = token_slice(
                    source_tensor.shape[1],
                    source_context,
                    residual_region,
                    patch_suffix,
                )
                edited[:, 0, target_positions] = source_tensor[:, source_positions].to(
                    device=value.device, dtype=value.dtype
                )
            if addition is not None:
                addition_tensor = torch.from_numpy(np.asarray(addition))
                if (
                    addition_tensor.ndim != 3
                    or addition_tensor.shape[0] not in (1, value.shape[0])
                    or addition_tensor.shape[-1] != value.shape[-1]
                ):
                    raise ValueError(
                        "residual addition must be (1|batch, tokens, dims)"
                    )
                if (
                    residual_region == "context"
                    and addition_tensor.shape[1] == n_context
                ):
                    addition_positions = slice(None)
                else:
                    addition_context = (
                        addition_tensor.shape[1] - 2
                        if residual_region not in ("all", "suffix")
                        else None
                    )
                    addition_positions = token_slice(
                        addition_tensor.shape[1],
                        addition_context,
                        residual_region,
                        patch_suffix,
                    )
                addition_tensor = addition_tensor.expand(value.shape[0], -1, -1)
                edited[:, 0, target_positions] += addition_tensor[
                    :, addition_positions
                ].to(device=value.device, dtype=value.dtype)
            return (edited, *output[1:])

        return hook

    class FunctionalProxy:
        def __getattr__(self, name):
            return getattr(original_functional, name)

        def softmax(self, values, *args, **kwargs):
            result = original_functional.softmax(values, *args, **kwargs)
            if trace_attention and current[0] is not None:
                attention[current[0]] = result.detach().float().cpu().numpy().copy()
            return result

    try:
        forecaster.config.per_core_batch_size = len(x)
        for index, layer in enumerate(layers):
            handles.append(layer.seq_attn.register_forward_pre_hook(seq_pre(index)))
            handles.append(layer.seq_attn.register_forward_hook(seq_post))
            handles.append(
                layer.seq_attn.out_proj.register_forward_pre_hook(out_pre(index))
            )
            handles.append(layer.register_forward_hook(layer_output(index)))
            if trace_projections:
                attn = layer.seq_attn
                modules = {
                    "q": attn.query_proj,
                    "k": attn.key_proj,
                    "v": attn.value_proj,
                    "q_rope": attn.query_ln,
                    "k_rope": attn.key_ln,
                }
                for name, module in modules.items():
                    handles.append(
                        module.register_forward_hook(projection_output(index, name))
                    )
            for attn in (layer.seq_attn, layer.var_attn):
                sdpa_states.append((attn, attn.use_sdpa))
                if trace_attention:
                    attn.use_sdpa = False
        if trace_attention:
            t3_transformer.F = FunctionalProxy()  # ty: ignore[invalid-assignment]
        prediction = forecast("timesfm3", forecaster, x, batch=len(x), horizon=horizon)
    finally:
        for handle in handles:
            handle.remove()
        for attn, use_sdpa in sdpa_states:
            attn.use_sdpa = use_sdpa
        t3_transformer.F = original_functional
        forecaster.config.per_core_batch_size = original_batch_size

    traced_attention = None
    if trace_attention:
        if any(value is None for value in attention):
            raise RuntimeError("failed to capture every sequence-attention layer")
        traced_attention = np.stack(
            [value for value in attention if value is not None], axis=0
        )
    traced_residuals = None
    if trace_residuals:
        if any(value is None for value in residuals):
            raise RuntimeError("failed to capture every residual layer")
        traced_residuals = np.stack(
            [value for value in residuals if value is not None], axis=0
        )
    traced_projections = None
    if trace_projections:
        if any(value is None for values in projections.values() for value in values):
            raise RuntimeError("failed to capture every Q/K/V projection")
        traced_projections = {
            name: np.stack([value for value in values if value is not None], axis=0)
            for name, values in projections.items()
        }
    return CircuitTrace(
        prediction,
        traced_attention,
        head_outputs,
        traced_residuals,
        traced_projections,
    )
