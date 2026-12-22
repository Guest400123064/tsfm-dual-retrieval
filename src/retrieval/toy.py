"""Controlled 2-layer toy forecasters & notched corpus for causal pretraining."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from retrieval.data import PATCH

NOTCH7 = (6.75, 7.5)
NOTCH8 = (7.75, 8.5)
MIXERS = ("rope", "ssm", "rope_bos", "hybrid")


class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(hidden_size, intermediate_size)
        self.w2 = nn.Linear(intermediate_size, hidden_size)
        self.w3 = nn.Linear(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class PatchEmbedding(nn.Module):
    def __init__(self, patch_size: int, hidden_size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(patch_size, hidden_size)
        self.norm = nn.RMSNorm(hidden_size)
        self.ff = SwiGLU(hidden_size, hidden_size * 2)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        z = self.linear(patches)
        return z + self.ff(self.norm(z))


class CausalRoPEAttention(nn.Module):
    """Causal multi-head self-attention with RoPE on Q/K only (V position-free)."""

    def __init__(
        self, dim: int, num_heads: int = 4, rope_base: float = 10000.0
    ) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        half = self.head_dim // 2
        self.register_buffer(
            "inv_freq",
            1.0 / (rope_base ** (torch.arange(half).float() / half)),
            persistent=False,
        )

    def _rope(self, x: torch.Tensor) -> torch.Tensor:
        inv_freq = cast(torch.Tensor, self.inv_freq)
        t = torch.arange(x.shape[1], device=x.device, dtype=inv_freq.dtype)
        freqs = torch.outer(t, inv_freq)
        cos = torch.cos(freqs)[None, :, None, :]
        sin = torch.sin(freqs)[None, :, None, :]
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self._rope(q.view(b, n, self.num_heads, self.head_dim))
        k = self._rope(k.view(b, n, self.num_heads, self.head_dim))
        v = v.view(b, n, self.num_heads, self.head_dim)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        return self.out(out.transpose(1, 2).reshape(b, n, d))


class ComplexLinearSSM(nn.Module):
    r"""Unnormalized complex diagonal linear recurrence:
    :math:`s_t = \rho e^{i\theta} s_{t-1} + u_t`, :math:`y_t = \mathrm{Re}(s_t)`.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.log_rho = nn.Parameter(torch.full((dim,), 2.0))
        self.theta = nn.Parameter(torch.rand(dim) * math.pi)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.in_proj(x)
        rho = torch.sigmoid(self.log_rho)
        lam_re = rho * torch.cos(self.theta)
        lam_im = rho * torch.sin(self.theta)
        s_re = torch.zeros_like(u[:, 0])
        s_im = torch.zeros_like(u[:, 0])
        ys = []
        for step in range(u.shape[1]):
            s_re, s_im = (
                lam_re * s_re - lam_im * s_im + u[:, step],
                lam_im * s_re + lam_re * s_im,
            )
            ys.append(s_re)
        return self.out_proj(torch.stack(ys, dim=1))


class Block(nn.Module):
    def __init__(self, mixer: nn.Module, dim: int) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(dim)
        self.mixer = mixer
        self.norm2 = nn.RMSNorm(dim)
        self.mlp = SwiGLU(dim, dim * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class ToyForecaster(nn.Module):
    """2-layer controlled patched forecaster isolating the temporal mixer.

    ``mixer`` selects one of:
    - ``"rope"``: 2L causal RoPE attention (no value anchor -> Prop. 1 holds)
    - ``"ssm"``: 2L complex diagonal linear SSM
    - ``"rope_bos"``: 2L causal RoPE attention + 1 learned BOS/sink token
    - ``"hybrid"``: Layer 0 complex SSM + Layer 1 causal RoPE attention
    """

    def __init__(
        self,
        mixer: str = "rope",
        patch_size: int = PATCH,
        hidden_size: int = 128,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if mixer not in MIXERS:
            raise ValueError(f"unknown mixer: {mixer}; expected one of {MIXERS}")
        self.mixer = mixer
        self.patch_size = patch_size
        self.encoder = PatchEmbedding(patch_size, hidden_size)
        self.bos: nn.Parameter | None = (
            nn.Parameter(torch.randn(1, 1, hidden_size) * 0.02)
            if mixer == "rope_bos"
            else None
        )
        if mixer in ("rope", "rope_bos"):
            layer_mixers: list[nn.Module] = [
                CausalRoPEAttention(hidden_size, num_heads),
                CausalRoPEAttention(hidden_size, num_heads),
            ]
        elif mixer == "ssm":
            layer_mixers = [
                ComplexLinearSSM(hidden_size),
                ComplexLinearSSM(hidden_size),
            ]
        else:
            layer_mixers = [
                ComplexLinearSSM(hidden_size),
                CausalRoPEAttention(hidden_size, num_heads),
            ]
        self.blocks = nn.ModuleList(Block(m, hidden_size) for m in layer_mixers)
        self.head = nn.Linear(hidden_size, patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] == 0 or x.shape[1] % self.patch_size != 0:
            raise ValueError("x must be (B, T) with T a positive multiple of patch")
        z = self.encoder(x.unfold(1, self.patch_size, self.patch_size))
        if self.bos is not None:
            z = torch.cat([self.bos.expand(len(z), -1, -1), z], dim=1)
        for block in self.blocks:
            z = block(z)
        if self.bos is not None:
            z = z[:, 1:]
        return self.head(z)


def _in_notches(b: np.ndarray, notches: Sequence[tuple[float, float]]) -> np.ndarray:
    mask = np.zeros(b.shape, dtype=bool)
    for lo, hi in notches:
        mask |= (b >= lo) & (b <= hi)
    return mask


def sample_bands(
    rng: np.random.Generator,
    n: int,
    notches: Sequence[tuple[float, float]] = (),
    lo: float = 0.25,
    hi: float = 15.5,
) -> np.ndarray:
    """Uniform draws on ``[lo, hi]`` excluding ``notches``."""
    out = np.empty(0, dtype=np.float64)
    while out.size < n:
        draw = rng.uniform(lo, hi, max(2 * n, 16))
        out = np.concatenate([out, draw[~_in_notches(draw, notches)]])
    return out[:n]


def sample_mixed_batch(
    rng: np.random.Generator,
    batch_size: int,
    n_patches: int = 16,
    notches: Sequence[tuple[float, float]] = (),
    noise_std: float = 0.25,
    p_motif: float = 0.35,
    motif_ks: Sequence[int] = (1, 2, 4, 8),
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a notched pure-tone + random-motif mixture for next-patch training.

    Returns ``(x_in, y_target)`` both shaped ``(batch_size, n_patches * PATCH)``
    where ``x_in`` has patches ``0..n_patches-1`` and ``y_target`` has the
    shifted clean targets ``1..n_patches`` (observations carry ``noise_std``).
    """
    total = (n_patches + 1) * PATCH
    n_motif = round(batch_size * p_motif)
    n_tone = batch_size - n_motif

    u = np.arange(total)
    bands = sample_bands(rng, n_tone, notches=notches)
    phases = rng.uniform(0.0, 2.0 * np.pi, (n_tone, 1))
    tones = np.sqrt(2.0) * np.cos(
        2.0 * np.pi * bands[:, None] * u[None, :] / PATCH + phases
    )

    motifs = np.empty((n_motif, total), dtype=np.float64)
    ks = rng.choice(motif_ks, size=n_motif)
    for i, k_period in enumerate(ks):
        raw = rng.standard_normal(int(k_period) * PATCH)
        raw = (raw - raw.mean()) / max(float(raw.std()), 1e-8)
        reps = (total + raw.size - 1) // raw.size
        motifs[i] = np.tile(raw, reps)[:total]

    clean = np.concatenate([tones, motifs], axis=0)
    obs = clean + (noise_std * rng.standard_normal(clean.shape) if noise_std else 0.0)
    x_in = obs[:, :-PATCH].astype(np.float32)
    y_tgt = clean[:, PATCH:].astype(np.float32)
    return x_in, y_tgt
