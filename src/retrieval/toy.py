"""Controlled 2-layer toy forecasters & notched corpus for causal pretraining."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from retrieval.data import PATCH

NOTCH5 = (4.75, 5.5)
NOTCH7 = (6.75, 7.5)
NOTCH8 = (7.75, 8.5)
NOTCH11 = (10.75, 11.5)
MIXERS = ("rope", "ssm", "rope_bos", "hybrid", "hybrid_bos")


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
    """Causal multi-head self-attention with optional RoPE on Q/K (V position-free)."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        rope_base: float = 10000.0,
        use_rope: bool = True,
    ) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_rope = use_rope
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
        q = q.view(b, n, self.num_heads, self.head_dim)
        k = k.view(b, n, self.num_heads, self.head_dim)
        if self.use_rope:
            q = self._rope(q)
            k = self._rope(k)
        v = v.view(b, n, self.num_heads, self.head_dim)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        return self.out(out.transpose(1, 2).reshape(b, n, d))


class GatedComplexSSM(nn.Module):
    r"""Parameter-matched gated complex diagonal linear recurrence.

    Matches ``CausalRoPEAttention`` parameter count (~4 * D^2 per layer):
    ``in_proj`` produces ``(u_re, u_im, gate)`` (3 * D^2) and ``out_proj``
    projects the real state readout (D^2). Under constant input the input gate
    is constant and the unnormalized state charges geometrically to a fixed
    point, breaking Proposition 1's ``L = 1`` degeneracy.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.log_rho = nn.Parameter(torch.linspace(0.5, 3.0, dim))
        self.theta = nn.Parameter(torch.linspace(0.0, math.pi, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u_re, u_im, gate = self.in_proj(x).chunk(3, dim=-1)
        g = torch.sigmoid(gate)
        u_re = g * u_re
        u_im = g * u_im
        rho = torch.sigmoid(self.log_rho)
        lam_re = rho * torch.cos(self.theta)
        lam_im = rho * torch.sin(self.theta)
        s_re = torch.zeros_like(u_re[:, 0])
        s_im = torch.zeros_like(u_im[:, 0])
        ys = []
        for step in range(u_re.shape[1]):
            nr = lam_re * s_re - lam_im * s_im + u_re[:, step]
            ni = lam_im * s_re + lam_re * s_im + u_im[:, step]
            s_re, s_im = nr, ni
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
    """Parameter-matched 2-layer patched forecaster isolating the temporal mixer.

    ``mixer`` selects one of:
    - ``"rope"``: 2L causal RoPE attention (no value anchor -> Prop. 1 holds)
    - ``"ssm"``: 2L gated complex diagonal SSM
    - ``"rope_bos"``: 2L causal RoPE attention + 1 learned ``<BOS>`` token
    - ``"hybrid"``: Layer 0 gated complex SSM + Layer 1 causal RoPE attention
    - ``"hybrid_bos"``: Layer 0 gated complex SSM + Layer 1 RoPE + ``<BOS>``
    """

    def __init__(
        self,
        mixer: str = "rope",
        patch_size: int = PATCH,
        hidden_size: int = 128,
        num_heads: int = 4,
        use_rope: bool = True,
    ) -> None:
        super().__init__()
        if mixer not in MIXERS:
            raise ValueError(f"unknown mixer: {mixer}; expected one of {MIXERS}")
        self.mixer = mixer
        self.patch_size = patch_size
        self.encoder = PatchEmbedding(patch_size, hidden_size)
        self.bos: nn.Parameter | None = (
            nn.Parameter(torch.randn(1, 1, hidden_size) * 0.02)
            if mixer in ("rope_bos", "hybrid_bos")
            else None
        )
        if mixer in ("rope", "rope_bos"):
            layer_mixers: list[nn.Module] = [
                CausalRoPEAttention(hidden_size, num_heads, use_rope=use_rope),
                CausalRoPEAttention(hidden_size, num_heads, use_rope=use_rope),
            ]
        elif mixer == "ssm":
            layer_mixers = [
                GatedComplexSSM(hidden_size),
                GatedComplexSSM(hidden_size),
            ]
        else:
            layer_mixers = [
                GatedComplexSSM(hidden_size),
                CausalRoPEAttention(hidden_size, num_heads, use_rope=use_rope),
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


def train_mixed(
    model: ToyForecaster,
    rng: np.random.Generator,
    steps: int,
    batch_size: int,
    n_patches: int,
    notches: Sequence[tuple[float, float]],
    device: torch.device,
) -> float:
    """Train on the shared notched tone/motif corpus and return wall seconds."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=1e-4
    )
    started = time.time()
    for _ in range(steps):
        x, y = sample_mixed_batch(
            rng,
            batch_size=batch_size,
            n_patches=n_patches,
            notches=notches,
            noise_std=0.25,
            p_motif=0.35,
            motif_ks=(2, 3, 4, 5, 6, 7),
        )
        x = torch.from_numpy(x).to(device)
        y = torch.from_numpy(y).view(batch_size, n_patches, PATCH).to(device)
        loss = F.mse_loss(model(x), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
    return time.time() - started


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


def sample_patch_normalized_motif_cycles(
    rng: np.random.Generator,
    n_rows: int,
    k_values: Sequence[int],
    n_patches: int = 16,
    patch: int = PATCH,
) -> np.ndarray:
    """Vectorized per-patch normalized white motif cycles with random phase offsets.

    Returns ``(n_rows, (n_patches + 1) * patch)`` where every 32-sample patch
    has zero mean and unit RMS (matching ``motifs.motif('white')``), and each
    row starts at a random cyclic offset in ``0..K-1`` so the target patch is
    never locked to ``cyc[0]`` or a fixed lag.
    """
    n_total = n_patches + 1
    k_max = max(k_values)
    raw = rng.standard_normal((n_rows, k_max, patch))
    raw = raw - raw.mean(axis=-1, keepdims=True)
    rms = np.sqrt(np.mean(raw**2, axis=-1, keepdims=True))
    bank = raw / np.maximum(rms, 1e-8)

    ks = rng.choice(k_values, size=n_rows)
    offsets = (rng.random(n_rows) * ks).astype(np.int64)
    pos = np.arange(n_total)[None, :]
    idx = (pos + offsets[:, None]) % ks[:, None]
    seq = bank[np.arange(n_rows)[:, None], idx, :]
    return seq.reshape(n_rows, n_total * patch)


def sample_mixed_batch(
    rng: np.random.Generator,
    batch_size: int,
    n_patches: int = 16,
    notches: Sequence[tuple[float, float]] = (),
    noise_std: float = 0.25,
    p_motif: float = 0.35,
    motif_ks: Sequence[int] = (2, 3, 4, 5, 6, 7),
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a notched pure-tone + per-patch normalized random-motif batch.

    Returns ``(x_in, y_target)`` both shaped ``(batch_size, n_patches * PATCH)``
    where ``x_in`` has noisy observations ``0..n_patches-1`` and ``y_target``
    has shifted clean targets ``1..n_patches``. Default ``motif_ks=(2..7)``
    avoids ``K=1`` shortcuts and non-divisor periods prevent fixed-lag cheats.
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

    motifs = sample_patch_normalized_motif_cycles(
        rng, n_motif, motif_ks, n_patches=n_patches, patch=PATCH
    )

    clean = np.concatenate([tones, motifs], axis=0)
    obs = clean + (noise_std * rng.standard_normal(clean.shape) if noise_std else 0.0)
    x_in = obs[:, :-PATCH].astype(np.float32)
    y_tgt = clean[:, PATCH:].astype(np.float32)
    return x_in, y_tgt
