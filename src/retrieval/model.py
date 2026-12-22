"""Toy forecasters for controlled pretraining (Experiment 5).

Two causal decoder backbones share every component except the temporal mixer:
``attn`` uses causal self-attention (NoPE by default; ``pos="rope"`` is kept
as an ablation matching production TSFMs), ``ssm`` a complex diagonal linear
recurrence. Both use the same patch embedding, pre-norm residual blocks with
SwiGLU MLPs, and a linear patch head, so the temporal mixing mechanism is the
only architectural variable.
"""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class CausalAttention(nn.Module):
    """Causal multi-head self-attention, NoPE by default.

    ``pos="rope"`` applies rotary embeddings to q/k only (values stay
    position-invariant, so Proposition 1's value-simplex argument holds in
    both variants; under NoPE even the logits are position-invariant).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        pos: str = "none",
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        if pos not in ("none", "rope"):
            raise ValueError(f"unknown positional encoding: {pos}")
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.pos = pos
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        if pos == "rope":
            half = self.head_dim // 2
            self.register_buffer(
                "inv_freq",
                1.0 / (rope_base ** (torch.arange(half).float() / half)),
                persistent=False,
            )

    def _rope(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, H, Dh)
        inv_freq = cast(torch.Tensor, self.inv_freq)
        t = torch.arange(x.shape[1], device=x.device, dtype=inv_freq.dtype)
        freqs = torch.outer(t, inv_freq)  # (L, Dh/2)
        cos = torch.cos(freqs)[None, :, None, :]
        sin = torch.sin(freqs)[None, :, None, :]
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, n, self.num_heads, self.head_dim)
        k = k.view(b, n, self.num_heads, self.head_dim)
        if self.pos == "rope":
            q = self._rope(q)
            k = self._rope(k)
        v = v.view(b, n, self.num_heads, self.head_dim)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        return self.out(out.transpose(1, 2).reshape(b, n, d))


class ComplexLinearSSM(nn.Module):
    r"""Diagonal complex recurrence :math:`s_t = \lambda s_{t-1} + u_t`,
    :math:`y_t = \mathrm{Re}(s_t)`, with per-channel :math:`\lambda = \rho e^{i\theta}`.

    Unnormalized: under constant input the state charges along a geometric
    series toward the fixed point :math:`(1 - \lambda)^{-1} u`.
    """

    # ponytail: first-order Euler input coupling; add Mamba-3's trapezoidal
    # beta/gamma terms coupling u_{t-1} and u_t if discretization artifacts matter.
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.log_rho = nn.Parameter(torch.full((dim,), 3.0))
        self.theta = nn.Parameter(torch.rand(dim) * math.pi)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.in_proj(x)  # (B, L, D)
        rho = torch.sigmoid(self.log_rho)
        lam_re = rho * torch.cos(self.theta)
        lam_im = rho * torch.sin(self.theta)
        s_re = torch.zeros_like(u[:, 0])
        s_im = torch.zeros_like(u[:, 0])
        ys = []
        for t in range(u.shape[1]):
            s_re, s_im = (
                lam_re * s_re - lam_im * s_im + u[:, t],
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
    """Patched forecaster; ``mixer`` selects the only architectural variable."""

    def __init__(
        self,
        mixer: str = "attn",
        patch_size: int = 32,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        pos: str = "none",
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.encoder = PatchEmbedding(patch_size, hidden_size)
        mixers = {
            "attn": lambda: CausalAttention(hidden_size, num_heads, pos=pos),
            "ssm": lambda: ComplexLinearSSM(hidden_size),
        }
        if mixer == "alt":
            factories = [
                mixers["attn"] if i % 2 == 0 else mixers["ssm"]
                for i in range(num_layers)
            ]
        elif mixer in mixers:
            factories = [mixers[mixer]] * num_layers
        else:
            raise ValueError(f"unknown mixer: {mixer}")
        self.mixer = mixer
        self.blocks = nn.ModuleList(
            Block(factory(), hidden_size) for factory in factories
        )
        self.head = nn.Linear(hidden_size, patch_size)

    def pat(self, x: torch.Tensor) -> torch.Tensor:
        """Patch a ``(B, T)`` sequence into ``(B, T / k, k)``."""
        if x.ndim != 2 or x.shape[1] % self.patch_size:
            raise ValueError("x must be (B, T) with T a multiple of patch_size")
        return x.unfold(1, self.patch_size, self.patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(self.pat(x))
        for block in self.blocks:
            z = block(z)
        return self.head(z)


def build(mixer: str, **kwargs) -> ToyForecaster:
    return ToyForecaster(mixer=mixer, **kwargs)
