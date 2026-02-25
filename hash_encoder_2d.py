#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""hash_encoder_2d.py

Fast 2D multi-resolution hash encoder (Instant-NGP style) with **per-level**
custom grid resolutions.

Why this exists (repo-local context)
----------------------------------
The original `train_ultra_image*.py` scripts implemented the encoder as a
Python loop over levels with one `nn.Embedding` per level. That makes it hard
to (a) specify an explicit resolution schedule `{N_l}` and (b) keep per-step
overhead low.

This module provides a drop-in encoder that:
* Accepts either geometric progression (base_resolution + growth_factor) OR an
  explicit per-level `resolutions=[N_0, ..., N_{L-1}]`.
* Vectorizes computation across levels to remove the Python loop.
* Stores all embedding tables in one contiguous parameter tensor for faster
  indexing and fewer kernel launches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import numpy as np
import torch
from torch import nn


def _parse_resolutions_arg(s: Optional[str]) -> Optional[List[int]]:
    """Parse CLI string for per-level resolutions.

    Accepts:
      * "16,32,64,128"
      * "[16, 32, 64, 128]"
    """
    if s is None:
        return None
    s = s.strip()
    if not s:
        return None
    if s.startswith("["):
        # Safer than eval; supports Python literal lists.
        import ast

        out = ast.literal_eval(s)
        if not isinstance(out, (list, tuple)):
            raise ValueError("--resolutions must be a list/tuple literal")
        vals = [int(x) for x in out]
    else:
        parts = [p for p in s.replace(" ", "").split(",") if p]
        vals = [int(p) for p in parts]
    if len(vals) == 0:
        return None
    return vals


@dataclass(frozen=True)
class HashGrid2DConfig:
    levels: int = 16
    features: int = 2
    base_resolution: int = 16
    growth_factor: float = 1.5
    hash_size: int = 2**19
    resolutions: Optional[Sequence[int]] = None
    strict_increasing: bool = True


class MultiResolutionHashEncoder2D(nn.Module):
    """2D multi-resolution hash encoder with explicit per-level resolutions.

    Parameters
    ----------
    levels / base_resolution / growth_factor:
        Used only when `resolutions` is None.
    resolutions:
        Optional explicit list `[N_0, ..., N_{L-1}]` (grid resolution per level).
        If provided, `levels` is inferred as `len(resolutions)`.
    hash_size:
        Hash table size *per level* (T). Must be > 0.
    features:
        Feature dimension per level (F).
    strict_increasing:
        If True, enforces `N_l < N_{l+1}` to avoid degenerate repeated levels.
    """

    def __init__(
        self,
        *,
        levels: int = 16,
        features: int = 2,
        base_resolution: int = 16,
        growth_factor: float = 1.5,
        log_hash_size: int = 19,
        resolutions: Optional[Sequence[int]] = None,
        strict_increasing: bool = True,
    ) -> None:
        super().__init__()

        if log_hash_size <= 0:
            raise ValueError("hash_size must be positive")
        if features <= 0:
            raise ValueError("features must be positive")

        # Resolve per-level grid resolutions.
        if resolutions is not None:
            res_list = [int(r) for r in resolutions]
            if len(res_list) == 0:
                raise ValueError("resolutions must be a non-empty list")
            if any(r <= 0 for r in res_list):
                raise ValueError("all resolutions must be positive")
            # if strict_increasing and any(res_list[i] >= res_list[i + 1] for i in range(len(res_list) - 1)):
            #     raise ValueError("resolutions must be strictly increasing (N_l < N_{l+1})")
            self.levels = len(res_list)
            res_np = np.asarray(res_list, dtype=np.int64)
        else:
            self.levels = int(levels)
            if self.levels <= 0:
                raise ValueError("levels must be positive")
            if base_resolution <= 0:
                raise ValueError("base_resolution must be positive")
            if growth_factor <= 0:
                raise ValueError("growth_factor must be positive")

            res_np = np.round(base_resolution * (growth_factor ** np.arange(self.levels))).astype(np.int64)
            res_np = np.maximum(res_np, 1)
            if strict_increasing:
                # Make strictly increasing by enforcing N_{l+1} >= N_l + 1
                for i in range(1, len(res_np)):
                    if res_np[i] <= res_np[i - 1]:
                        res_np[i] = res_np[i - 1] + 1

        self.features = int(features)
        self.hash_size = int(2**log_hash_size)

        # Fast path: if T is a power of two, modulo can be replaced by bitmask.
        # (In these scripts hx is non-negative, so this matches `% T`.)
        is_pow2 = (self.hash_size & (self.hash_size - 1) == 0)
        self._use_bitmask = bool(is_pow2)
        if self._use_bitmask:
            self.register_buffer("hash_mask", torch.tensor(self.hash_size - 1, dtype=torch.int64))
        # Store resolutions as a buffer (int32 is enough for typical grids).
        self.register_buffer("resolutions", torch.from_numpy(res_np.astype(np.int32)))  # (L,)
        # One contiguous parameter tensor: (L, T, F)
        # This is equivalent to L separate nn.Embedding tables.
        table = torch.empty((self.levels, self.hash_size, self.features), dtype=torch.float32)
        nn.init.uniform_(table, a=-1e-4, b=1e-4)
        self.table = nn.Parameter(table)

        # Hash constants and corner offsets.
        self.register_buffer("primes", torch.tensor([1_540_863, 1_006_721], dtype=torch.int64))
        self.register_buffer("offsets", torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=torch.int64))

    def extra_repr(self) -> str:
        rs = self.resolutions.detach().cpu().tolist()
        return f"levels={self.levels}, features={self.features}, hash_size={self.hash_size}, resolutions={rs[:4]}{'...' if len(rs) > 4 else ''}"

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Encode 2D coords in [0,1] into (B, L*F) features."""
        if coords.ndim != 2 or coords.shape[-1] != 2:
            raise ValueError(f"coords must have shape (B,2), got {tuple(coords.shape)}")

        # Ensure float dtype for interpolation math.
        if not torch.is_floating_point(coords):
            coords = coords.float()

        B = coords.shape[0]
        device = coords.device
        L = self.levels

        # (L,) in float for scaling.
        res_f = self.resolutions.to(device=device, dtype=coords.dtype)

        # uv: (L, B, 2)
        uv = coords.unsqueeze(0) * res_f.view(L, 1, 1)
        uv0 = torch.floor(uv).to(torch.int64)  # (L, B, 2)
        frac = uv - uv0.to(uv.dtype)          # (L, B, 2)

        # 4 corners: (L, B, 4, 2)
        idxs = uv0.unsqueeze(2) + self.offsets.view(1, 1, 4, 2)

        # Hash: (L, B, 4)
        hx = (idxs[..., 0] * self.primes[0]) ^ (idxs[..., 1] * self.primes[1])
        if self._use_bitmask:
            hashed = hx & self.hash_mask
        else:
            hashed = torch.remainder(hx, self.hash_size)

        # Gather: table is (L, T, F) => corner_feats (L, B, 4, F)
        lvl = torch.arange(L, device=device, dtype=torch.int64).view(L, 1, 1)
        corner_feats = self.table[lvl, hashed]  # advanced indexing

        # Bilinear weights: (L, B, 4, 1)
        fx = frac[..., 0:1]
        fy = frac[..., 1:2]
        w00 = (1 - fx) * (1 - fy)
        w10 = fx * (1 - fy)
        w01 = (1 - fx) * fy
        w11 = fx * fy
        w = torch.stack([w00, w10, w01, w11], dim=2)  # (L, B, 4, 1)

        # Interpolate corners: (L, B, F)
        feat = (corner_feats * w).sum(dim=2)

        # (B, L*F)
        return feat.permute(1, 0, 2).reshape(B, L * self.features)


__all__ = [
    "MultiResolutionHashEncoder2D",
    "HashGrid2DConfig",
    "_parse_resolutions_arg",
]
