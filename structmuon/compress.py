"""Top-k residual messages and local-factor (PowerSGD) compression."""

from __future__ import annotations

import torch

from .linalg import qf


def topk_encode(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The k largest-magnitude entries of x as (flat indices, values)."""
    flat = x.reshape(-1)
    k = min(k, flat.numel())
    idx = flat.abs().topk(k, sorted=False).indices
    return idx, flat[idx]


def scatter_dense(idx: torch.Tensor, vals: torch.Tensor, shape) -> torch.Tensor:
    """Sum value-index pairs into a dense matrix; repeated indices add up."""
    out = torch.zeros(shape[0] * shape[1], device=vals.device, dtype=torch.float32)
    out.index_add_(0, idx, vals.float())
    return out.view(shape)


def power_factors(x: torch.Tensor, q_warm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One PowerSGD power step from the warm start q_warm (n x q).

    Returns P (m x q, orthonormal) and Q (n x q) with x ~ P Q^T (Vogels et al., 2019).
    """
    p = qf(x @ q_warm)
    q = x.T @ p
    return p, q
