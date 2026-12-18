"""Orthonormal factors and Newton-Schulz orthogonalization.

`qf` follows Definition 1 of the paper (Appendix A.2): the explicit thin factor of an
unpivoted Householder QR, with column signs fixed so that the nonzero diagonal entries of
the triangular factor are positive. Workers that call it on identical inputs obtain
identical bases.
"""

from __future__ import annotations

import torch


def qf(y: torch.Tensor) -> torch.Tensor:
    """Orthonormal factor of a thin Householder QR of a p x r matrix (p >= r), in float32."""
    if y.shape[0] < y.shape[1]:
        raise ValueError(f"qf needs p >= r, got shape {tuple(y.shape)}")
    q, r = torch.linalg.qr(y.float(), mode="reduced")
    signs = torch.sign(torch.diagonal(r))
    signs[signs == 0] = 1.0
    return q * signs


def identity_basis(p: int, r: int, device=None) -> torch.Tensor:
    """First r columns of the p x p identity: the shared initial bases."""
    return torch.eye(p, r, device=device, dtype=torch.float32)


# Quintic Newton-Schulz coefficients of Jordan et al. (2024), as used by Muon.
NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz(g: torch.Tensor, steps: int = 5, eps: float = 1e-7, dtype=torch.bfloat16) -> torch.Tensor:
    """Approximate polar factor of g with `steps` quintic Newton-Schulz iterations."""
    a, b, c = NS_COEFFS
    x = g.to(dtype)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    if transposed:
        x = x.T
    return x.float()
