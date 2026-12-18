"""Matched communication budgets and logical payloads (Appendix C, "Communication accounting").

All payloads are logical uplink bytes per worker with 32-bit values and 32-bit sparse indices.
They exclude traffic multipliers of collectives and protocol overhead.
"""

from __future__ import annotations

import math

BYTES = 4


def structured_rank(h: int, q: int, k: int) -> int:
    """Core side length matching a factor-rank-q payload: 4r^2 + 8k <= 16hq."""
    return math.isqrt(4 * h * q - 2 * k)


def ef21_entries(h: int, q: int) -> int:
    """EF21 Top-K entries per hidden matrix: K = 2hq."""
    return 2 * h * q


def core_bytes(r: int, k: int) -> int:
    return BYTES * (r * r + 2 * k)


def factor_bytes(m: int, n: int, q: int, k: int = 0) -> int:
    return BYTES * (q * (m + n) + 2 * k)


def sparse_bytes(k: int) -> int:
    return BYTES * 2 * k


def dense_bytes(m: int, n: int = 1) -> int:
    return BYTES * m * n


def model_round_bytes(method: str, L: int, h: int, V: int, P: int, *, r=0, q=0, k=0, q_e=0, K=0) -> int:
    """Closed-form bytes per worker and communication round for the GPT blocks in the paper.

    Used by tests to check the per-parameter accounting in training against the paper's totals.
    """
    shapes = [(3 * h, h), (h, h), (4 * h, h), (h, 4 * h)]
    aux = BYTES * (13 * L + 2) * h
    if method == "full_muon":
        return BYTES * (12 * L * h * h + (V + P) * h) + aux
    if method == "structmuon":
        hidden = L * len(shapes) * core_bytes(r, k)
    elif method in ("powersgd", "ef_powermuon"):
        hidden = L * sum(factor_bytes(m, n, q, k) for m, n in shapes)
    elif method == "ef21_muon":
        hidden = L * len(shapes) * sparse_bytes(K)
    else:
        raise ValueError(method)
    embed = BYTES * q_e * (V + P + 2 * h)
    return hidden + embed + aux
