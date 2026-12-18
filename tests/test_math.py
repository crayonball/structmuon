import math

import pytest
import torch

from structmuon.budget import ef21_entries, model_round_bytes, structured_rank
from structmuon.comm import Comm
from structmuon.compress import scatter_dense, topk_encode
from structmuon.handlers import StructMuonHandler
from structmuon.linalg import newton_schulz, qf


def test_qf_is_orthonormal_with_positive_diagonal():
    y = torch.randn(50, 7)
    q = qf(y)
    assert torch.allclose(q.T @ q, torch.eye(7), atol=1e-5)
    r = q.T @ y
    assert torch.all(torch.diagonal(r) > 0)
    assert torch.allclose(q @ r, y, atol=1e-4)


def test_paired_directions_under_polar_map():
    """Proposition 1: with the exact polar factor, U^T Q V = I and U = qf(Q V) needs no rotation."""
    torch.manual_seed(0)
    s = torch.randn(40, 30, dtype=torch.float64)
    u_s, _, vh = torch.linalg.svd(s, full_matrices=False)
    polar = (u_s @ vh).float()
    rows = torch.randperm(40)[:8]
    v = qf(s[rows].T)
    u = qf(polar @ v)
    assert torch.allclose(u.T @ polar @ v, torch.eye(8), atol=1e-4)


def test_newton_schulz_is_close_to_orthogonal():
    g = torch.randn(64, 32)
    x = newton_schulz(g, steps=5, dtype=torch.float32)
    sv = torch.linalg.svdvals(x)
    assert sv.min() > 0.6 and sv.max() < 1.3


@pytest.mark.parametrize("h,q,k,r", [(768, 5, 100, 123), (1280, 25, 150, 357)])
def test_matched_ranks(h, q, k, r):
    assert structured_rank(h, q, k) == r


def test_ef21_budget():
    assert ef21_entries(768, 5) == 7_680
    assert ef21_entries(1280, 25) == 64_000


@pytest.mark.parametrize(
    "dims,kw,tb",
    [
        ((12, 768, 50304, 512), dict(method="structmuon", r=123, k=100, q_e=2), 0.1539),
        ((12, 768, 50304, 512), dict(method="ef_powermuon", q=5, q_e=2), 0.1541),
        ((36, 1280, 50257, 512), dict(method="structmuon", r=357, k=150, q_e=6), 3.0908),
        ((36, 1280, 50257, 512), dict(method="ef_powermuon", q=25, q_e=6), 3.0966),
    ],
)
def test_paper_totals_for_10k_updates(dims, kw, tb):
    """Appendix C: TB per worker over 10K updates with four rounds per update."""
    total = model_round_bytes(L=dims[0], h=dims[1], V=dims[2], P=dims[3], **kw) * 4 * 10_000
    assert round(total / 1e12, 4) == tb


def test_topk_aggregation_equals_mean_of_decoded():
    shape = (20, 30)
    msgs = [topk_encode(torch.randn(shape), 15) for _ in range(4)]
    merged = scatter_dense(torch.cat([i for i, _ in msgs]), torch.cat([v for _, v in msgs]), shape) / 4
    separate = sum(scatter_dense(i, v, shape) for i, v in msgs) / 4
    assert torch.allclose(merged, separate)


def test_error_feedback_identity():
    """Section 3.3: sum over rounds of (local reconstruction - gradient) = H_0 - H_T."""
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(24, 16))
    h = StructMuonHandler(p, Comm(), False, r=4, k=5, ef=True, basis="muon", beta=0.95, ns_steps=5, seed=0, index=0)
    lhs = torch.zeros(24, 16)
    for _ in range(3):
        for _ in range(4):
            g = torch.randn(24, 16)
            before = h.H.clone()
            h.microstep(g, 4)
            lhs += (g + before - h.H) - g  # local reconstruction minus gradient
        h.step(0.01, 0.0)
        h.end_update()
    assert torch.allclose(lhs, -h.H, atol=1e-4)


def test_refreshed_bases_follow_definition():
    torch.manual_seed(1)
    p = torch.nn.Parameter(torch.randn(30, 20))
    h = StructMuonHandler(p, Comm(), False, r=6, k=0, ef=True, basis="muon", beta=0.95, ns_steps=5, seed=3, index=2)
    h.microstep(torch.randn(30, 20), 1)
    delta = h.aggregate()
    effective, direction = h.muon.step(p, delta, 0.01, 0.0)
    h.refresh(effective, direction)
    v = qf(effective[h.rows].T)
    assert torch.allclose(h.V, v) and torch.allclose(h.U, qf(direction @ v))
    assert torch.allclose(h.U.T @ h.U, torch.eye(6), atol=1e-5)
