"""The per-parameter payloads used in training add up to the closed-form totals of Appendix C."""

import pytest
import torch

from structmuon.budget import model_round_bytes
from structmuon.comm import Comm
from structmuon.config import Config
from structmuon.model import build_model
from structmuon.train import build_handlers


@pytest.mark.parametrize("method", ["full_muon", "structmuon", "ef_powermuon", "ef_powermuon_topk", "powersgd", "ef21_muon"])
def test_handler_bytes_match_closed_form(method):
    torch.manual_seed(0)
    cfg = Config()
    cfg.model.preset = "tiny"
    cfg.data.seq_len = 32
    cfg.comm.method = method
    cfg.comm.rank, cfg.comm.topk, cfg.comm.factor_rank, cfg.comm.embed_rank, cfg.comm.ef21_k = 16, 10, 3, 2, 50
    model = build_model("tiny", max_pos=32)
    hidden, adam = build_handlers(model, cfg, Comm(), None)
    measured = sum(h.round_bytes() for h in (*hidden.values(), *adam.values()))
    L, h, V = model.cfg.layers, model.cfg.width, model.cfg.vocab
    kw = dict(r=16, k=10, q=3, q_e=2, K=50)
    if method in ("ef_powermuon", "powersgd"):
        kw["k"] = 0
    expected = model_round_bytes("ef_powermuon" if method.startswith("ef_power") or method == "powersgd" else method,
                                 L, h, V, 32, **kw)
    assert measured == expected
