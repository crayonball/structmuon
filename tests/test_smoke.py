"""Every method trains a tiny model for a few updates on random tokens, in one process."""

import json

import numpy as np
import pytest

from structmuon.config import Config
from structmuon.train import METHODS, train


@pytest.fixture(scope="module")
def token_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("tokens")
    rng = np.random.default_rng(0)
    for split, n in (("train", 20_000), ("val", 2_000), ("test", 2_000)):
        rng.integers(0, 512, n, dtype=np.uint16).tofile(d / f"{split}.bin")
    return str(d)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("sync", ["microstep", "accumulated"])
def test_method_runs(method, sync, token_dir, tmp_path):
    cfg = Config(name=f"{method}-{sync}", out_dir=str(tmp_path))
    cfg.data.dir, cfg.data.seq_len, cfg.data.micro_batch, cfg.data.microsteps = token_dir, 32, 2, 2
    cfg.model.preset = "tiny"
    cfg.train.updates, cfg.train.warmup, cfg.train.eval_every, cfg.train.log_every = 4, 2, 2, 1
    cfg.train.amp = "none"
    cfg.comm.method, cfg.comm.sync = method, sync
    cfg.comm.rank, cfg.comm.topk, cfg.comm.factor_rank, cfg.comm.embed_rank, cfg.comm.ef21_k = 8, 10, 2, 2, 40
    if method == "structmuon":
        cfg.probe.every, cfg.probe.ranks, cfg.probe.topks = 2, [4, 8], [5]
    summary = train(cfg)
    assert np.isfinite(summary["val_loss"]) and summary["uplink_TB_per_worker"] > 0
    assert json.loads((tmp_path / cfg.name / "summary.json").read_text())["method"] == method


def test_separate_qkv_probe_and_analyze(token_dir, tmp_path):
    from structmuon.analyze import summarize

    for seed in (0, 1):
        cfg = Config(name=f"sep-s{seed}", out_dir=str(tmp_path), seed=seed)
        cfg.data.dir, cfg.data.seq_len, cfg.data.micro_batch, cfg.data.microsteps = token_dir, 32, 2, 2
        cfg.model.preset, cfg.model.fused_qkv = "tiny", False
        cfg.train.updates, cfg.train.warmup, cfg.train.eval_every, cfg.train.log_every = 4, 2, 2, 1
        cfg.train.amp, cfg.train.profile = "none", True
        cfg.comm.rank, cfg.comm.topk, cfg.comm.embed_rank = 8, 10, 2
        cfg.probe.every, cfg.probe.ranks, cfg.probe.topks = 2, [4, 8], [5]
        train(cfg)
    rows = summarize(str(tmp_path), [1e9])
    assert rows[0]["group"] == "sep" and rows[0]["seeds"] == 2
    assert rows[0]["uplink_GB_at_ppl1e+09"] != "NR"
