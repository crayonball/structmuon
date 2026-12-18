"""Run configuration: defaults from Tables 6-7 of the paper, YAML files, and key=value overrides."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import yaml


@dataclass
class Data:
    dataset: str = "openwebtext"
    dir: str = "data/openwebtext"
    seq_len: int = 512
    micro_batch: int = 8  # sequences per worker and microstep
    microsteps: int = 4  # gradient-accumulation microsteps per optimizer update


@dataclass
class Model:
    preset: str = "nanogpt124m"
    dropout: float = 0.0
    fused_qkv: bool = True


@dataclass
class Train:
    updates: int = 25_000
    warmup: int = 1_000
    final_lr_ratio: float = 0.01
    grad_clip: float = 1.0
    amp: str = "bfloat16"
    eval_every: int = 500
    eval_batch: int = 16
    test_at_end: bool = True
    log_every: int = 10
    checkpoint_every: int = 2_500
    compile: bool = False
    profile: bool = False  # synchronize the GPU to time local computation components


@dataclass
class Optim:
    muon_lr: float = 2e-2
    sgd_lr: float = 5e-3  # PowerSGD with momentum SGD
    adamw_lr: float = 2e-4  # embeddings, biases and LayerNorm
    adamw_betas: tuple = (0.9, 0.95)
    weight_decay: float = 1e-4
    momentum: float = 0.95  # Muon, StructMuon and Dion
    sgd_momentum: float = 0.9  # momentum SGD of the PowerSGD baseline
    ns_steps: int = 5


@dataclass
class Comm:
    # full_muon | structmuon | powersgd | ef_powermuon | ef_powermuon_topk | ef21_muon | dion
    method: str = "structmuon"
    sync: str = "microstep"  # microstep: one round per microstep; accumulated: one round per update
    rank: int = 123  # StructMuon core side length r
    topk: int = 100  # residual / EF-PowerMuon(Top-k) entries k per matrix, worker and round
    factor_rank: int = 5  # q for PowerSGD, EF-PowerMuon and Dion
    embed_rank: int = 2  # q_e for the token and position embeddings
    ef21_k: int = 7_680  # K for EF21-Muon(Top-k)
    error_feedback: bool = True
    basis: str = "muon"  # muon | momentum | random


@dataclass
class Probe:
    every: int = 0  # updates between reconstruction probes; 0 disables
    ranks: list = field(default_factory=lambda: [32, 48, 64, 80, 94])
    topks: list = field(default_factory=lambda: [100, 200])


@dataclass
class Config:
    name: str = "run"
    out_dir: str = "runs"
    seed: int = 0
    data: Data = field(default_factory=Data)
    model: Model = field(default_factory=Model)
    train: Train = field(default_factory=Train)
    optim: Optim = field(default_factory=Optim)
    comm: Comm = field(default_factory=Comm)
    probe: Probe = field(default_factory=Probe)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _update(obj, values: dict, path: str = "") -> None:
    for key, value in values.items():
        if not hasattr(obj, key):
            raise KeyError(f"Unknown config key {path}{key}")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current):
            _update(current, value, f"{path}{key}.")
        else:
            if isinstance(current, tuple):
                value = tuple(value)
            setattr(obj, key, value)


def load(paths: list[str], overrides: list[str]) -> Config:
    cfg = Config()
    for path in paths:
        with open(path) as f:
            _update(cfg, yaml.safe_load(f) or {})
    for item in overrides:
        key, _, raw = item.partition("=")
        nested: dict = {}
        node = nested
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
        _update(cfg, nested)
    return cfg
