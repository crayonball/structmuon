"""GPT decoder with a fused QKV projection, as compressed in the main experiments.

Per layer the four hidden matrices are attn.qkv (3h x h), attn.proj (h x h), mlp.fc (4h x h)
and mlp.proj (h x 4h). Token and position embeddings are tied to the output head. Biases and
LayerNorm parameters give (13L + 2) h further values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

PRESETS = {
    "nanogpt124m": dict(layers=12, width=768, heads=12, vocab=50304),
    "gpt2large": dict(layers=36, width=1280, heads=20, vocab=50257),
    "tiny": dict(layers=2, width=64, heads=4, vocab=512),
}


@dataclass
class GPTConfig:
    layers: int
    width: int
    heads: int
    vocab: int
    max_pos: int = 512
    dropout: float = 0.0
    fused_qkv: bool = True  # False: separate q, k, v matrices (reconstruction diagnostic of Figs. 2-3)


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.heads = cfg.heads
        self.dropout = cfg.dropout
        self.fused = cfg.fused_qkv
        if self.fused:
            self.qkv = nn.Linear(cfg.width, 3 * cfg.width)
        else:
            self.q = nn.Linear(cfg.width, cfg.width)
            self.k = nn.Linear(cfg.width, cfg.width)
            self.v = nn.Linear(cfg.width, cfg.width)
        self.proj = nn.Linear(cfg.width, cfg.width)

    def forward(self, x):
        b, t, h = x.shape
        q, k, v = self.qkv(x).split(h, dim=2) if self.fused else (self.q(x), self.k(x), self.v(x))
        q, k, v = (z.view(b, t, self.heads, h // self.heads).transpose(1, 2) for z in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1, 2).reshape(b, t, h))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.width, 4 * cfg.width)
        self.proj = nn.Linear(4 * cfg.width, cfg.width)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.width)
        self.attn = Attention(cfg)
        self.ln2 = nn.LayerNorm(cfg.width)
        self.mlp = MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.ln1(x)))
        return x + self.drop(self.mlp(self.ln2(x)))


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab, cfg.width)
        self.wpe = nn.Embedding(cfg.max_pos, cfg.width)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.ln_f = nn.LayerNorm(cfg.width)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.layers))

    @staticmethod
    def _init(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, idx, targets=None, mask=None):
        t = idx.shape[1]
        pos = torch.arange(t, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for block in self.blocks:
            x = block(x)
        logits = F.linear(self.ln_f(x), self.wte.weight)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1), reduction="none")
        if mask is None:
            return loss.mean()
        mask = mask.reshape(-1).float()
        return (loss * mask).sum() / mask.sum().clamp(min=1)

    def parameter_groups(self) -> dict[str, list[str]]:
        """Names of the hidden matrices, embeddings, and remaining (bias / LayerNorm) parameters."""
        groups = {"hidden": [], "embedding": [], "aux": []}
        for name, p in self.named_parameters():
            if name in ("wte.weight", "wpe.weight"):
                groups["embedding"].append(name)
            elif p.ndim == 2:
                groups["hidden"].append(name)
            else:
                groups["aux"].append(name)
        return groups


def build_model(preset: str, max_pos: int = 512, dropout: float = 0.0, fused_qkv: bool = True) -> GPT:
    return GPT(GPTConfig(**PRESETS[preset], max_pos=max_pos, dropout=dropout, fused_qkv=fused_qkv))
