"""Collectives over the logical workers (one process per worker)."""

from __future__ import annotations

import torch
import torch.distributed as dist


class Comm:
    def __init__(self):
        self.distributed = dist.is_available() and dist.is_initialized()
        self.world = dist.get_world_size() if self.distributed else 1
        self.rank = dist.get_rank() if self.distributed else 0

    def sum_(self, t: torch.Tensor) -> torch.Tensor:
        """In-place sum over workers."""
        if self.distributed:
            dist.all_reduce(t)
        return t

    def gather(self, t: torch.Tensor) -> list[torch.Tensor]:
        """Messages of equal shape from every worker, in rank order."""
        if not self.distributed:
            return [t]
        out = [torch.empty_like(t) for _ in range(self.world)]
        dist.all_gather(out, t.contiguous())
        return out

    def max_(self, t: torch.Tensor) -> torch.Tensor:
        if self.distributed:
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return t
