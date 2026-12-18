"""Multi-worker check, run with: torchrun --nproc_per_node 4 tests/dist_check.py

Workers see different gradients. After each update they must hold identical parameters, bases
and momentum, and the aggregated StructMuon input must equal the mean of the workers' local
reconstructions (core and Top-k residual).
"""

import torch
import torch.distributed as dist

from structmuon.comm import Comm
from structmuon.handlers import StructMuonHandler


def main():
    dist.init_process_group("gloo")
    comm = Comm()
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.randn(48, 32))
    h = StructMuonHandler(p, comm, False, r=8, k=12, ef=True, basis="muon", beta=0.95, ns_steps=5, seed=7, index=0)
    gen = torch.Generator().manual_seed(100 + comm.rank)
    for _ in range(5):
        local_sum = torch.zeros(48, 32)
        for _ in range(4):
            g = torch.randn(48, 32, generator=gen)
            before = h.H.clone()
            h.microstep(g, 4)
            local_sum += g + before - h.H
        expected = comm.sum_(local_sum) / (comm.world * 4)
        delta = h.aggregate()
        assert torch.allclose(delta, expected, atol=1e-5), (delta - expected).abs().max()
        effective, direction = h.muon.step(p, delta, 0.02, 1e-4)
        h.refresh(effective, direction)
        h.end_update()
        for t in (p.data, h.U, h.V, h.muon.momentum):
            spread = comm.max_((t - comm.gather(t)[0]).abs().max().reshape(1))
            assert spread.item() == 0.0, spread
    if comm.rank == 0:
        print("dist_check passed")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
