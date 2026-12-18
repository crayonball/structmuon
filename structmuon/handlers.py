"""Communication and update rules, one handler per parameter.

Each worker calls `microstep(g)` with its local gradient after every microstep. With
per-microstep synchronization every call is one communication round; with accumulated
synchronization the microstep gradients are averaged locally and sent in one round per
optimizer update. `aggregate()` runs the collectives and returns the mean reconstruction over
workers and rounds; hidden-matrix handlers then apply their own optimizer in `step()`.

The collectives carry the compressed messages themselves (an r x r core, factor pairs or
value-index pairs). `round_bytes` is the logical uplink payload per worker and round as
defined in Appendix C of the paper.
"""

from __future__ import annotations

import math

import torch

from .budget import core_bytes, dense_bytes, factor_bytes, sparse_bytes
from .comm import Comm
from .compress import power_factors, scatter_dense, topk_encode
from .linalg import identity_basis, newton_schulz, qf


def _seeded(seed: int, *keys: int) -> torch.Generator:
    """A CPU generator shared by all workers for the given keys."""
    value = seed
    for key in keys:
        value = (value * 1_000_003 + key) % (2**63 - 1)
    return torch.Generator().manual_seed(value)


class Handler:
    """Accumulates one parameter's messages over the rounds of an optimizer update."""

    def __init__(self, param: torch.nn.Parameter, comm: Comm, accumulate: bool):
        self.param = param
        self.shape = tuple(param.shape)
        self.comm = comm
        self.accumulate = accumulate
        self.device = param.device
        self._acc = None
        self.rounds = 0
        # Sums of <D, D_hat>, |D|^2, |D_hat|^2, |D - D_hat|^2 over rounds, for global metrics.
        self.stats = torch.zeros(4, device=self.device)

    # -- per microstep -------------------------------------------------------------------
    def microstep(self, g: torch.Tensor, num_microsteps: int) -> None:
        if self.accumulate:
            self._acc = g / num_microsteps if self._acc is None else self._acc.add_(g, alpha=1 / num_microsteps)
        else:
            self._round(g)

    def flush(self) -> None:
        if self.accumulate and self._acc is not None:
            self._round(self._acc)
            self._acc = None

    def _round(self, g: torch.Tensor) -> None:
        self.rounds += 1
        self.round(g.float())

    def _record(self, d: torch.Tensor, approx: torch.Tensor) -> None:
        self.stats += torch.stack([(d * approx).sum(), d.square().sum(), approx.square().sum(), (d - approx).square().sum()])

    # -- per optimizer update ------------------------------------------------------------
    def round(self, g: torch.Tensor) -> None:
        raise NotImplementedError

    def aggregate(self) -> torch.Tensor:
        """Mean reconstruction over workers and rounds; resets the round accumulators."""
        raise NotImplementedError

    def round_bytes(self) -> int:
        raise NotImplementedError

    def update_bytes(self) -> int:
        """Logical uplink bytes per worker for the update just aggregated."""
        return self.rounds * self.round_bytes()

    def end_update(self) -> None:
        self.rounds = 0

    # -- state ---------------------------------------------------------------------------
    def state_tensors(self) -> dict:
        return {}

    def state_dict(self) -> dict:
        return {k: v for k, v in self.state_tensors().items()}

    def load_state_dict(self, state: dict) -> None:
        for key, value in state.items():
            setattr(self, key, value.to(self.device) if torch.is_tensor(value) else value)


class Muon:
    """Muon update of Algorithm 1: M <- bM + D, M~ <- D + bM, Q <- NS(M~), X <- X - lr Q."""

    def __init__(self, shape, device, beta: float, ns_steps: int):
        self.beta = beta
        self.ns_steps = ns_steps
        self.momentum = torch.zeros(shape, device=device)

    def step(self, param, delta: torch.Tensor, lr: float, wd: float):
        self.momentum.mul_(self.beta).add_(delta)
        effective = delta + self.beta * self.momentum
        direction = newton_schulz(effective, self.ns_steps)
        param.data.mul_(1 - lr * wd).add_(direction, alpha=-lr)
        return effective, direction


# ---------------------------------------------------------------------------------------
# Dense parameters
# ---------------------------------------------------------------------------------------


class DenseHandler(Handler):
    """Full transmission: Full Muon's matrices, and biases / LayerNorm for every method."""

    def __init__(self, param, comm, accumulate):
        super().__init__(param, comm, accumulate)
        self.sum = torch.zeros(self.shape, device=self.device)

    def round(self, g):
        self.sum += g

    def aggregate(self):
        out = self.comm.sum_(self.sum) / (self.comm.world * self.rounds)
        self.sum = torch.zeros_like(self.sum)
        return out

    def round_bytes(self):
        return dense_bytes(self.param.numel())


class FullMuonHandler(DenseHandler):
    def __init__(self, param, comm, accumulate, beta, ns_steps):
        super().__init__(param, comm, accumulate)
        self.muon = Muon(self.shape, self.device, beta, ns_steps)

    def step(self, lr, wd):
        self.muon.step(self.param, self.aggregate(), lr, wd)

    def state_tensors(self):
        return {"muon.momentum": self.muon.momentum}

    def load_state_dict(self, state):
        self.muon.momentum = state["muon.momentum"].to(self.device)


# ---------------------------------------------------------------------------------------
# StructMuon
# ---------------------------------------------------------------------------------------


class StructMuonHandler(Handler):
    """Core in shared history bases, Top-k residual, local error feedback (Algorithms 1-2).

    basis: "muon" (U = qf(Q V)), "momentum" (U = qf(M~ V)) or "random" (Gaussian, shared seed).
    """

    def __init__(self, param, comm, accumulate, *, r, k, ef, basis, beta, ns_steps, seed, index, probe=None):
        super().__init__(param, comm, accumulate)
        m, n = self.shape
        self.r = min(r, m, n)
        self.k = k
        self.ef = ef
        self.basis = basis
        self.seed = seed
        self.index = index
        self.t = 0
        # Shared ordered row set I, sampled before training and fixed. Nested prefixes of the same
        # permutation give the row sets of the probe ranks.
        self.perm = torch.randperm(m, generator=_seeded(seed, 1, index)).to(self.device)
        self.rows = self.perm[: self.r]
        self.U = identity_basis(m, self.r, self.device)
        self.V = identity_basis(n, self.r, self.device)
        self.H = torch.zeros(self.shape, device=self.device) if ef else None
        self.muon = Muon(self.shape, self.device, beta, ns_steps)
        self.core_sum = torch.zeros(self.r, self.r, device=self.device)
        self.res_idx, self.res_val = [], []
        self.probe = probe  # see Probe below; None when off

    def round(self, g):
        d = g + self.H if self.ef else g
        a = self.U.T @ d @ self.V
        local = self.U @ a @ self.V.T
        if self.probe is not None and self.probe.active and self.rounds == 1:
            self.probe.measure(self, d, local)
        if self.k > 0:
            idx, val = topk_encode(d - local, self.k)
            local = local + scatter_dense(idx, val, self.shape)
            self.res_idx.append(idx)
            self.res_val.append(val)
        if self.ef:
            self.H = d - local
        self._record(d, local)
        self.core_sum += a

    def aggregate(self):
        n_workers, rounds = self.comm.world, self.rounds
        core = self.comm.sum_(self.core_sum) / n_workers
        delta = self.U @ core @ self.V.T
        if self.k > 0:
            idx = torch.cat(self.comm.gather(torch.cat(self.res_idx)))
            val = torch.cat(self.comm.gather(torch.cat(self.res_val)))
            delta += scatter_dense(idx, val, self.shape) / n_workers
        self.core_sum = torch.zeros_like(self.core_sum)
        self.res_idx, self.res_val = [], []
        return delta / rounds

    def step(self, lr, wd):
        delta = self.aggregate()
        effective, direction = self.muon.step(self.param, delta, lr, wd)
        if self.probe is not None:
            self.probe.observe(self, delta, effective, direction)
        self.refresh(effective, direction)

    def refresh(self, effective, direction):
        """Next bases from the shared states (Definition 1 and the basis ablation of App. F)."""
        self.t += 1
        m, n = self.shape
        if self.basis == "random":
            gen = _seeded(self.seed, 2, self.index, self.t)
            self.V = qf(torch.randn(n, self.r, generator=gen).to(self.device))
            self.U = qf(torch.randn(m, self.r, generator=gen).to(self.device))
            return
        self.V = qf(effective[self.rows].T)
        left = direction if self.basis == "muon" else effective
        self.U = qf(left @ self.V)

    def round_bytes(self):
        return core_bytes(self.r, self.k)

    def state_tensors(self):
        state = {"U": self.U, "V": self.V, "t": self.t, "muon.momentum": self.muon.momentum}
        if self.ef:
            state["H"] = self.H
        return state

    def load_state_dict(self, state):
        state = dict(state)
        self.muon.momentum = state.pop("muon.momentum").to(self.device)
        super().load_state_dict(state)


# ---------------------------------------------------------------------------------------
# Factor compression: PowerSGD, EF-PowerMuon, EF-PowerMuon(Top-k), embeddings
# ---------------------------------------------------------------------------------------


class FactorHandler(Handler):
    """Local-factor PowerSGD with local error feedback and an optional Top-k residual.

    Each worker computes both factors locally every round; the reconstructions are averaged
    over workers and rounds. optimizer: "muon", "sgd" (momentum SGD) or None (the trainer
    passes the aggregate to AdamW, as for the embeddings).
    """

    def __init__(self, param, comm, accumulate, *, q, k, ef, optimizer, beta, ns_steps, seed, index):
        super().__init__(param, comm, accumulate)
        m, n = self.shape
        self.q = min(q, m, n)
        self.k = k
        self.ef = ef
        self.optimizer = optimizer
        self.beta = beta
        self.q_warm = torch.randn(n, self.q, generator=_seeded(seed, 3, index)).to(self.device)
        self.H = torch.zeros(self.shape, device=self.device) if ef else None
        self.ps, self.qs, self.res_idx, self.res_val = [], [], [], []
        if optimizer == "muon":
            self.muon = Muon(self.shape, self.device, beta, ns_steps)
        elif optimizer == "sgd":
            self.buf = torch.zeros(self.shape, device=self.device)

    def round(self, g):
        d = g + self.H if self.ef else g
        p, q = power_factors(d, self.q_warm)
        self.q_warm = q
        local = p @ q.T
        if self.k > 0:
            idx, val = topk_encode(d - local, self.k)
            local = local + scatter_dense(idx, val, self.shape)
            self.res_idx.append(idx)
            self.res_val.append(val)
        if self.ef:
            self.H = d - local
        self._record(d, local)
        self.ps.append(p)
        self.qs.append(q)

    def aggregate(self):
        n_workers, rounds = self.comm.world, self.rounds
        p = torch.cat(self.comm.gather(torch.cat(self.ps, dim=1)), dim=1)
        q = torch.cat(self.comm.gather(torch.cat(self.qs, dim=1)), dim=1)
        delta = (p @ q.T) / n_workers
        if self.k > 0:
            idx = torch.cat(self.comm.gather(torch.cat(self.res_idx)))
            val = torch.cat(self.comm.gather(torch.cat(self.res_val)))
            delta += scatter_dense(idx, val, self.shape) / n_workers
        self.ps, self.qs, self.res_idx, self.res_val = [], [], [], []
        return delta / rounds

    def step(self, lr, wd):
        delta = self.aggregate()
        if self.optimizer == "muon":
            self.muon.step(self.param, delta, lr, wd)
        else:
            self.buf.mul_(self.beta).add_(delta)
            self.param.data.mul_(1 - lr * wd).add_(self.buf, alpha=-lr)

    def round_bytes(self):
        m, n = self.shape
        return factor_bytes(m, n, self.q, self.k)

    def state_tensors(self):
        state = {"q_warm": self.q_warm}
        if self.ef:
            state["H"] = self.H
        if self.optimizer == "muon":
            state["muon.momentum"] = self.muon.momentum
        elif self.optimizer == "sgd":
            state["buf"] = self.buf
        return state

    def load_state_dict(self, state):
        state = dict(state)
        if "muon.momentum" in state:
            self.muon.momentum = state.pop("muon.momentum").to(self.device)
        super().load_state_dict(state)


# ---------------------------------------------------------------------------------------
# EF21-Muon(Top-k)
# ---------------------------------------------------------------------------------------


class EF21MuonHandler(Handler):
    """EF21 with Top-K differences (Gruntkowska et al., 2025), followed by a Muon step.

    Each worker keeps an estimator e_i and sends c_i = TopK(g_i - e_i); e_i <- e_i + c_i.
    Every worker keeps the shared estimator e = mean_i e_i, updated with the mean message of each
    round in order; the Muon input is the mean of e over the rounds of the update.
    """

    def __init__(self, param, comm, accumulate, *, K, beta, ns_steps):
        super().__init__(param, comm, accumulate)
        self.K = K
        self.e_local = torch.zeros(self.shape, device=self.device)
        self.e_shared = torch.zeros(self.shape, device=self.device)
        self.msgs = []
        self.muon = Muon(self.shape, self.device, beta, ns_steps)

    def round(self, g):
        idx, val = topk_encode(g - self.e_local, self.K)
        self.e_local += scatter_dense(idx, val, self.shape)
        self._record(g, self.e_local)
        self.msgs.append((idx, val))

    def aggregate(self):
        total = torch.zeros(self.shape, device=self.device)
        for idx, val in self.msgs:
            idx_all = torch.cat(self.comm.gather(idx))
            val_all = torch.cat(self.comm.gather(val))
            self.e_shared += scatter_dense(idx_all, val_all, self.shape) / self.comm.world
            total += self.e_shared
        rounds = len(self.msgs)
        self.msgs = []
        return total / rounds

    def step(self, lr, wd):
        self.muon.step(self.param, self.aggregate(), lr, wd)

    def round_bytes(self):
        return sparse_bytes(self.K)

    def state_tensors(self):
        return {"e_local": self.e_local, "e_shared": self.e_shared, "muon.momentum": self.muon.momentum}

    def load_state_dict(self, state):
        state = dict(state)
        self.muon.momentum = state.pop("muon.momentum").to(self.device)
        super().load_state_dict(state)


# ---------------------------------------------------------------------------------------
# Dion
# ---------------------------------------------------------------------------------------


class DionHandler(Handler):
    """Data-parallel Dion (Ahn et al., 2025) with local momentum as error feedback.

    Per optimizer update, from the mean local gradient G_i of its rounds:
      B_i = M_i + G_i;  P = qf(mean_i B_i Q);  R = mean_i B_i^T P;
      M_i <- B_i - (1 - mu) P R^T;  Q <- column-normalized R;  X <- X - lr sqrt(m/n) P Q^T.
    Two collectives per update carry P (m x q) and R (n x q).
    """

    def __init__(self, param, comm, accumulate, *, q, mu, seed, index):
        super().__init__(param, comm, accumulate)
        m, n = self.shape
        self.q = min(q, m, n)
        self.mu = mu
        self.M = torch.zeros(self.shape, device=self.device)
        q0 = torch.randn(n, self.q, generator=_seeded(seed, 4, index)).to(self.device)
        self.Q = q0 / q0.norm(dim=0, keepdim=True)
        self.sum = torch.zeros(self.shape, device=self.device)

    def round(self, g):
        self.sum += g

    def aggregate(self):
        out = self.sum / self.rounds
        self.sum = torch.zeros_like(self.sum)
        return out

    def step(self, lr, wd):
        m, n = self.shape
        b = self.M + self.aggregate()
        p = qf(self.comm.sum_(b @ self.Q) / self.comm.world)
        r = self.comm.sum_(b.T @ p) / self.comm.world
        self.M = b - (1 - self.mu) * (p @ r.T)
        self.Q = r / r.norm(dim=0, keepdim=True).clamp(min=1e-8)
        self.param.data.mul_(1 - lr * wd).add_(p @ self.Q.T, alpha=-lr * math.sqrt(m / n))

    def round_bytes(self):
        m, n = self.shape
        return factor_bytes(m, n, self.q)

    def update_bytes(self):
        return self.round_bytes()  # one P and one R per optimizer update

    def state_tensors(self):
        return {"M": self.M, "Q": self.Q}


# ---------------------------------------------------------------------------------------
# Reconstruction probe (Figures 2-4 and the reconstruction diagnostics)
# ---------------------------------------------------------------------------------------


class Probe:
    """Reconstruction of the first-round corrected input with alternative bases.

    For each probe rank r', bases are built from the states of the previous update:
      muon:  V = qf(M~[I,:]^T), U = qf(Q V)
      sgd:   V = qf(S[I,:]^T),  U = qf(S V)            (S: SGD momentum of the same inputs)
      adamw: V = qf(m[I,:]^T),  U = qf(A V)            (m, A: Adam first moment and direction)
      powersgd: one power step from a shared Gaussian start with q = max(1, floor(r'^2 / 4h)),
                the factor rank at the same per-layer payload (4 r^2 = 16 h q).
    For the run's own rank it also adds Top-k corrections of the core residual.
    Sums over matrices and workers give the global metrics of Appendix C.
    """

    def __init__(self, ranks, topks, width, beta, betas=(0.9, 0.999), eps=1e-8):
        self.ranks = list(ranks)
        self.topks = list(topks)
        self.width = width
        self.beta = beta
        self.betas = betas
        self.eps = eps
        self.active = False
        self.sums: dict[tuple[str, int, int], torch.Tensor] = {}
        self.state: dict[int, dict] = {}

    def observe(self, h: StructMuonHandler, delta, effective, direction):
        s = self.state.setdefault(h.index, {"sgd": torch.zeros_like(delta), "m": torch.zeros_like(delta), "v": torch.zeros_like(delta), "t": 0})
        b1, b2 = self.betas
        s["sgd"].mul_(self.beta).add_(delta)
        s["m"].mul_(b1).add_(delta, alpha=1 - b1)
        s["v"].mul_(b2).addcmul_(delta, delta, value=1 - b2)
        s["t"] += 1
        m_hat = s["m"] / (1 - b1 ** s["t"])
        v_hat = s["v"] / (1 - b2 ** s["t"])
        s["adam_dir"] = m_hat / (v_hat.sqrt() + self.eps)
        s["effective"], s["direction"] = effective.clone(), direction.clone()

    def _add(self, key, d, approx):
        stats = torch.stack([(d * approx).sum(), d.square().sum(), approx.square().sum(), (d - approx).square().sum()])
        self.sums[key] = self.sums.get(key, torch.zeros_like(stats)) + stats

    def measure(self, h: StructMuonHandler, d, core_local):
        s = self.state.get(h.index)
        m, n = h.shape
        if s is not None:
            for rank in self.ranks:
                rank = min(rank, m, n)
                rows = h.perm[:rank]
                pairs = {
                    "muon": (s["effective"], s["direction"]),
                    "sgd": (s["sgd"], s["sgd"]),
                    "adamw": (s["m"], s["adam_dir"]),
                }
                for name, (row_src, left_src) in pairs.items():
                    v = qf(row_src[rows].T)
                    u = qf(left_src @ v)
                    self._add((name, rank, 0), d, u @ (u.T @ d @ v) @ v.T)
                q = max(1, rank * rank // (4 * self.width))
                gen = _seeded(h.seed, 5, h.index, h.t)
                p, qq = power_factors(d, torch.randn(n, q, generator=gen).to(d.device))
                self._add(("powersgd", rank, 0), d, p @ qq.T)
        residual = d - core_local
        self._add(("core", h.r, 0), d, core_local)
        for k in self.topks:
            idx, val = topk_encode(residual, k)
            self._add(("core+topk", h.r, k), d, core_local + scatter_dense(idx, val, h.shape))
