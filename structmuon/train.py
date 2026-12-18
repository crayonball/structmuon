"""Training loop: one process per logical worker (torchrun), compressed communication per handler."""

from __future__ import annotations

import csv
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist

from .comm import Comm
from .config import Config
from .data import TokenData
from .handlers import (
    DenseHandler,
    DionHandler,
    EF21MuonHandler,
    FactorHandler,
    FullMuonHandler,
    Probe,
    StructMuonHandler,
)
from .model import build_model

METHODS = ("full_muon", "structmuon", "powersgd", "ef_powermuon", "ef_powermuon_topk", "ef21_muon", "dion")


def lr_factor(update: int, warmup: int, total: int, final: float) -> float:
    """Linear warmup over `warmup` updates, then cosine decay to `final` at `total` (1-based update)."""
    if update <= warmup:
        return update / warmup
    progress = (update - warmup) / max(1, total - warmup)
    return final + (1 - final) * 0.5 * (1 + math.cos(math.pi * progress))


def _setup():
    if "RANK" in os.environ and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device("cuda", local_rank)
    return torch.device("cpu")


def build_handlers(model, cfg: Config, comm: Comm, probe: Probe | None):
    c, o = cfg.comm, cfg.optim
    if c.method not in METHODS:
        raise ValueError(f"Unknown method {c.method}; choose from {METHODS}")
    accumulate = c.sync == "accumulated"
    groups = model.parameter_groups()
    params = dict(model.named_parameters())
    hidden, adam = {}, {}
    for index, name in enumerate(groups["hidden"]):
        p = params[name]
        common = dict(param=p, comm=comm, accumulate=accumulate)
        if c.method == "full_muon":
            h = FullMuonHandler(**common, beta=o.momentum, ns_steps=o.ns_steps)
        elif c.method == "structmuon":
            h = StructMuonHandler(**common, r=c.rank, k=c.topk, ef=c.error_feedback, basis=c.basis,
                                  beta=o.momentum, ns_steps=o.ns_steps, seed=cfg.seed, index=index, probe=probe)
        elif c.method in ("powersgd", "ef_powermuon", "ef_powermuon_topk"):
            h = FactorHandler(**common, q=c.factor_rank, k=c.topk if c.method == "ef_powermuon_topk" else 0,
                              ef=c.error_feedback, optimizer="sgd" if c.method == "powersgd" else "muon",
                              beta=o.sgd_momentum if c.method == "powersgd" else o.momentum,
                              ns_steps=o.ns_steps, seed=cfg.seed, index=index)
        elif c.method == "ef21_muon":
            h = EF21MuonHandler(**common, K=c.ef21_k, beta=o.momentum, ns_steps=o.ns_steps)
        else:
            h = DionHandler(**common, q=c.factor_rank, mu=o.momentum, seed=cfg.seed, index=index)
        hidden[name] = h
    for index, name in enumerate(groups["embedding"]):
        p = params[name]
        if c.method == "full_muon":
            adam[name] = DenseHandler(p, comm, accumulate)
        else:
            adam[name] = FactorHandler(p, comm, accumulate, q=c.embed_rank, k=0, ef=True, optimizer=None,
                                       beta=0.0, ns_steps=0, seed=cfg.seed, index=10_000 + index)
    for name in groups["aux"]:
        adam[name] = DenseHandler(params[name], comm, accumulate)
    return hidden, adam


@torch.no_grad()
def evaluate(model, data: TokenData, split: str, cfg: Config, comm: Comm, device, amp_ctx) -> float:
    model.eval()
    totals = torch.zeros(2, device=device)
    batch = []

    def run(items):
        x, y, mask = (torch.stack(z).to(device) for z in zip(*items))
        with amp_ctx:
            logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none")
        m = mask.view(-1).float()
        totals[0] += (loss * m).sum()
        totals[1] += m.sum()

    for i, block in enumerate(data.eval_blocks(split)):
        if i % comm.world != comm.rank:
            continue
        batch.append(block)
        if len(batch) == cfg.train.eval_batch:
            run(batch)
            batch = []
    if batch:
        run(batch)
    comm.sum_(totals)
    model.train()
    return (totals[0] / totals[1]).item()


def _global_metrics(stats: torch.Tensor) -> tuple[float, float]:
    ip, dd, rr, ee = stats.tolist()
    if dd <= 0 or rr <= 0:
        return float("nan"), float("nan")
    return ip / math.sqrt(dd * rr), math.sqrt(ee / dd)


def train(cfg: Config) -> dict:
    device = _setup()
    comm = Comm()
    out = Path(cfg.out_dir) / cfg.name
    ckpt_dir = out / "checkpoint"
    is_main = comm.rank == 0
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if is_main:
        (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    torch.manual_seed(cfg.seed)  # identical initialization on every worker
    model = build_model(cfg.model.preset, cfg.data.seq_len, cfg.model.dropout, cfg.model.fused_qkv).to(device)
    width = model.cfg.width
    probe = Probe(cfg.probe.ranks, cfg.probe.topks, width, cfg.optim.momentum) if cfg.probe.every > 0 else None
    hidden, adam = build_handlers(model, cfg, comm, probe)
    params = dict(model.named_parameters())
    adamw = torch.optim.AdamW([params[n] for n in adam], lr=cfg.optim.adamw_lr, betas=cfg.optim.adamw_betas,
                              weight_decay=cfg.optim.weight_decay)
    forward = torch.compile(model) if cfg.train.compile else model
    data = TokenData(cfg.data.dir, cfg.data.seq_len, cfg.seed)
    amp_ctx = torch.autocast(device.type, dtype=torch.bfloat16) if cfg.train.amp == "bfloat16" else nullcontext()

    start, uplink, history = 0, 0, []
    rank_file = ckpt_dir / f"rank{comm.rank}.pt"
    if (ckpt_dir / "main.pt").exists() and rank_file.exists():
        main = torch.load(ckpt_dir / "main.pt", map_location=device, weights_only=False)
        model.load_state_dict(main["model"])
        adamw.load_state_dict(main["adamw"])
        start, uplink, history = main["update"], main["uplink"], main["history"]
        local = torch.load(rank_file, map_location=device, weights_only=False)
        for name, state in local.items():
            (hidden.get(name) or adam[name]).load_state_dict(state)
        if is_main:
            print(f"resumed at update {start}", flush=True)

    S, T = cfg.data.microsteps, cfg.train.updates
    metrics_path = out / "metrics.csv"
    probe_path = out / "probe.csv"
    if is_main and start == 0:
        with open(metrics_path, "w", newline="") as f:
            csv.writer(f).writerow(["update", "lr_factor", "train_loss", "val_loss", "uplink_bytes", "cos_global", "relerr_global", "seconds",
                                    "ms_forward_backward", "ms_compress", "ms_update"])
        if probe:
            with open(probe_path, "w", newline="") as f:
                csv.writer(f).writerow(["update", "basis", "rank", "k", "cos_global", "relerr_global", "energy", "error_energy"])

    model.train()
    val = float("nan")
    t0 = time.time()

    def clock():
        if cfg.train.profile and device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    for t in range(start, T):
        f = lr_factor(t + 1, cfg.train.warmup, T, cfg.train.final_lr_ratio)
        for group in adamw.param_groups:
            group["lr"] = cfg.optim.adamw_lr * f
        if probe:
            probe.active = (t + 1) % cfg.probe.every == 0
        loss_sum = torch.zeros((), device=device)
        timing = [0.0, 0.0, 0.0]  # forward/backward, compression, aggregation and update (ms)
        for s in range(S):
            x, y = data.batch(t, s, comm.rank, micro_batch=cfg.data.micro_batch, microsteps=S, workers=comm.world, device=device)
            c0 = clock()
            with amp_ctx:
                loss = forward(x, y)
            loss.backward()
            loss_sum += loss.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            c1 = clock()
            for name, h in (*hidden.items(), *adam.items()):
                h.microstep(params[name].grad, S)
                params[name].grad = None
            c2 = clock()
            timing[0] += (c1 - c0) * 1e3
            timing[1] += (c2 - c1) * 1e3

        c0 = clock()
        for h in (*hidden.values(), *adam.values()):
            h.flush()
        timing[1] += (clock() - c0) * 1e3
        c0 = clock()
        lr = (cfg.optim.sgd_lr if cfg.comm.method == "powersgd" else cfg.optim.muon_lr) * f
        update_bytes = 0
        for h in hidden.values():
            h.step(lr, cfg.optim.weight_decay)
            update_bytes += h.update_bytes()
            h.end_update()
        for name, h in adam.items():
            params[name].grad = h.aggregate()
            update_bytes += h.update_bytes()
            h.end_update()
        adamw.step()
        adamw.zero_grad(set_to_none=True)
        timing[2] = (clock() - c0) * 1e3
        uplink += update_bytes

        stats = comm.sum_(sum(h.stats for h in hidden.values()).clone())
        for h in hidden.values():
            h.stats.zero_()
        train_loss = (comm.sum_(loss_sum) / (S * comm.world)).item()
        cos, relerr = _global_metrics(stats)
        val = float("nan")
        done = t + 1
        if done % cfg.train.eval_every == 0 or done == T:
            val = evaluate(forward, data, "val", cfg, comm, device, amp_ctx)
        history.append(train_loss)
        if is_main and (done % cfg.train.log_every == 0 or not math.isnan(val)):
            with open(metrics_path, "a", newline="") as fh:
                csv.writer(fh).writerow([done, f"{f:.6f}", f"{train_loss:.6f}", "" if math.isnan(val) else f"{val:.6f}",
                                         uplink, f"{cos:.6f}", f"{relerr:.6f}", f"{time.time() - t0:.1f}",
                                         *([f"{v:.2f}" for v in timing] if cfg.train.profile else ["", "", ""])])
            msg = f"update {done}/{T} loss {train_loss:.4f} uplink {uplink / 1e9:.2f} GB"
            print(msg + ("" if math.isnan(val) else f" val {val:.4f} ppl {math.exp(val):.2f}"), flush=True)
        if probe and probe.active:
            rows = []
            for key in sorted(probe.sums):
                ip, dd, rr, ee = comm.sum_(probe.sums[key]).tolist()
                c_val = ip / math.sqrt(dd * rr) if dd > 0 and rr > 0 else float("nan")
                rows.append([done, key[0], key[1], key[2], f"{c_val:.6f}", f"{math.sqrt(ee / dd):.6f}", f"{dd:.6e}", f"{ee:.6e}"])
            probe.sums.clear()
            if is_main:
                with open(probe_path, "a", newline="") as fh:
                    csv.writer(fh).writerows(rows)

        if done % cfg.train.checkpoint_every == 0 and done < T:
            local = {name: h.state_dict() for name, h in (*hidden.items(), *adam.items())}
            torch.save(local, rank_file)
            if is_main:
                torch.save({"model": model.state_dict(), "adamw": adamw.state_dict(), "update": done,
                            "uplink": uplink, "history": history}, ckpt_dir / "main.pt")
            if comm.distributed:
                dist.barrier()

    if math.isnan(val):
        val = evaluate(forward, data, "val", cfg, comm, device, amp_ctx)
    summary = {
        "method": cfg.comm.method,
        "updates": T,
        "train_loss_last500": sum(history[-500:]) / max(1, len(history[-500:])),
        "val_loss": val,
        "val_ppl": math.exp(val),
        "uplink_TB_per_worker": uplink / 1e12,
    }
    if cfg.train.test_at_end:
        summary["test_loss"] = evaluate(forward, data, "test", cfg, comm, device, amp_ctx)
        summary["test_ppl"] = math.exp(summary["test_loss"])
    if is_main:
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary), flush=True)
    if comm.distributed:
        dist.barrier()
        dist.destroy_process_group()
    return summary
