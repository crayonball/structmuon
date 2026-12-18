"""Summaries across seeds, as in Tables 1-2 of the paper.

Runs are grouped by name with the trailing `-s<seed>` removed. For each group this reports:
- mean and sample SD of the train loss over the last 500 updates, the final validation and
  test losses, and cumulative uplink;
- PPL as the exponential of the mean validation loss;
- mean global reconstruction cosine over the logged updates;
- for each target PPL, the cumulative uplink at the first evaluation where the mean
  validation-loss curve reaches log(target) (NR if it never does).
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path


def _mean_sd(values):
    values = [v for v in values if v is not None and not math.isnan(v)]
    if not values:
        return float("nan"), float("nan")
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def _read_metrics(path: Path):
    with open(path) as f:
        return list(csv.DictReader(f))


def summarize(runs_dir: str, targets: list[float]) -> list[dict]:
    groups = defaultdict(list)
    for run in sorted(Path(runs_dir).iterdir()):
        if (run / "summary.json").exists() and (run / "metrics.csv").exists():
            match = re.match(r"^(.*)-s(\d+)$", run.name)
            groups[match.group(1) if match else run.name].append(run)

    rows = []
    for name, runs in groups.items():
        summaries = [json.loads((r / "summary.json").read_text()) for r in runs]
        metrics = [_read_metrics(r / "metrics.csv") for r in runs]
        row = {"group": name, "seeds": len(runs)}
        for key in ("train_loss_last500", "val_loss", "test_loss", "uplink_TB_per_worker"):
            row[key], row[key + "_sd"] = _mean_sd([s.get(key, float("nan")) for s in summaries])
        row["val_ppl"] = math.exp(row["val_loss"]) if not math.isnan(row["val_loss"]) else float("nan")
        cos = [float(m["cos_global"]) for ms in metrics for m in ms if m["cos_global"] not in ("", "nan")]
        row["cos_global"] = statistics.fmean(cos) if cos else float("nan")

        # Mean validation-loss curve over seeds, at updates evaluated in every run.
        curves = [{int(m["update"]): (float(m["val_loss"]), int(m["uplink_bytes"])) for m in ms if m["val_loss"]} for ms in metrics]
        common = sorted(set.intersection(*(set(c) for c in curves))) if curves else []
        for target in targets:
            reached = "NR"
            for update in common:
                if statistics.fmean(c[update][0] for c in curves) <= math.log(target):
                    reached = statistics.fmean(c[update][1] for c in curves) / 1e9
                    break
            row[f"uplink_GB_at_ppl{target:g}"] = reached
        rows.append(row)
    return rows


def print_table(rows: list[dict], targets: list[float]) -> None:
    head = ["group", "seeds", "train", "val", "PPL", "test", "comm TB", "cos"] + [f"GB@PPL{t:g}" for t in targets]
    print("\t".join(head))
    for r in rows:
        cells = [
            r["group"], str(r["seeds"]),
            f"{r['train_loss_last500']:.3f}±{r['train_loss_last500_sd']:.3f}",
            f"{r['val_loss']:.3f}±{r['val_loss_sd']:.3f}",
            f"{r['val_ppl']:.2f}",
            f"{r['test_loss']:.3f}",
            f"{r['uplink_TB_per_worker']:.4f}",
            f"{r['cos_global']:.3f}",
        ]
        for t in targets:
            v = r[f"uplink_GB_at_ppl{t:g}"]
            cells.append(v if isinstance(v, str) else f"{v:.2f}")
        print("\t".join(cells))
