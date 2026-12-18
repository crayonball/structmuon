"""Entry point.

  python -m structmuon prepare --dataset openwebtext --out data/openwebtext [--source DIR]
  torchrun --nproc_per_node 4 -m structmuon train --config configs/owt_nanogpt.yaml [--set key=value ...]
  python -m structmuon budget --width 768 --q 5 --k 100
  python -m structmuon analyze --runs runs --targets 160 140
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="structmuon")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="tokenize a dataset into train/val/test token files")
    p.add_argument("--dataset", choices=["openwebtext", "wikitext103"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--source", default=None, help="local OpenWebText parquet directory (default: Hugging Face)")

    t = sub.add_parser("train", help="train one configuration; launch with torchrun, one process per worker")
    t.add_argument("--config", action="append", default=[], help="YAML file; later files override earlier ones")
    t.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override, e.g. comm.method=dion")

    b = sub.add_parser("budget", help="matched StructMuon rank and EF21 K for a factor rank")
    b.add_argument("--width", type=int, required=True)
    b.add_argument("--q", type=int, required=True)
    b.add_argument("--k", type=int, required=True)

    a = sub.add_parser("analyze", help="summarize runs across seeds (Tables 1-2)")
    a.add_argument("--runs", default="runs")
    a.add_argument("--targets", type=float, nargs="*", default=[], help="validation PPL targets")
    a.add_argument("--json", default=None, help="also write the rows to this file")

    args = parser.parse_args()
    if args.command == "prepare":
        from .data import prepare

        prepare(args.dataset, args.out, args.source)
    elif args.command == "train":
        from .config import load
        from .train import train

        train(load(args.config, args.set))
    elif args.command == "analyze":
        import json

        from .analyze import print_table, summarize

        rows = summarize(args.runs, args.targets)
        print_table(rows, args.targets)
        if args.json:
            with open(args.json, "w") as f:
                json.dump(rows, f, indent=2)
    else:
        from .budget import ef21_entries, structured_rank

        print(f"r = {structured_rank(args.width, args.q, args.k)}, EF21 K = {ef21_entries(args.width, args.q)}")


if __name__ == "__main__":
    main()
