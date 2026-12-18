"""Token streams for OpenWebText and WikiText-103, and a deterministic sampler.

`prepare` writes GPT-2 BPE tokens as uint16 arrays (train.bin, val.bin, test.bin) with an
end-of-text token after each document. OpenWebText documents are taken in source order: the
first 1.5B tokens form the training subset, the next 2M the validation set and the next 2M the
test set. WikiText-103 keeps its official splits.

Training samples are non-overlapping windows of seq_len + 1 tokens. The sequence used by
worker w for microstep s of update t is fixed by (seed, t, s, w), so every method sees the same
data in the same order, whatever its synchronization schedule; windows are reused in a new
permutation once the subset is exhausted.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

OWT_TOKENS = {"train": 1_500_000_000, "val": 2_000_000, "test": 2_000_000}


def _encoder():
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    return enc, enc.eot_token


def _owt_texts(source: str | None):
    if source:
        import pyarrow.parquet as pq

        files = sorted(Path(source).rglob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No parquet files under {source}")
        for path in files:
            for batch in pq.ParquetFile(path).iter_batches(columns=["text"]):
                yield from (t for t in batch.column(0).to_pylist() if t)
    else:
        from datasets import load_dataset

        for row in load_dataset("Skylion007/openwebtext", split="train", streaming=True):
            yield row["text"]


def _write(path: Path, chunks: list[np.ndarray]) -> int:
    arr = np.concatenate(chunks).astype(np.uint16) if chunks else np.zeros(0, np.uint16)
    arr.tofile(path)
    return len(arr)


def prepare(dataset: str, out_dir: str, source: str | None = None, batch_docs: int = 2048) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    enc, eot = _encoder()
    meta = {"dataset": dataset, "tokenizer": "gpt2", "dtype": "uint16"}

    if dataset == "wikitext103":
        from datasets import load_dataset

        for split, name in (("train", "train"), ("val", "validation"), ("test", "test")):
            rows = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=name)["text"]
            ids = [i for doc in enc.encode_ordinary_batch(rows) for i in doc]
            meta[split] = _write(out / f"{split}.bin", [np.array(ids + [eot], np.uint16)])
    elif dataset == "openwebtext":
        targets = dict(OWT_TOKENS)
        order = ["train", "val", "test"]
        current, filled, chunks = 0, 0, []
        texts, pending = _owt_texts(source), []

        def flush_docs(docs):
            nonlocal current, filled, chunks
            for ids in enc.encode_ordinary_batch(docs):
                if current >= len(order):
                    return True
                ids = np.array(ids + [eot], np.uint16)
                need = targets[order[current]] - filled
                chunks.append(ids[:need])
                filled += min(len(ids), need)
                if filled == targets[order[current]]:
                    meta[order[current]] = _write(out / f"{order[current]}.bin", chunks)
                    current, filled, chunks = current + 1, 0, []
            return current >= len(order)

        for text in texts:
            pending.append(text)
            if len(pending) == batch_docs:
                if flush_docs(pending):
                    break
                pending = []
        else:
            flush_docs(pending)
        if current < len(order):
            raise RuntimeError(f"Source ran out while filling the {order[current]} split.")
    else:
        raise ValueError(f"Unknown dataset {dataset}")
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


class TokenData:
    def __init__(self, data_dir: str, seq_len: int, seed: int):
        self.dir = Path(data_dir)
        self.seq_len = seq_len
        self.seed = seed
        self.train = np.memmap(self.dir / "train.bin", dtype=np.uint16, mode="r")
        self.windows = (len(self.train) - 1) // seq_len
        self._perm_epoch, self._perm = -1, None

    def _window(self, g: int) -> int:
        epoch, pos = divmod(g, self.windows)
        if epoch != self._perm_epoch:
            self._perm = np.random.default_rng([self.seed, epoch]).permutation(self.windows)
            self._perm_epoch = epoch
        return int(self._perm[pos])

    def batch(self, update: int, micro: int, worker: int, *, micro_batch: int, microsteps: int, workers: int, device):
        """Inputs and targets for one worker and microstep."""
        start = ((update * microsteps + micro) * workers + worker) * micro_batch
        rows = []
        for j in range(micro_batch):
            w = self._window(start + j) * self.seq_len
            rows.append(torch.from_numpy(self.train[w : w + self.seq_len + 1].astype(np.int64)))
        x = torch.stack(rows)
        return x[:, :-1].to(device, non_blocking=True), x[:, 1:].to(device, non_blocking=True)

    def eval_blocks(self, split: str):
        """Non-overlapping blocks covering the whole split; the last one is padded and masked."""
        tokens = np.memmap(self.dir / f"{split}.bin", dtype=np.uint16, mode="r")
        n_pred = len(tokens) - 1
        for start in range(0, n_pred, self.seq_len):
            length = min(self.seq_len, n_pred - start)
            chunk = torch.from_numpy(tokens[start : start + length + 1].astype(np.int64))
            x = torch.zeros(self.seq_len, dtype=torch.int64)
            y = torch.zeros(self.seq_len, dtype=torch.int64)
            mask = torch.zeros(self.seq_len, dtype=torch.bool)
            x[:length], y[:length], mask[:length] = chunk[:-1], chunk[1:], True
            yield x, y, mask
