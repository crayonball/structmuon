# StructMuon

Official code for **StructMuon: Compact Core Communication by Reusing Muon History Subspaces**
(ICLR 2027). [Paper on OpenReview](https://openreview.net/forum?id=77V7BF6UKE)

## About the paper

Muon trains large models efficiently, but data-parallel training must synchronize its
gradients across devices. Low-rank compressors such as PowerSGD reduce this traffic, but
they build their projection bases separately from the optimizer, so they must either send
the bases or recompute them with SVDs.

StructMuon takes the bases from Muon itself. Muon's momentum accumulates gradient history,
and its orthogonalized update keeps paired left and right singular directions. Every worker
already holds these states, so each one rebuilds the same history subspaces locally and the
bases are never transmitted. Communication then uses three parts:

- **Core**: each worker sends a compact `r x r` core of its gradient in the shared bases.
- **Residual**: a Top-k channel carries the few large entries that fall outside the subspaces.
- **Error feedback**: whatever is not sent stays local and is added to the next gradient.

The paper proves that the communication error contracts without SVD safeguards, and gives a
nonconvex stationarity bound that tightens as the subspaces capture more of the gradient.
On GPT-2 Large and NanoGPT-124M over 25K optimizer updates, StructMuon sends 95.5-99.0% less
uplink data than Full Muon at matched validation perplexity.

## Method

For a hidden matrix, worker `i` and communication round `s`:

```
D_i   = G_i + H_i                         error-corrected input
A_i   = U^T D_i V                         core, r x r
B_i   = TopK_k(D_i - U A_i V^T)           residual message
H_i  <- D_i - (U A_i V^T + B_i)           local error feedback
D_hat = U (mean_i A_i) V^T + mean_i B_i   shared reconstruction, averaged over rounds
```

Muon then updates `M <- bM + D_hat`, `M~ = D_hat + bM`, `Q = NS5(M~)`, `X <- X - lr Q`.
The next bases come from these shared states, with a fixed row set `I` of size `r`:

```
V = qf(M~[I, :]^T)      U = qf(Q V)
```

where `qf` is the orthonormal factor of a Householder QR with a positive diagonal
(`structmuon/linalg.py`).

## Layout

| Path | Contents |
| --- | --- |
| `structmuon/handlers.py` | Per-matrix communication and update rules: StructMuon (Muon / Momentum-only / Random bases), Full Muon, PowerSGD, EF-PowerMuon, EF-PowerMuon(Top-k), EF21-Muon(Top-k), Dion, and the reconstruction probe |
| `structmuon/linalg.py` | `qf` and quintic Newton-Schulz |
| `structmuon/model.py` | GPT decoder with tied embeddings and fused (or separate) QKV (NanoGPT-124M, GPT-2 Large) |
| `structmuon/data.py` | OpenWebText / WikiText-103 tokenization and a deterministic sampler |
| `structmuon/budget.py` | Matched budgets and the payload formulas of Appendix C |
| `structmuon/train.py` | Training loop with one process per worker |
| `structmuon/analyze.py` | Summaries across seeds and uplink at target PPL |
| `configs/` | Paper settings (see below) |
| `scripts/` | Slurm templates for the main runs and the ablations |
| `tests/` | Unit tests and a 4-process consistency check |

## Setup

```bash
bash scripts/setup_env.sh          # venv at ~/structmuon-venv, or set STRUCTMUON_VENV
source ~/structmuon-venv/bin/activate
pytest -q
```

Data (GPT-2 BPE, uint16 token files). OpenWebText: the first 1.5B tokens in document order
are the training subset, followed by 2M validation and 2M test tokens.

```bash
python -m structmuon prepare --dataset wikitext103 --out data/wikitext103
python -m structmuon prepare --dataset openwebtext --out data/openwebtext --source /path/to/openwebtext/parquet
```

## Training

Each run uses four logical workers, one GPU each:

```bash
torchrun --standalone --nproc_per_node 4 -m structmuon train \
    --config configs/owt_nanogpt.yaml --set comm.method=structmuon --set seed=0 --set name=owt124m-structmuon-s0
```

The number of workers is the number of processes. On a machine with two GPUs,
`--nproc_per_node 2 --set data.micro_batch=16` keeps 128 sequences per update, but it uses two
workers instead of the paper's four, so the results are not directly comparable.

Available methods: `full_muon`, `structmuon`, `powersgd`, `ef_powermuon`, `ef_powermuon_topk`,
`ef21_muon`, `dion`. Other options:

- `comm.sync=accumulated` for one round per optimizer update instead of one per microstep.
- `comm.basis=momentum|random` for the basis ablation.
- `comm.topk=0` for Core-only.
- `comm.error_feedback=false` to turn off error feedback.
- `train.profile=true` to time forward/backward, compression, and aggregation plus update per optimizer update.

Use `python -m structmuon budget --width 768 --q 5 --k 100` to compute the matched core rank.

On Slurm:

```bash
sbatch scripts/train.sbatch configs/owt_nanogpt.yaml comm.method=dion seed=0 name=owt124m-dion-s0
bash scripts/main_runs.sh nanogpt     # every method, five seeds
bash scripts/ablations.sh
```

Each run writes the following files to `runs/<name>/`:

- `metrics.csv`: train loss, validation loss, cumulative uplink, and global reconstruction cosine and relative error.
- `probe.csv`: reconstruction diagnostics, if enabled.
- `summary.json`
- checkpoints that are resumed automatically.

To summarize the runs across seeds (mean ± SD, PPL, uplink, cosine, and uplink at target PPLs):

```bash
python -m structmuon analyze --runs runs --targets 160 140
```

## Configurations

| Config | Paper results |
| --- | --- |
| `owt_nanogpt.yaml`, `owt_gpt2large.yaml` | Main comparison at 25K updates (Table 1, matched-PPL communication, budget sensitivity) |
| `wt103_nanogpt.yaml` | WikiText-103 rank, residual, EF and basis ablations |
| `owt_nanogpt_ablation.yaml` | OpenWebText basis, residual and EF ablations, one or four rounds |
| `probe_nanogpt.yaml` | Reconstruction with Muon, SGD and AdamW history bases and PowerSGD (Figs. 2-3), residual Top-k gains |
| `owt_nanogpt_recon.yaml`, `probe_gpt2large.yaml` | Reconstruction during training at r = 94 and r = 276 |

`scripts/main_runs.sh` and `scripts/ablations.sh` submit every run with the seeds used in the paper.

## Settings

| | NanoGPT-124M | GPT-2 Large |
| --- | --- | --- |
| StructMuon `(r, k)` | (123, 100) | (357, 150) |
| Factor rank `q` | 5 | 25 |
| EF21 `K` | 7,680 | 64,000 |
| Embedding rank `q_e` | 2 | 6 |

Shared settings for both models:

- 25K updates: 1K warmup, then cosine decay to 1% of the peak.
- Muon lr 2e-2. AdamW lr 2e-4 for embeddings, biases and LayerNorm. PowerSGD uses momentum SGD at 5e-3.
- Weight decay 1e-4. Muon momentum 0.95. 5 Newton-Schulz steps.
- 4 workers x 4 microsteps x 8 sequences x 512 tokens per update.
- BF16 autocast. Gradient clipping at 1.0 before compression.
- Validation on the full split every 500 updates.

The payload is logical uplink per worker, with 32-bit values and indices. At these settings,
10K updates cost 0.1539 TB for StructMuon and 0.1541 TB for the factor methods on NanoGPT-124M,
and 3.0908 TB and 3.0966 TB on GPT-2 Large.
