#!/bin/bash
# StructMuon ablations on NanoGPT-124M, five seeds each (Appendices E-G).
set -euo pipefail
mkdir -p logs
WT=configs/wt103_nanogpt.yaml
OWT=configs/owt_nanogpt_ablation.yaml
MAIN=configs/owt_nanogpt.yaml
run() { sbatch scripts/train.sbatch "$@"; }
for seed in 0 1 2 3 4; do
  # Residual budget at two core ranks (WikiText-103, 10K updates).
  for r in 32 94; do
    for k in 0 50 100 150 200; do
      run $WT comm.rank=$r comm.topk=$k train.updates=10000 seed=$seed name=wt103-r$r-k$k-s$seed
    done
  done
  # Basis construction, Core-only and w/o EF, on both datasets.
  for cfg in $WT $OWT; do
    tag=$(basename $cfg .yaml)
    for basis in random momentum muon; do
      run $cfg comm.basis=$basis seed=$seed name=$tag-basis-$basis-s$seed
    done
    run $cfg comm.topk=0 seed=$seed name=$tag-core-only-s$seed
    run $cfg comm.error_feedback=false seed=$seed name=$tag-no-ef-s$seed
  done
  # One accumulated round per update instead of four.
  run $MAIN comm.sync=accumulated seed=$seed name=owt-nanogpt-structmuon-R1-s$seed
  # Budget sensitivity: q_ref = 3, 5, 8 with matched core ranks 94, 123, 156.
  for pair in 3:94 8:156; do
    q=${pair%%:*}; r=${pair##*:}
    run $MAIN comm.method=structmuon comm.rank=$r seed=$seed name=owt-nanogpt-structmuon-q$q-s$seed
    run $MAIN comm.method=ef_powermuon comm.factor_rank=$q seed=$seed name=owt-nanogpt-ef_powermuon-q$q-s$seed
  done
done
# Reconstruction diagnostics (Figures 2-3).
for seed in 0 1 2 3 4; do
  run configs/probe_nanogpt.yaml seed=$seed name=probe-nanogpt-s$seed
done
