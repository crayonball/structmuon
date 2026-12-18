#!/bin/bash
# StructMuon ablations and diagnostics on NanoGPT-124M, five seeds each (see Table 9 of the paper).
set -euo pipefail
mkdir -p logs
WT=configs/wt103_nanogpt.yaml            # r = 94, k = 150, 15K updates
OWT=configs/owt_nanogpt_ablation.yaml    # r = 94, k = 100, 15K updates
MAIN=configs/owt_nanogpt.yaml            # r = 123, k = 100, 25K updates
run() { sbatch scripts/train.sbatch "$@"; }
for seed in 0 1 2 3 4; do
  # WikiText-103: residual budget at r = 32, 94 (results at 10K of a 15K schedule).
  for r in 32 94; do
    for k in 0 50 100 150 200; do
      run $WT comm.rank=$r comm.topk=$k seed=$seed name=wt103-r$r-k$k-s$seed
    done
  done
  # WikiText-103: StructMuon (k = 150), Core-only (k = 0) and w/o EF (k = 150) at r = 32, 64, 94.
  for r in 32 64 94; do
    run $WT comm.rank=$r seed=$seed name=wt103-r$r-structmuon-s$seed
    run $WT comm.rank=$r comm.topk=0 seed=$seed name=wt103-r$r-core-only-s$seed
    run $WT comm.rank=$r comm.error_feedback=false seed=$seed name=wt103-r$r-no-ef-s$seed
  done
  # Basis construction on both datasets: Random, Momentum-only, Muon history.
  for cfg in $WT $OWT; do
    tag=$(basename $cfg .yaml)
    for basis in random momentum muon; do
      run $cfg comm.basis=$basis seed=$seed name=$tag-basis-$basis-s$seed
    done
  done
  # OpenWebText residual / EF ablation with four rounds or one accumulated round (through 10K).
  for sync in microstep accumulated; do
    run $OWT comm.sync=$sync train.updates=10000 seed=$seed name=owt-abl-$sync-structmuon-s$seed
    run $OWT comm.sync=$sync train.updates=10000 comm.topk=0 seed=$seed name=owt-abl-$sync-core-only-s$seed
    run $OWT comm.sync=$sync train.updates=10000 comm.error_feedback=false seed=$seed name=owt-abl-$sync-no-ef-s$seed
  done
  # Budget sensitivity: q_ref = 3, 8 (q_ref = 5 is the main comparison), core ranks 94, 156.
  for pair in 3:94 8:156; do
    q=${pair%%:*}; r=${pair##*:}
    run $MAIN comm.method=structmuon comm.rank=$r seed=$seed name=owt-nanogpt-q$q-structmuon-s$seed
    for method in powersgd ef_powermuon ef_powermuon_topk dion; do
      run $MAIN comm.method=$method comm.factor_rank=$q seed=$seed name=owt-nanogpt-q$q-$method-s$seed
    done
    run $MAIN comm.method=ef21_muon comm.ef21_k=$((2 * 768 * q)) seed=$seed name=owt-nanogpt-q$q-ef21_muon-s$seed
  done
  # Reconstruction diagnostics.
  run configs/probe_nanogpt.yaml seed=$seed name=probe-nanogpt-s$seed
  run configs/owt_nanogpt_recon.yaml seed=$seed name=recon-nanogpt-r94-s$seed
  run configs/probe_gpt2large.yaml seed=$seed name=recon-gpt2large-r276-s$seed
done
