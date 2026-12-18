#!/bin/bash
# Main OpenWebText comparison (Table 1, Figures 4-5): every method at the matched budget, five seeds.
#   bash scripts/main_runs.sh nanogpt   or   bash scripts/main_runs.sh gpt2large
set -euo pipefail
MODEL=${1:-nanogpt}
CONFIG=configs/owt_${MODEL}.yaml
mkdir -p logs
for seed in 0 1 2 3 4; do
  for method in full_muon structmuon ef_powermuon ef_powermuon_topk ef21_muon; do
    sbatch scripts/train.sbatch "$CONFIG" comm.method=$method seed=$seed name=owt-$MODEL-$method-s$seed
  done
  sbatch scripts/train.sbatch "$CONFIG" comm.method=powersgd seed=$seed name=owt-$MODEL-powersgd-s$seed
  sbatch scripts/train.sbatch "$CONFIG" comm.method=dion seed=$seed name=owt-$MODEL-dion-s$seed
done
