#!/bin/bash
# One training run on one node with 4 GPUs, one process per logical worker.
#   sbatch scripts/train.sbatch configs/owt_nanogpt.yaml comm.method=structmuon seed=0 name=owt124m-structmuon-s0
#SBATCH --job-name=structmuon
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=72:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
CONFIG=$1; shift
SETS=()
for kv in "$@"; do SETS+=(--set "$kv"); done
source "${STRUCTMUON_VENV:-$HOME/structmuon-venv}/bin/activate"
export OMP_NUM_THREADS=4
torchrun --standalone --nproc_per_node 4 -m structmuon train --config "$CONFIG" "${SETS[@]}"
