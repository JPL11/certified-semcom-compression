#!/bin/bash
# One seed per array task. Edit the account/partition lines for your cluster.
#   sbatch --array=0-19 scripts/slurm/run_cell.sbatch evsemcom window pooled
#SBATCH --job-name=semcom-audit
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A_%a.log
set -euo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
TAG=$1; SPLIT=$2; PREP=$3; NREP=${4:-20}
mkdir -p out
python -B -u src/evsemcom_icnc_r7.py \
  --feats data/${TAG}_pooled.npz --recs data/${TAG}_recs.npz \
  --seed "$SLURM_ARRAY_TASK_ID" --split "$SPLIT" --prep "$PREP" --nrep "$NREP" \
  --out out/${TAG}_${SPLIT}_${PREP}_s${SLURM_ARRAY_TASK_ID}.json
