#!/usr/bin/env bash
# Run every (encoder, split, prep, seed) cell in scripts/tasks.txt, then
# aggregate. Needs <tag>_pooled.npz and <tag>_recs.npz in data/.
# Each cell takes about 9 minutes on one CPU core.
#   JOBS=8 bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=${JOBS:-4}
mkdir -p out logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

run_one() {
  TAG=$1; SPLIT=$2; PREP=$3; S=$4
  python -B -u src/evsemcom_icnc_r7.py \
    --feats data/${TAG}_pooled.npz --recs data/${TAG}_recs.npz \
    --seed "$S" --split "$SPLIT" --prep "$PREP" --nrep 20 \
    --out out/${TAG}_${SPLIT}_${PREP}_s${S}.json \
    > logs/${TAG}_${SPLIT}_${PREP}_s${S}.log 2>&1
}
export -f run_one
xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _ < scripts/tasks.txt

awk '{print $1, $2, $3}' scripts/tasks.txt | sort -u | while read -r TAG SPLIT PREP; do
  python src/evsemcom_icnc_r7_agg.py out "$TAG" "$SPLIT" "$PREP"
done
echo "aggregates written to out/agg_*.json"
