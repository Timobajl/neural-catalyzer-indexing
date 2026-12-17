#!/bin/bash
#PBS -l select=1:ncpus=16:mem=44gb:scratch_ssd=200gb
#PBS -l walltime=04:00:00
# Usage: qsub knn_scripts/knn_top.sh

set -euo pipefail

PAIRS_1M=(
    "bigann 16 0.01"
    "bigann 32 0.0007"
    "bigann 64 0.0002"
    "bigann 128 0.0001"
    "deep1b 16 0.02"
    "deep1b 32 0.005"
    "deep1b 64 0.0002"
    "deep1b 96 0.0002"
)

LAION_PAIRS=(
    "16 0.1"
    "32 0.001"
    "64 0.0002"
    "128 0.001"
    "768 0.0005"
)

REPO_DIR="${REPO_DIR:-/storage/brno2/home/martykant/neural-catalyzer-indexing}"
source "$REPO_DIR/config.sh"
SCRIPT_DIR="$REPO_DIR/other-experiments"
DATA="$DATA_DIR"
RESULTS="$REPO_DIR/results/knn"
LAION_GT="$SCRATCHDIR/gt_laion_1m.npy"

export OMP_NUM_THREADS=$PBS_NUM_PPN
export MKL_NUM_THREADS=$PBS_NUM_PPN

module add mambaforge

mkdir -p "$RESULTS/bigann" "$RESULTS/deep1b" "$RESULTS/laion"
LOG="$RESULTS/stdout_top.log"
echo "Logging output to $LOG"
exec >> "$LOG" 2>&1

echo "====================================================="
echo "Job start: $(date)"
echo "Host: $(hostname)"
echo "====================================================="

mamba activate "$CONDA_ENV"
cd "$SCRIPT_DIR"

run_knn () {
    local DB="$1"; shift
    local LABEL="$1"; shift
    local XB="$1"; shift
    local XQ="$1"; shift

    /usr/bin/time -v python -u knn.py \
      --xb "$XB" \
      --xq "$XQ" \
      --label "$LABEL" \
      --top-list 50,100 \
      --output-dir "$RESULTS/$DB" \
      --output-name knn_top_results.csv \
      "$@"
}

# 1. BigANN-1M and Deep1B-1M
for DB in bigann deep1b; do
    echo "Copy $DB original"
    cp -r "$DATA/$DB/original" "$SCRATCHDIR/$DB"

    run_knn "$DB" original "$SCRATCHDIR/$DB/xb.npy" "$SCRATCHDIR/$DB/xq.npy" --gt "$SCRATCHDIR/$DB/gt.npy"
done

for pair in "${PAIRS_1M[@]}"; do
    read -r DB DIM LAMBDA <<< "$pair"
    LAMBDA_LABEL="${LAMBDA//./_}"
    TARGET="$SCRATCHDIR/${DB}_${DIM}_${LAMBDA_LABEL}"

    echo "Copy $DB $DIM for lambda $LAMBDA"
    cp -r "$DATA/$DB/catalyzer_d${DIM}_l${LAMBDA}" "$TARGET"

    run_knn "$DB" "catalyzer${DIM}_${LAMBDA_LABEL}" "$TARGET/xbt.npy" "$TARGET/xqt.npy" --gt "$SCRATCHDIR/$DB/gt.npy"

    rm -rf "$TARGET"
done

# 2. LAION
echo "Copy laion original"
mkdir -p "$SCRATCHDIR/laion_original"
cp "$DATA/laion/original/xb.npy" "$DATA/laion/original/xq.npy" "$SCRATCHDIR/laion_original/"

run_knn laion original "$SCRATCHDIR/laion_original/xb.npy" "$SCRATCHDIR/laion_original/xq.npy" \
  --n-samples 1000000 --metric ip --gt-out "$LAION_GT"

rm -rf "$SCRATCHDIR/laion_original"

for pair in "${LAION_PAIRS[@]}"; do
    read -r DIM LAMBDA <<< "$pair"
    LAMBDA_LABEL="${LAMBDA//./_}"
    CAT="$SCRATCHDIR/laion_${DIM}_${LAMBDA_LABEL}"

    echo "Copy laion $DIM for lambda $LAMBDA"
    mkdir -p "$CAT"
    cp "$DATA/laion/catalyzer_d${DIM}_l${LAMBDA}/xbt.npy" "$DATA/laion/catalyzer_d${DIM}_l${LAMBDA}/xqt.npy" "$CAT/"

    run_knn laion "catalyzer${DIM}_${LAMBDA_LABEL}" "$CAT/xbt.npy" "$CAT/xqt.npy" \
      --n-samples 1000000 --metric ip --gt "$LAION_GT"

    rm -rf "$CAT"
done

clean_scratch
