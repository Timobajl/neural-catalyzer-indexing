#!/bin/bash
#PBS -l select=1:ncpus=32:mem=200gb:scratch_ssd=50gb
#PBS -l walltime=24:00:00
# Usage: qsub hnsw_scripts/hnsw_laion_128.sh

set -euo pipefail

DIM=128
LAMBDA="0.001"
LAMBDA_LABEL="${LAMBDA//./_}"

REPO_DIR="${REPO_DIR:-/storage/brno2/home/martykant/neural-catalyzer-indexing}"
source "$REPO_DIR/config.sh"

LAION="$DATA_DIR/laion/catalyzer_d${DIM}_l${LAMBDA}/"
TARGET="$SCRATCHDIR/${DIM}_${LAMBDA_LABEL}"

LAION_ORIG="$DATA_DIR/laion/original/"

SCRIPT_DIR="$REPO_DIR/indexes/hnsw"
OUTPUT_DIR=${OUTPUT_DIR:-"$REPO_DIR/results/hnsw/laion"}

TARGET_ORIG="$SCRATCHDIR/original"

export OMP_NUM_THREADS=$PBS_NUM_PPN
export MKL_NUM_THREADS=$PBS_NUM_PPN

mkdir -p "$OUTPUT_DIR"

module add mambaforge

LOG="$OUTPUT_DIR/stdout_final_128.log"
echo "Logging output to $LOG"
exec >> "$LOG" 2>&1

echo "====================================================="
echo "Job start: $(date)"
echo "Host: $(hostname)"
echo "====================================================="

START=$(date +"%s")
echo "Copy laion ${DIM} for lambda ${LAMBDA}"
cp -r "$LAION" "$TARGET"
echo "Copy time: $(($(date +"%s") - START))s"

echo "Copy original gt (shared ground truth)"
mkdir -p "$TARGET_ORIG"
cp "$LAION_ORIG/gt.npy" "$TARGET_ORIG/"

mamba activate "$CONDA_ENV"
cd "$SCRIPT_DIR"

echo "Running HNSW with laion${DIM} (lambda ${LAMBDA})"
/usr/bin/time -v python -u hnsw_index.py \
  --xb "$TARGET/xbt.npy" \
  --xq "$TARGET/xqt.npy" \
  --gt "$TARGET_ORIG/gt.npy" \
  --label "catalyzer${DIM}_${LAMBDA_LABEL}" \
  --mode both \
  --no-save-index \
  --output-dir "$OUTPUT_DIR" \
  --metric ip

clean_scratch
