#!/bin/bash
#PBS -l select=1:ncpus=32:mem=16gb:scratch_ssd=5gb:cluster=halmir
#PBS -l walltime=02:00:00
# Usage: qsub lmi_scripts/lmi_bigann_standardized.sh
# LMI on BigANN-1M in the original space with the classifier input standardized.

set -euo pipefail

REPO_DIR="${REPO_DIR:-/storage/brno2/home/martykant/neural-catalyzer-indexing}"
source "$REPO_DIR/config.sh"
SCRIPT_DIR="$REPO_DIR/indexes/lmi"
OUTPUT_DIR=${OUTPUT_DIR:-"$REPO_DIR/results/lmi/bigann/standardized"}

BIGANN_ORIG="$DATA_DIR/bigann/original/"
TARGET_ORIG="$SCRATCHDIR/original"

export OMP_NUM_THREADS=$PBS_NUM_PPN
export MKL_NUM_THREADS=$PBS_NUM_PPN

mkdir -p $OUTPUT_DIR

module add mambaforge

LOG="$OUTPUT_DIR/stdout.log"
echo "Logging output to $LOG"
exec >> "$LOG" 2>&1

echo "====================================================="
echo "Job start: $(date)"
echo "Host: $(hostname)"
echo "====================================================="

echo "Copy bigann original"
cp -r "$BIGANN_ORIG" "$TARGET_ORIG"

mamba activate "$CONDA_ENV"
cd $SCRIPT_DIR

echo "Running LMI with bigann_original, standardized input"
/usr/bin/time -v python -u lmi_index.py \
  --xb $TARGET_ORIG/xb.npy \
  --xq $TARGET_ORIG/xq.npy \
  --gt $TARGET_ORIG/gt.npy \
  --label original \
  --output-dir $OUTPUT_DIR \
  --metric l2 \
  --standardize

clean_scratch
