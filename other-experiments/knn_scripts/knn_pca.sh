#!/bin/bash
#PBS -l select=1:ncpus=16:mem=44gb:scratch_ssd=200gb
#PBS -l walltime=2:00:00
# Usage: qsub knn_scripts/knn_pca.sh
# PCA baseline on Deep1B-1M and the LAION 1M subset (BigANN-1M: knn_bigann.sh), fitted on the
# training vectors of the catalyzer (original/xt.npy), with and without l2-normalization.

set -euo pipefail

REPO_DIR="${REPO_DIR:-/storage/brno2/home/martykant/neural-catalyzer-indexing}"
source "$REPO_DIR/config.sh"
SCRIPT_DIR="$REPO_DIR/other-experiments"
DEEP1B="$SCRATCHDIR/deep1b"
LAION="$SCRATCHDIR/laion"
GT_LAION="$SCRATCHDIR/gt_laion_1m.npy"

export OMP_NUM_THREADS=$PBS_NUM_PPN
export MKL_NUM_THREADS=$PBS_NUM_PPN

module add mambaforge

LOG="$REPO_DIR/results/knn/stdout_knn_pca.log"
echo "Logging output to $LOG"
exec >> "$LOG" 2>&1

echo "====================================================="
echo "Job start: $(date)"
echo "Host: $(hostname)"
echo "====================================================="

START=$(date +"%s")
echo "Copy deep1b and laion original"
cp -r "$DATA_DIR/deep1b/original" "$DEEP1B"
cp -r "$DATA_DIR/laion/original" "$LAION"
echo "Copy time: $(($(date +"%s") - START))s"

cd "$SCRIPT_DIR"
mamba activate "$CONDA_ENV"

# 1. Deep1B-1M, Euclidean distance
for dim in 16 32 64 96; do
  /usr/bin/time -v python -u knn.py \
    --xb "$DEEP1B/xb.npy" --xq "$DEEP1B/xq.npy" --gt "$DEEP1B/gt.npy" \
    --xt "$DEEP1B/xt.npy" --label pca${dim}_norm --pca-dim ${dim} --metric l2 \
    --output-dir "$REPO_DIR/results/knn/deep1b" --output-name knn_ceiling_results_pca.csv

  /usr/bin/time -v python -u knn.py \
    --xb "$DEEP1B/xb.npy" --xq "$DEEP1B/xq.npy" --gt "$DEEP1B/gt.npy" \
    --xt "$DEEP1B/xt.npy" --label pca${dim} --pca-dim ${dim} --no-pca-normalize --metric l2 \
    --output-dir "$REPO_DIR/results/knn/deep1b" --output-name knn_ceiling_results_pca.csv
done

# 2. LAION 1M subset: inner-product ground truth of the subset as in knn_laion.sh, then the PCA,
#    searched with Euclidean distance, which the mean subtracted by the PCA does not change
/usr/bin/time -v python -u knn.py \
  --xb "$LAION/xb.npy" --xq "$LAION/xq.npy" --label original --n-samples 1000000 \
  --gt-out "$GT_LAION" --metric ip --output-dir "$SCRATCHDIR"
for dim in 16 32 64 128 768; do
  /usr/bin/time -v python -u knn.py \
    --xb "$LAION/xb.npy" --xq "$LAION/xq.npy" --gt "$GT_LAION" --n-samples 1000000 \
    --xt "$LAION/xt.npy" --label pca${dim}_norm --pca-dim ${dim} --metric l2 \
    --output-dir "$REPO_DIR/results/knn/laion" --output-name knn_ceiling_results_pca.csv

  /usr/bin/time -v python -u knn.py \
    --xb "$LAION/xb.npy" --xq "$LAION/xq.npy" --gt "$GT_LAION" --n-samples 1000000 \
    --xt "$LAION/xt.npy" --label pca${dim} --pca-dim ${dim} --no-pca-normalize --metric l2 \
    --output-dir "$REPO_DIR/results/knn/laion" --output-name knn_ceiling_results_pca.csv
done

clean_scratch
