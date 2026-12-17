#!/bin/bash
# Downloads the Neural Partitioner at the commit used in the thesis, applies
# neural-partitioner.patch and copies the result into indexes/neural-partitioner/.
# The original repository has no license, so its code is not part of this repository.
# Usage (from the repository root): bash indexes/neural-partitioner/download.sh

set -euo pipefail

REPO_DIR="${REPO_DIR:-$PWD}"
SCRIPT_DIR="$REPO_DIR/indexes/neural-partitioner"
NP_URL="https://github.com/abrar-fahim/Neural-Partitioner.git"
NP_COMMIT="3d8d817c0dab06e34a991923a27d5afd7854d2af"
CLONE_DIR="$REPO_DIR/tmp/neural-partitioner"

rm -rf "$CLONE_DIR"
git clone -q "$NP_URL" "$CLONE_DIR"
git -C "$CLONE_DIR" checkout -q "$NP_COMMIT"
git -C "$CLONE_DIR" apply "$SCRIPT_DIR/neural-partitioner.patch"
rm -rf "$CLONE_DIR/.git"
cp -r "$CLONE_DIR/." "$SCRIPT_DIR/"
rm -rf "$CLONE_DIR"
echo "Neural Partitioner $NP_COMMIT with neural-partitioner.patch is in $SCRIPT_DIR"
