#!/bin/bash
# Build the UNPRUNED k-NN graph (Path A): same index, but per-document self-query
# with query_cut >= max doc nnz and heap_factor=0 => no query-time pruning.
#
# This removes the SeismicWave query_cut=10/heap_factor=0.7 approximation but NOT
# the index's build-time posting-list truncation, so it is the best graph the
# existing index can yield, not the exact O(n^2) graph. Honest name: "unpruned".
#
# κ=20 so one run answers BOTH open questions: exact-vs-approx AND κ10-vs-κ20
# (down-slice to κ=10 for free via Knn::new_from_serialized limit). Cost is
# κ-independent (dominated by the unpruned traversal).
#
# Does NOT touch the existing approximate graph (distinct output base).
# Restartable: refuses to clobber an existing output.
set -euo pipefail

cd /home/ec2-user/seismic
export RUSTFLAGS='-C target-cpu=native'   # feedback_always_native_cpu_flag

INDEX="indexes/seismic_bench.index.seismic"
OUTBASE="indexes/seismic_bench_unpruned_k20"
NKNN=20
QUERY_CUT=400      # > corpus max doc nnz (324) => all query terms
HEAP_FACTOR=0.0    # SPLADE dots >= 0 => never skip a block
BIN="target/release/build_knn"
LOG="build_unpruned_k20.log"

if [[ -f "${OUTBASE}.knn.seismic" ]]; then
  echo "REFUSING: ${OUTBASE}.knn.seismic already exists. Move it aside to rebuild." | tee -a "$LOG"
  exit 1
fi

{
  echo "=================================================================="
  echo "UNPRUNED k-NN build START: $(date -Is)"
  echo "  index=$INDEX  nknn=$NKNN  query_cut=$QUERY_CUT  heap_factor=$HEAP_FACTOR"
  echo "  out=${OUTBASE}.knn.seismic"
  echo "  approx-graph anchor was 699s; expect ~30-100x => plan overnight"
  echo "=================================================================="
} | tee -a "$LOG"

START=$(date +%s)
/usr/bin/time -v "$BIN" \
  -i "$INDEX" \
  --nknn "$NKNN" \
  --knn-query-cut "$QUERY_CUT" \
  --knn-heap-factor "$HEAP_FACTOR" \
  -o "$OUTBASE" 2>&1 | tee -a "$LOG"
END=$(date +%s)

{
  echo "=================================================================="
  echo "DONE: $(date -Is)   elapsed=$(( END - START ))s  ($(awk "BEGIN{printf \"%.2f\", ($END-$START)/3600}")h)"
  ls -lh "${OUTBASE}.knn.seismic" 2>/dev/null || echo "!! output missing"
  echo "=================================================================="
} | tee -a "$LOG"
