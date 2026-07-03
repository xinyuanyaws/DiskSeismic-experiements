#!/usr/bin/env bash
# Build an L2-clustered SII index with params IDENTICAL to the dot-clustered seismic_bench
# (only clustering-algorithm differs), then run the iso-recall fixed-K' coverage sweep.
# Compare docs/q & blocks/q at recall 0.92 vs the dot-clustered baseline (iso_kprime.txt).
set -euo pipefail
cd /home/ec2-user/seismic
export RUSTFLAGS="-C target-cpu=native"

OUT=iso_recall_out
IDX_BASE=indexes/seismic_bench_l2          # builder appends .index.seismic
IDX=$IDX_BASE.index.seismic
FI=/tmp/sii_l2_fi.flat
Q=data/queries.bin
GT=data/groundtruth.tsv

echo "[l2] === build L2-clustered index $(date -u +%FT%TZ) ==="
if [ ! -f "$IDX" ]; then
  ./target/release/build_inverted_index \
    -i data/documents.bin -o $IDX_BASE \
    --n-postings 4000 --centroid-fraction 0.1 --summary-energy 0.4 \
    --clustering-algorithm random-kmeans-inverted-index-approx-l2 \
    --kmeans-doc-cut 15 --kmeans-pruning-factor 0.005 --min-cluster-size 5 \
    --pruning-strategy global-threshold --max-fraction 1.5 --value-type f16
else
  echo "[l2] index already exists, skipping build"
fi
ls -lh $IDX | awk '{print "[l2] index:", $5}'

echo "[l2] === iso-recall fixed-K' sweep on L2 index (cold, 1000 q, qc3) ==="
./target/release/sii_disk_bench \
  --index-file $IDX --query-file $Q --gt $GT --flat-fi-path $FI \
  --k 10 --query-cut 3 --n-bench 1000 --sii-only \
  --select-mode kprime --kprime 12,15,20,25,30,40,55 \
  > $OUT/iso_kprime_l2.txt 2>$OUT/iso_kprime_l2.err

echo "[l2] finished $(date -u +%FT%TZ)"
echo "--- L2-clustered fixed-K' ---"; cat $OUT/iso_kprime_l2.txt
touch $OUT/L2_DONE
