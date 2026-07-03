#!/bin/bash
# A/B test: first_sorted TRUE vs FALSE, identical queries, warm.
# docs/query is IO-independent — isolates the traversal-order effect.
cd /home/ec2-user/seismic
BIN=./target/release/seismic_disk_eval
COMMON=(--fixed-overhead indexes/fixed_overhead.index
        --fi-v2 indexes/forward_index_v2.flat
        --query-file data/queries.bin
        --gt data/groundtruth.tsv
        --query-cut 5 --heap-factor 0.90 --k 10 --n-queries 500)

echo "### A: first_sorted=TRUE ###"
"$BIN" "${COMMON[@]}" --first-sorted true  --output-csv /tmp/seismic_fs_true.csv  2>&1

echo "### B: first_sorted=FALSE ###"
"$BIN" "${COMMON[@]}" --first-sorted false --output-csv /tmp/seismic_fs_false.csv 2>&1

echo "### DONE ###"
