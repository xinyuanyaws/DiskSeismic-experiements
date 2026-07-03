#!/usr/bin/env bash
# Iso-recall comparison: fixed-K' vs relative-theta block selection on the SII disk path.
# Goal: at matched recall (~0.92), does theta read FEWER blocks/docs (= less corpus coverage)
# than fixed-K'? Recall/docs/blocks are deterministic; cold mode also gives representative latency.
set -euo pipefail
cd /home/ec2-user/seismic

BIN=./target/release/sii_disk_bench
IDX=indexes/seismic_bench.index.seismic
Q=data/queries.bin
GT=data/groundtruth.tsv
FI=/tmp/sii_v1_fi.flat          # V1-format flat FI (already built); MmapForwardIndex::open parses V1
OUT=iso_recall_out
NB=1000                          # queries; cold evicts full mmap/query (~150ms) so keep moderate
QC=3                             # query_cut=3 matches the dup_fetch distinct-coverage run

echo "[iso] start $(date -u +%FT%TZ)  n_bench=$NB query_cut=$QC cold=true"

echo "[iso] === fixed-K' sweep ==="
RUSTFLAGS="-C target-cpu=native" $BIN \
  --index-file $IDX --query-file $Q --gt $GT --flat-fi-path $FI \
  --k 10 --query-cut $QC --n-bench $NB --sii-only \
  --select-mode kprime --kprime 12,15,20,25,30,40,55 \
  > $OUT/iso_kprime.txt 2>$OUT/iso_kprime.err

echo "[iso] === relative-theta sweep ==="
RUSTFLAGS="-C target-cpu=native" $BIN \
  --index-file $IDX --query-file $Q --gt $GT --flat-fi-path $FI \
  --k 10 --query-cut $QC --n-bench $NB --sii-only \
  --select-mode theta --theta 0.55,0.60,0.65,0.70,0.72,0.75,0.80 \
  > $OUT/iso_theta.txt 2>$OUT/iso_theta.err

echo "[iso] finished $(date -u +%FT%TZ)"
echo "--- fixed-K' ---"; cat $OUT/iso_kprime.txt
echo "--- theta ---";    cat $OUT/iso_theta.txt
touch $OUT/ISO_DONE
