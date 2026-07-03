#!/bin/bash
# SII pure RAM benchmark: sweep K' values
# Runs sii_ram_bench, then computes NDCG per K' and appends to master CSV.

set -e

INDEX="${INDEX:-/home/ec2-user/seismic/indexes/seismic_bench.index.seismic}"
QUERIES="/home/ec2-user/seismic/data/queries.bin"
GT="/home/ec2-user/seismic/data/groundtruth.tsv"
BINARY="/home/ec2-user/seismic/target/release/sii_ram_bench"
MASTER_CSV="/home/ec2-user/seismic/benchmark_results.csv"
NDCG_SCRIPT="/home/ec2-user/seismic/compute_ndcg.py"
OUTPUT_CSV="/tmp/sii_ram_results.csv"
OUTPUT_DIR="/tmp/sii_ram_results"
N_QUERIES=6980
K=10
QUERY_CUTS=(3 4 5 6 7 8 9 10)
KPRIME_VALUES="10,15,20,25,30,40,50,75,100,150,200"
INDEX_BUILD_TIME=202
INDEX_SIZE=$(stat -c%s "$INDEX" 2>/dev/null || echo 0)
TODAY=$(date +%Y-%m-%d)

echo "=== SII Pure RAM Benchmark (query_cut sweep) ==="
echo "Index: $INDEX"
echo "K' values: $KPRIME_VALUES"
echo "Query cuts: ${QUERY_CUTS[*]}"
echo ""

for QUERY_CUT in "${QUERY_CUTS[@]}"; do
  echo "--- query_cut=$QUERY_CUT ---"
  QC_OUTPUT_CSV="/tmp/sii_ram_results_qc${QUERY_CUT}.csv"
  QC_OUTPUT_DIR="/tmp/sii_ram_results_qc${QUERY_CUT}"

  "$BINARY" \
    -i "$INDEX" \
    -q "$QUERIES" \
    --gt "$GT" \
    -k "$K" \
    --query-cut "$QUERY_CUT" \
    --kprime "$KPRIME_VALUES" \
    --n-queries "$N_QUERIES" \
    --warmup 200 \
    --output-csv "$QC_OUTPUT_CSV" \
    --output-dir "$QC_OUTPUT_DIR"

  echo ""
  echo "  Computing NDCG (qc=$QUERY_CUT)..."

  tail -n +2 "$QC_OUTPUT_CSV" | while IFS=',' read -r kp recall avg p50 p95; do
    RESULT_FILE="$QC_OUTPUT_DIR/results_kp${kp}.tsv"
    NDCG=$(python3 "$NDCG_SCRIPT" "$RESULT_FILE" "$K")
    echo "  qc=$QUERY_CUT K'=$kp  recall=$recall  ndcg=$NDCG  avg=${avg}us"
    echo "exp1_ram,sii,ram,inf,kprime,$kp,$QUERY_CUT,$K,$N_QUERIES,$avg,$p50,$p95,$recall,$NDCG,,$INDEX_BUILD_TIME,$INDEX_SIZE,$TODAY" >> "$MASTER_CSV"
  done
  echo ""
done

echo "=== Done ==="
echo "Results appended to: $MASTER_CSV"
