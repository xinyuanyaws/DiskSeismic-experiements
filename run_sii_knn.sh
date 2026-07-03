#!/bin/bash
# SII + k-NN graph single-hop refine sweep (NATIVE build).
#
# Mirrors the 6/1 native SII setup (sii_eval, same index/queries/GT/qrels,
# N_QUERIES=6980, K=10, same kprime grid) and adds the k-NN graph refine via
# --n-knn over {0,2,4,6,8,10}. n_knn=0 reproduces the 6/1 SII baseline.
#
# Usage:
#   run_sii_knn.sh ram   <tag>   -> graph in RAM    (--knn-path)
#   run_sii_knn.sh warm  <tag>   -> graph on disk, hot/mmap (--knn-disk-path --disk-mode warm)
# Optional env: INDEX, KNN_RAM, KNN_FLAT, OUTROOT, MASTER_TAG
#
# Writes a per-mode CSV (does NOT overwrite) + master rows tagged distinctly.

set -e
MODE="${1:-ram}"          # ram | warm
TAG="${2:-regular}"       # label for index (regular | skipsingleton)
case "$MODE" in ram|warm) ;; *) echo "usage: $0 {ram|warm} <tag>"; exit 1;; esac

INDEX="${INDEX:-/home/ec2-user/seismic/indexes/seismic_bench.index.seismic}"
KNN_RAM="${KNN_RAM:-/home/ec2-user/seismic/indexes/seismic_bench.knn.seismic}"
KNN_FLAT="${KNN_FLAT:-/home/ec2-user/seismic/indexes/seismic_bench.knn.flat}"
QUERIES="/home/ec2-user/seismic/data/queries.bin"
GT="/home/ec2-user/seismic/data/groundtruth.tsv"
QRELS="/home/ec2-user/seismic/data/qrels.tsv"
QUERY_IDS="/home/ec2-user/seismic/data/queries_ids.npy"
NDCG_SCRIPT="/home/ec2-user/seismic/compute_ndcg.py"
SII_BIN="/home/ec2-user/seismic/target/release/sii_eval"
N_QUERIES=6980
K=10
INDEX_SIZE=$(stat -c%s "$INDEX")
TODAY=$(date +%Y-%m-%d)
OUTROOT="${OUTROOT:-/home/ec2-user/seismic/sii_knn_results}"
OUTDIR="$OUTROOT/${TAG}_${MODE}"
CSV="$OUTROOT/summary_${TAG}_${MODE}.csv"
MASTER="/home/ec2-user/seismic/benchmark_results.csv"
MASTER_TAG="${MASTER_TAG:-exp1_sii_knn_${TAG}_${MODE}}"

mkdir -p "$OUTDIR"
# Idempotent: only write the header if the summary doesn't already exist, so a
# resume after a tmux kill keeps prior rows.
[ -f "$CSV" ] || echo "query_cut,kprime,n_knn,avg_latency_us,recall_at_10,ndcg_at_10" > "$CSV"

QUERY_CUTS=(3 4 5 6 7 8 9 10)
KPRIME_VALUES="10,15,20,25,30,40,50,75,100,150"
N_KNNS=(0 2 4 6 8 10)
# Expected K' rows per (qc,nk) block = number of comma-separated kprime values.
N_KPRIME=$(awk -F',' '{print NF}' <<< "$KPRIME_VALUES")

if [ "$MODE" = "ram" ]; then GRAPH_ARGS=(--knn-path "$KNN_RAM"); else GRAPH_ARGS=(--knn-disk-path "$KNN_FLAT" --disk-mode warm); fi

echo "=== SII + k-NN graph ($MODE, index=$TAG) NATIVE ==="
echo "Index: $INDEX"
echo "Graph: $([ "$MODE" = ram ] && echo "$KNN_RAM (RAM)" || echo "$KNN_FLAT (disk warm)")"
echo "Grid:  qc={${QUERY_CUTS[*]}} x K'={$KPRIME_VALUES} x n_knn={${N_KNNS[*]}}"
echo ""

for qc in "${QUERY_CUTS[@]}"; do
  for nk in "${N_KNNS[@]}"; do
    QC_DIR="$OUTDIR/qc${qc}_nk${nk}"
    QC_CSV="$OUTDIR/qc${qc}_nk${nk}.csv"

    # Resume skip-guard: a (qc,nk) block is complete if all N_KPRIME rows are in
    # the summary CSV. Skip it to avoid duplicate master rows on resume.
    NK_DONE=$(awk -F',' -v q="$qc" -v n="$nk" 'NR>1 && $1==q && $3==n' "$CSV" 2>/dev/null | wc -l)
    if [ "$NK_DONE" -ge "$N_KPRIME" ]; then
      echo "[$TAG/$MODE] qc=$qc n_knn=$nk ... SKIP (already $NK_DONE K')"
      continue
    fi
    echo -n "[$TAG/$MODE] qc=$qc n_knn=$nk ... "

    "$SII_BIN" \
      -i "$INDEX" -q "$QUERIES" --gt "$GT" \
      -k "$K" --query-cut "$qc" --kprime "$KPRIME_VALUES" \
      --n-queries "$N_QUERIES" --warmup 200 \
      --n-knn "$nk" "${GRAPH_ARGS[@]}" \
      --output-csv "$QC_CSV" --output-dir "$QC_DIR" 2>/dev/null | grep -v "." >/dev/null || true

    # Parse per-K' CSV (kprime,recall,avg,p50,p95,docs), compute NDCG, append.
    # NOTE: sii_eval writes the QC_CSV WITHOUT a trailing newline, so the final
    # K' row (e.g. K'=150) has no '\n'. The `|| [ -n "$kp" ]` keeps `read` from
    # silently dropping that last line.
    tail -n +2 "$QC_CSV" | while IFS=',' read -r kp recall avg p50 p95 docs || [ -n "$kp" ]; do
      RESULT_FILE="$QC_DIR/results_kp${kp}.tsv"
      NDCG=$(python3 "$NDCG_SCRIPT" "$RESULT_FILE" "$K" 2>/dev/null)
      echo "$qc,$kp,$nk,$avg,$recall,$NDCG" >> "$CSV"
      echo "$MASTER_TAG,sii_knn_nk${nk},ram,inf,kprime,$kp,$qc,$K,$N_QUERIES,$avg,$p50,$p95,$recall,$NDCG,,253,$INDEX_SIZE,$TODAY" >> "$MASTER"
    done
    # Count this block's rows in the SUMMARY (not the no-trailing-newline QC_CSV)
    # so the reported count matches what was actually recorded.
    echo "done ($(awk -F',' -v q="$qc" -v n="$nk" 'NR>1 && $1==q && $3==n' "$CSV" | wc -l) K' values)"
  done
done

echo ""
echo "=== Done ($TAG/$MODE) ==="
echo "Results: $CSV"
