#!/bin/bash
# exp1 DISK-GRAPH sweep: identical to bench_exp1_knn_rerun.sh in every config
# (same grid, same queries, same index, RAM retrieval path for index+FI), EXCEPT
# the k-NN graph is fetched from DISK (one batched fetch per query) instead of
# being held in RAM. Run once per --disk-mode (warm | cold).
#
#   warm  = mmap; OS page cache serves adjacency rows after first touch
#           (models "graph on disk but it fits/caches" — this 354MB corpus).
#   cold  = O_DIRECT; every adjacency row is a true random device read
#           (models the v2 regime where a ~4.6GB graph can't stay resident).
#
# Results are byte-identical to the RAM run (validated), so recall/ndcg columns
# reproduce exp1_knn_rerun exactly; the ONLY thing this measures is the latency
# delta of sourcing the graph from disk, plus the portable pages/refine metric.
#
# Does NOT overwrite any existing file: new results dir + new CSV, master rows
# tagged with a distinct experiment/method.

set -e

MODE="${1:-warm}"   # warm | cold
if [[ "$MODE" != "warm" && "$MODE" != "cold" ]]; then
  echo "usage: $0 {warm|cold}" >&2; exit 1
fi

INDEX="${INDEX:-/home/ec2-user/seismic/indexes/seismic_bench.index.seismic}"
FLAT_KNN="/home/ec2-user/seismic/indexes/seismic_bench.knn.flat"
QUERIES="/home/ec2-user/seismic/data/queries.bin"
GT="/home/ec2-user/seismic/data/groundtruth.tsv"
QRELS="/home/ec2-user/seismic/data/qrels.tsv"
QUERY_IDS="/home/ec2-user/seismic/data/queries_ids.npy"
OUTDIR="/home/ec2-user/seismic/exp1_knn_disk_results"
BINARY="/home/ec2-user/seismic/target/release/perf_inverted_index"
MASTER_CSV="/home/ec2-user/seismic/benchmark_results.csv"
N_QUERIES=6980
K=10
KNN_BUILD_TIME=731
INDEX_SIZE=$(stat -c%s "$INDEX" 2>/dev/null || echo 0)
TODAY=$(date +%Y-%m-%d)

mkdir -p "$OUTDIR"

RESULTS_CSV="$OUTDIR/summary_${MODE}.csv"
echo "query_cut,heap_factor,n_knn,avg_latency_us,recall_at_10,ndcg_at_10,pages_per_refine" > "$RESULTS_CSV"

QUERY_CUTS=(3 4 5 6 7 8 9 10)
HEAP_FACTORS=(0.70 0.75 0.80 0.85 0.90 0.95 1.00 1.05 1.10)
N_KNNS=(0 2 4 6 8 10)

echo "=== exp1 DISK-GRAPH sweep: mode=$MODE (first_sorted OFF) ==="
echo "Index:   $INDEX (RAM)"
echo "Graph:   $FLAT_KNN (DISK, $MODE)"
echo "Queries: $N_QUERIES, K=$K"
echo "Grid:    qc={${QUERY_CUTS[*]}} x hf={${HEAP_FACTORS[*]}} x n_knn={${N_KNNS[*]}}"
echo "Configs: $(( ${#QUERY_CUTS[@]} * ${#HEAP_FACTORS[@]} * ${#N_KNNS[@]} ))"
echo ""

for qc in "${QUERY_CUTS[@]}"; do
  for hf in "${HEAP_FACTORS[@]}"; do
    for nk in "${N_KNNS[@]}"; do
      OUTPUT_FILE="$OUTDIR/results_${MODE}_qc${qc}_hf${hf}_nk${nk}.tsv"
      echo -n "[$MODE] qc=$qc hf=$hf n_knn=$nk ... "

      # Capture stdout (Time) and stderr (latency echo + PAGES_PER_REFINE).
      STDERR_FILE=$(mktemp)
      LATENCY=$("$BINARY" \
        -i "$INDEX" \
        -q "$QUERIES" \
        -o "$OUTPUT_FILE" \
        --n-queries "$N_QUERIES" \
        -k "$K" \
        --query-cut "$qc" \
        --heap-factor "$hf" \
        --n-knn "$nk" \
        --knn-disk-path "$FLAT_KNN" \
        --disk-mode "$MODE" \
        --component-type u16 \
        --value-type f16 \
        2>"$STDERR_FILE" | grep -oP 'Time \K[0-9]+' | tail -1)
      PAGES=$(grep -oP 'PAGES_PER_REFINE \K[0-9.]+' "$STDERR_FILE" | tail -1)
      PAGES=${PAGES:-0}
      rm -f "$STDERR_FILE"

      METRICS=$(python3 -c "
import numpy as np, math
K = $K
query_ids = np.load('$QUERY_IDS', allow_pickle=True)
qrels = {}
with open('$QRELS') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) < 4: continue
        qrels.setdefault(int(parts[0]), set()).add(int(parts[2]))
gt = {}
with open('$GT') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) < 3: continue
        gt.setdefault(int(parts[0]), set()).add(int(parts[1]))
results = {}
with open('$OUTPUT_FILE') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) < 3: continue
        qid, did, rank = int(parts[0]), int(parts[1]), int(parts[2])
        results.setdefault(qid, []).append((did, rank))
for qid in results:
    results[qid].sort(key=lambda x: x[1])
total_recall = 0.0; recall_count = 0
for qid, gt_set in gt.items():
    if qid not in results: continue
    res_set = set(d for d, _ in results[qid][:K])
    denom = min(K, len(gt_set))
    if denom > 0:
        total_recall += len(gt_set & res_set) / denom; recall_count += 1
recall = total_recall / recall_count if recall_count > 0 else 0.0
total_ndcg = 0.0; ndcg_count = 0
for qid in range(min($N_QUERIES, len(query_ids))):
    if qid not in results: continue
    msmarco_qid = int(query_ids[qid])
    if msmarco_qid not in qrels: continue
    relevant = qrels[msmarco_qid]
    if len(relevant) == 0: continue
    ndcg_count += 1
    ranked_docs = [d for d, _ in results[qid][:K]]
    dcg = sum(1.0 / math.log2(i + 2) for i, doc_id in enumerate(ranked_docs) if doc_id in relevant)
    n_rel = min(K, len(relevant))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(n_rel))
    total_ndcg += dcg / idcg if idcg > 0 else 0.0
ndcg = total_ndcg / ndcg_count if ndcg_count > 0 else 0.0
print(f'{recall:.6f},{ndcg:.6f}')
")
      RECALL=$(echo "$METRICS" | cut -d',' -f1)
      NDCG=$(echo "$METRICS" | cut -d',' -f2)

      echo "latency=${LATENCY}us  recall=${RECALL}  ndcg=${NDCG}  pages/refine=${PAGES}"
      echo "$qc,$hf,$nk,$LATENCY,$RECALL,$NDCG,$PAGES" >> "$RESULTS_CSV"
      echo "exp1_knn_disk,seismic_diskknn_${MODE}_nk${nk},disk_${MODE},inf,heap_factor,$hf,$qc,$K,$N_QUERIES,$LATENCY,,,${RECALL},${NDCG},,$KNN_BUILD_TIME,$INDEX_SIZE,$TODAY" >> "$MASTER_CSV"
    done
  done
done

echo ""
echo "=== Done ($MODE) ==="
echo "Results: $RESULTS_CSV"
