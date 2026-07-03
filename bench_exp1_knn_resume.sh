#!/bin/bash
# exp1 RERUN: pure-RAM native SEISMIC sweep WITH k-NN graph refinement.
#
# Faithful to experiment_report_exp1.md §9: first_sorted OFF (no --first-sorted).
# Adds an n_knn dimension on top of the exp1 (query_cut, heap_factor) grid, using
# the precomputed graph seismic_bench.knn.seismic attached via --knn-path.
#   - n_knn=0 rows reproduce the exp1 SEISMIC baseline (validation anchor).
#   - n_knn>0 rows measure the graph's recall/latency effect.
#
# Per-invocation execution (reloads index each run) inside tmux, as requested.
# Writes to a NEW results dir + CSV; appends rows to the master benchmark_results.csv
# with a distinct experiment tag. Does not overwrite any existing file.

set -e

INDEX="${INDEX:-/home/ec2-user/seismic/indexes/seismic_bench.index.seismic}"
KNN_PATH="/home/ec2-user/seismic/indexes/seismic_bench.knn.seismic"
QUERIES="/home/ec2-user/seismic/data/queries.bin"
GT="/home/ec2-user/seismic/data/groundtruth.tsv"
QRELS="/home/ec2-user/seismic/data/qrels.tsv"
QUERY_IDS="/home/ec2-user/seismic/data/queries_ids.npy"
OUTDIR="/home/ec2-user/seismic/exp1_knn_rerun_results"
BINARY="/home/ec2-user/seismic/target/release/perf_inverted_index"
MASTER_CSV="/home/ec2-user/seismic/benchmark_results.csv"
N_QUERIES=6980
K=10
INDEX_BUILD_TIME=202
KNN_BUILD_TIME=731   # 699s graph + 32s load, from knn_graph_build_log.txt
INDEX_SIZE=$(stat -c%s "$INDEX" 2>/dev/null || echo 0)
TODAY=$(date +%Y-%m-%d)

mkdir -p "$OUTDIR"

RESULTS_CSV="$OUTDIR/summary.csv"
[ -f "$RESULTS_CSV" ] || echo "query_cut,heap_factor,n_knn,avg_latency_us,recall_at_10,ndcg_at_10" > "$RESULTS_CSV"

QUERY_CUTS=(3 4 5 6 7 8 9 10)
HEAP_FACTORS=(0.70 0.75 0.80 0.85 0.90 0.95 1.00 1.05 1.10)
N_KNNS=(0 2 4 6 8 10)

echo "=== exp1 RESUME: SEISMIC + k-NN graph (first_sorted OFF) ==="
echo "Index:   $INDEX"
echo "Graph:   $KNN_PATH"
echo "Queries: $N_QUERIES, K=$K"
echo "Grid:    qc={${QUERY_CUTS[*]}} x hf={${HEAP_FACTORS[*]}} x n_knn={${N_KNNS[*]}}"
echo "Configs: $(( ${#QUERY_CUTS[@]} * ${#HEAP_FACTORS[@]} * ${#N_KNNS[@]} ))"
echo ""

for qc in "${QUERY_CUTS[@]}"; do
  for hf in "${HEAP_FACTORS[@]}"; do
    for nk in "${N_KNNS[@]}"; do
      OUTPUT_FILE="$OUTDIR/results_qc${qc}_hf${hf}_nk${nk}.tsv"

      # RESUME GUARD: skip configs already recorded in summary.csv (idempotent).
      if grep -q "^${qc},${hf},${nk}," "$RESULTS_CSV" 2>/dev/null; then
        echo "skip  qc=$qc hf=$hf n_knn=$nk (already done)"
        continue
      fi

      echo -n "Running qc=$qc hf=$hf n_knn=$nk ... "

      # NOTE: no --first-sorted (matches exp1 report §9). Graph always attached;
      # --n-knn controls whether refine runs.
      LATENCY=$("$BINARY" \
        -i "$INDEX" \
        -q "$QUERIES" \
        -o "$OUTPUT_FILE" \
        --n-queries "$N_QUERIES" \
        -k "$K" \
        --query-cut "$qc" \
        --heap-factor "$hf" \
        --n-knn "$nk" \
        --knn-path "$KNN_PATH" \
        --component-type u16 \
        --value-type f16 \
        2>/dev/null | grep -oP 'Time \K[0-9]+' | tail -1)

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

      echo "latency=${LATENCY}us  recall=${RECALL}  ndcg=${NDCG}"
      echo "$qc,$hf,$nk,$LATENCY,$RECALL,$NDCG" >> "$RESULTS_CSV"
      # Master CSV row tagged exp1_knn_rerun; method encodes n_knn.
      echo "exp1_knn_rerun,seismic_knn_nk${nk},ram,inf,heap_factor,$hf,$qc,$K,$N_QUERIES,$LATENCY,,,${RECALL},${NDCG},,$KNN_BUILD_TIME,$INDEX_SIZE,$TODAY" >> "$MASTER_CSV"
    done
  done
done

echo ""
echo "=== Done ==="
echo "Results: $RESULTS_CSV"
