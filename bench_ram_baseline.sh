#!/bin/bash
# Pure RAM baseline benchmark: sweep query_cut and heap_factor
# Computes both Recall@10 and NDCG@10 in a single run.
# Appends results to the master benchmark_results.csv.

set -e

INDEX="${INDEX:-/home/ec2-user/seismic/indexes/seismic_bench.index.seismic}"
QUERIES="/home/ec2-user/seismic/data/queries.bin"
GT="/home/ec2-user/seismic/data/groundtruth.tsv"
QRELS="/home/ec2-user/seismic/data/qrels.tsv"
QUERY_IDS="/home/ec2-user/seismic/data/queries_ids.npy"
OUTDIR="/tmp/ram_baseline_results"
BINARY="/home/ec2-user/seismic/target/release/perf_inverted_index"
MASTER_CSV="/home/ec2-user/seismic/benchmark_results.csv"
N_QUERIES=6980
K=10
INDEX_BUILD_TIME=202
INDEX_SIZE=$(stat -c%s "$INDEX" 2>/dev/null || echo 0)
TODAY=$(date +%Y-%m-%d)

mkdir -p "$OUTDIR"

RESULTS_CSV="$OUTDIR/summary.csv"
echo "query_cut,heap_factor,avg_latency_us,recall_at_10,ndcg_at_10" > "$RESULTS_CSV"

QUERY_CUTS=(3 4 5 6 7 8 9 10)
HEAP_FACTORS=(0.70 0.75 0.80 0.85 0.90 0.95 1.00 1.05 1.10)

echo "=== RAM Baseline Benchmark (Recall + NDCG) ==="
echo "Index: $INDEX"
echo "Queries: $N_QUERIES, K=$K"
echo "Query cuts: ${QUERY_CUTS[*]}"
echo "Heap factors: ${HEAP_FACTORS[*]}"
echo ""

for qc in "${QUERY_CUTS[@]}"; do
  for hf in "${HEAP_FACTORS[@]}"; do
    OUTPUT_FILE="$OUTDIR/results_qc${qc}_hf${hf}.tsv"

    echo -n "Running qc=$qc hf=$hf ... "

    # Run search — captures latency from stderr
    LATENCY=$("$BINARY" \
      -i "$INDEX" \
      -q "$QUERIES" \
      -o "$OUTPUT_FILE" \
      --n-queries "$N_QUERIES" \
      -k "$K" \
      --query-cut "$qc" \
      --heap-factor "$hf" \
      --first-sorted \
      --component-type u16 \
      --value-type f16 \
      2>&1 >/dev/null | tail -1)

    # Compute recall AND ndcg
    METRICS=$(python3 -c "
import numpy as np, math

K = $K

# Load query ID mapping (row index -> MSMARCO query ID)
query_ids = np.load('$QUERY_IDS', allow_pickle=True)

# Load qrels: msmarco_qid -> set of relevant doc_ids
qrels = {}
with open('$QRELS') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) < 4:
            continue
        msmarco_qid = int(parts[0])
        doc_id = int(parts[2])
        qrels.setdefault(msmarco_qid, set()).add(doc_id)

# Load ground truth: row_index -> set of doc_ids
gt = {}
with open('$GT') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) < 3:
            continue
        qid, did = int(parts[0]), int(parts[1])
        gt.setdefault(qid, set()).add(did)

# Load results: row_index -> list of (doc_id, rank) sorted by rank
results = {}
with open('$OUTPUT_FILE') as f:
    for line in f:
        parts = line.strip().split('\t')
        if len(parts) < 3:
            continue
        qid, did, rank = int(parts[0]), int(parts[1]), int(parts[2])
        results.setdefault(qid, []).append((did, rank))

# Sort results by rank
for qid in results:
    results[qid].sort(key=lambda x: x[1])

# Compute recall@K
total_recall = 0.0
recall_count = 0
for qid, gt_set in gt.items():
    if qid not in results:
        continue
    res_set = set(d for d, _ in results[qid][:K])
    overlap = len(gt_set & res_set)
    denom = min(K, len(gt_set))
    if denom > 0:
        total_recall += overlap / denom
        recall_count += 1
recall = total_recall / recall_count if recall_count > 0 else 0.0

# Compute NDCG@K
total_ndcg = 0.0
ndcg_count = 0
for qid in range(min($N_QUERIES, len(query_ids))):
    if qid not in results:
        continue
    msmarco_qid = int(query_ids[qid])
    if msmarco_qid not in qrels:
        continue
    relevant = qrels[msmarco_qid]
    if len(relevant) == 0:
        continue

    ndcg_count += 1
    ranked_docs = [d for d, _ in results[qid][:K]]

    # DCG
    dcg = 0.0
    for i, doc_id in enumerate(ranked_docs):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(i + 2)

    # IDCG
    n_rel = min(K, len(relevant))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(n_rel))

    total_ndcg += dcg / idcg if idcg > 0 else 0.0

ndcg = total_ndcg / ndcg_count if ndcg_count > 0 else 0.0

print(f'{recall:.6f},{ndcg:.6f}')
")

    RECALL=$(echo "$METRICS" | cut -d',' -f1)
    NDCG=$(echo "$METRICS" | cut -d',' -f2)

    echo "latency=${LATENCY}us  recall=${RECALL}  ndcg=${NDCG}"
    echo "$qc,$hf,$LATENCY,$RECALL,$NDCG" >> "$RESULTS_CSV"
    # Append to master CSV
    echo "exp1_ram,seismic,ram,inf,heap_factor,$hf,$qc,$K,$N_QUERIES,$LATENCY,,,${RECALL},${NDCG},,$INDEX_BUILD_TIME,$INDEX_SIZE,$TODAY" >> "$MASTER_CSV"
  done
done

echo ""
echo "=== Done ==="
echo "Results saved to: $RESULTS_CSV"
cat "$RESULTS_CSV"
