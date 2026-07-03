#!/bin/bash
# Exp1 native RERUN *WITH k-NN graph* — the missing native T2 tier.
#
# This is /tmp/run_exp1_rerun.sh (the 6/1 native baseline driver) reproduced
# BYTE-FOR-BYTE — same index, queries, GT, qrels, query_ids, N_QUERIES=6980,
# K=10, same recall/NDCG computation, same CSV row format — with EXACTLY TWO
# additions:
#   1. the precomputed RAM k-NN graph attached via --knn-path
#   2. an n_knn loop dimension {0,2,4,6,8,10}  (n_knn=0 reproduces the 6/1
#      plain-SEISMIC baseline as a validation anchor)
# Everything else is identical to 6/1. MUST be built with the native CPU flag
# (RUSTFLAGS='-C target-cpu=native'); see feedback_always_native_cpu_flag.
#
# Writes to a SEPARATE CSV (does NOT touch benchmark_results_native.csv) and
# appends rows to the master with a distinct experiment tag.

set -e

# Parameterizable via env (defaults reproduce the original regular-index T2 run).
INDEX="${INDEX:-/home/ec2-user/seismic/indexes/seismic_bench.index.seismic}"
QUERIES="/home/ec2-user/seismic/data/queries.bin"
GT="/home/ec2-user/seismic/data/groundtruth.tsv"
KNN_PATH="${KNN_PATH:-/home/ec2-user/seismic/indexes/seismic_bench.knn.seismic}"
PERF_BIN="/home/ec2-user/seismic/target/release/perf_inverted_index"
QRELS="/home/ec2-user/seismic/data/qrels.tsv"
QUERY_IDS="/home/ec2-user/seismic/data/queries_ids.npy"
N_QUERIES=6980
K=10
INDEX_SIZE=$(stat -c%s "$INDEX")
TODAY=$(date +%Y-%m-%d)
OUTDIR="${OUTDIR:-/tmp/exp1_rerun_knn_native}"
CSV="${CSV:-/home/ec2-user/seismic/benchmark_results_knn_native.csv}"
MASTER="/home/ec2-user/seismic/benchmark_results.csv"
MASTER_TAG="${MASTER_TAG:-exp1_knn_ram_native}"

mkdir -p "$OUTDIR"

echo "experiment,method,storage,ram_budget_mb,param_name,param_value,query_cut,k,n_queries,avg_latency_us,p50_latency_us,p95_latency_us,recall_at_10,ndcg_at_10,docs_scored_per_query,index_build_time_s,index_size_bytes,date" > "$CSV"

QUERY_CUTS=(3 4 5 6 7 8 9 10)
HEAP_FACTORS=(0.70 0.75 0.80 0.85 0.90 0.95 1.00 1.05 1.10)
N_KNNS=(0 2 4 6 8 10)

echo "=== SEISMIC + k-NN graph (perf_inverted_index, NATIVE build) ==="
echo "Index: $INDEX"
echo "Graph: $KNN_PATH (--knn-path)"
echo "Grid:  qc={${QUERY_CUTS[*]}} x hf={${HEAP_FACTORS[*]}} x n_knn={${N_KNNS[*]}}  ($(( ${#QUERY_CUTS[@]} * ${#HEAP_FACTORS[@]} * ${#N_KNNS[@]} )) configs)"
echo ""

for qc in "${QUERY_CUTS[@]}"; do
  for hf in "${HEAP_FACTORS[@]}"; do
    for nk in "${N_KNNS[@]}"; do
      OUTPUT_FILE="$OUTDIR/seismic_qc${qc}_hf${hf}_nk${nk}.tsv"
      echo -n "SEISMIC qc=$qc hf=$hf n_knn=$nk ... "

      # Identical to 6/1 invocation, plus --n-knn and --knn-path.
      LATENCY=$("$PERF_BIN" \
        -i "$INDEX" -q "$QUERIES" -o "$OUTPUT_FILE" \
        --n-queries "$N_QUERIES" -k "$K" \
        --query-cut "$qc" --heap-factor "$hf" \
        --n-knn "$nk" --knn-path "$KNN_PATH" \
        --component-type u16 --value-type f16 \
        2>&1 >/dev/null | tail -1)

      # Compute recall + NDCG — byte-identical to /tmp/run_exp1_rerun.sh
      METRICS=$(python3 -c "
import numpy as np, math
K=$K
query_ids=np.load('$QUERY_IDS',allow_pickle=True)
qrels={}
with open('$QRELS') as f:
    for line in f:
        parts=line.strip().split('\t')
        if len(parts)<4: continue
        qrels.setdefault(int(parts[0]),set()).add(int(parts[2]))
gt={}
with open('$GT') as f:
    for line in f:
        parts=line.strip().split('\t')
        if len(parts)<3: continue
        gt.setdefault(int(parts[0]),set()).add(int(parts[1]))
results={}
with open('$OUTPUT_FILE') as f:
    for line in f:
        parts=line.strip().split('\t')
        if len(parts)<3: continue
        results.setdefault(int(parts[0]),[]).append((int(parts[1]),int(parts[2])))
for qid in results: results[qid].sort(key=lambda x:x[1])
tr=0.0;rc=0
for qid,gs in gt.items():
    if qid not in results: continue
    rs=set(d for d,_ in results[qid][:K])
    tr+=len(gs&rs)/min(K,len(gs));rc+=1
recall=tr/rc if rc>0 else 0
tn=0.0;nc=0
for qid in range(min($N_QUERIES,len(query_ids))):
    if qid not in results: continue
    mq=int(query_ids[qid])
    if mq not in qrels: continue
    rel=qrels[mq]
    if not rel: continue
    nc+=1;rd=[d for d,_ in results[qid][:K]]
    dcg=sum(1.0/math.log2(i+2) for i,d in enumerate(rd) if d in rel)
    idcg=sum(1.0/math.log2(i+2) for i in range(min(K,len(rel))))
    tn+=dcg/idcg if idcg>0 else 0
ndcg=tn/nc if nc>0 else 0
print(f'{recall:.6f},{ndcg:.6f}')
")

      RECALL=$(echo "$METRICS" | cut -d',' -f1)
      NDCG=$(echo "$METRICS" | cut -d',' -f2)
      echo "latency=${LATENCY}us recall=$RECALL ndcg=$NDCG"
      # Separate CSV (exp1_rerun-style row, method encodes n_knn).
      echo "exp1_rerun_knn,seismic_knn_nk${nk},ram,inf,heap_factor,$hf,$qc,$K,$N_QUERIES,$LATENCY,,,$RECALL,$NDCG,,253,$INDEX_SIZE,$TODAY" >> "$CSV"
      # Master CSV row, distinct experiment tag.
      echo "$MASTER_TAG,seismic_knn_nk${nk},ram,inf,heap_factor,$hf,$qc,$K,$N_QUERIES,$LATENCY,,,$RECALL,$NDCG,,253,$INDEX_SIZE,$TODAY" >> "$MASTER"
    done
  done
done

echo ""
echo "=== Done ==="
echo "Results: $CSV"
wc -l "$CSV"
