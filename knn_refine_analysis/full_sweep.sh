#!/bin/bash
# FULL parameter sweep of all three graphs through the real engine.
# Grid: query_cut {3..10} x heap_factor {0.50,0.60,0.70,0.75,0.80,0.85,0.90,0.95,1.00,1.05,1.10}
#       x n_knn {0,2,4,6,8,10} for approx & nndescent (dim=10),
#       plus n_knn {14,20} for unpruned (dim=20) only.
# Unit of work = (graph, n_knn): sweep mode loads the index once and evaluates the
# whole qc x hf grid in-process. Recall + docs/query are DETERMINISTIC (unaffected by
# concurrency); mean latency is contention-sensitive (secondary metric — flagged).
# Restartable: skips existing non-empty per-unit CSVs.
set -u
cd /home/ec2-user/seismic
BIN=./target/release/perf_inverted_index
IDX=indexes/seismic_bench.index.seismic
Q=data/queries.bin
GT=data/groundtruth.tsv
OUT=knn_refine_analysis/full_sweep
mkdir -p "$OUT"
QC="3,4,5,6,7,8,9,10"
HF="0.50,0.60,0.70,0.75,0.80,0.85,0.90,0.95,1.00,1.05,1.10"

graph_path() { case "$1" in
  approx)    echo indexes/seismic_bench.knn.seismic ;;
  nndescent) echo indexes/seismic_bench_nndescent_k10.knn.seismic ;;
  unpruned)  echo indexes/seismic_bench_unpruned_k20.knn.seismic ;;
esac; }

run_unit() {  # $1=graph $2=nk
  local g="$1" nk="$2" csv="$OUT/${1}_nk${2}.csv"
  if [ -s "$csv" ]; then echo "skip $g nk$nk (exists)"; return; fi
  "$BIN" -i "$IDX" -q "$Q" --n-queries 6980 --k 10 \
    --qc-sweep "$QC" --hf-sweep "$HF" --n-knn "$nk" \
    --knn-path "$(graph_path "$g")" --gt-path "$GT" --sweep-csv "$csv" \
    >"$OUT/${1}_nk${2}.log" 2>&1
  echo "done $g nk$nk ($(tail -n +2 "$csv" 2>/dev/null | wc -l) cells)"
}

# Job list: approx & nndescent get nk 0..10; unpruned also 14,20.
JOBS=()
for g in approx nndescent; do for nk in 0 2 4 6 8 10; do JOBS+=("$g $nk"); done; done
for nk in 0 2 4 6 8 10 14 20; do JOBS+=("unpruned $nk"); done

MAXP=6
echo "Total units: ${#JOBS[@]}  (concurrency $MAXP)"
for j in "${JOBS[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$MAXP" ]; do sleep 2; done
  run_unit $j &
done
wait
echo "=== FULL SWEEP COMPLETE ==="

# Assemble tidy combined CSV.
COMB="$OUT/combined.csv"
echo "graph,query_cut,heap_factor,n_knn,recall_at_10,avg_latency_us,docs_per_query" > "$COMB"
for f in "$OUT"/*_nk*.csv; do
  [ -s "$f" ] || continue
  base=$(basename "$f"); g="${base%%_nk*}"
  tail -n +2 "$f" | sed "s/^/$g,/" >> "$COMB"
done
echo "rows: $(tail -n +2 "$COMB" | wc -l) -> $COMB"