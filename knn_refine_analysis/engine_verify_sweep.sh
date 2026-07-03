#!/bin/bash
# REAL-ENGINE verification sweep: run all three graphs through perf_inverted_index
# (sweep mode computes recall@10 in-binary from GT) to confirm the offline coverage
# model's predictions on MEASURED recall. Controlled 4-wide concurrency (each run
# heap-loads the ~6GB index; 4×6=24GB, well under free RAM).
#
# Matrix: graphs {approx,nndescent,unpruned} × n_knn {0,2,4,6,8,10} at (qc,hf) in
# {(3,0.70),(10,0.70)} via sweep mode. Per-run CSVs in engine_verify/, tagged
# graph+nk; append-safe (skips existing non-empty CSVs so it is restartable).
set -u
cd /home/ec2-user/seismic
BIN=./target/release/perf_inverted_index
IDX=indexes/seismic_bench.index.seismic
Q=data/queries.bin
GT=data/groundtruth.tsv
OUT=knn_refine_analysis/engine_verify
mkdir -p "$OUT"

graph_path() { case "$1" in
  approx)    echo indexes/seismic_bench.knn.seismic ;;
  nndescent) echo indexes/seismic_bench_nndescent_k10.knn.seismic ;;
  unpruned)  echo indexes/seismic_bench_unpruned_k20.knn.seismic ;;
esac; }

run_one() {  # $1=graph $2=nk
  local g="$1" nk="$2" csv="$OUT/${1}_nk${2}.csv"
  if [ -s "$csv" ]; then echo "skip $g nk$nk (exists)"; return; fi
  "$BIN" -i "$IDX" -q "$Q" --n-queries 6980 --k 10 \
    --qc-sweep "3,10" --hf-sweep "0.70" --n-knn "$nk" \
    --knn-path "$(graph_path "$g")" --gt-path "$GT" --sweep-csv "$csv" \
    >"$OUT/${1}_nk${2}.log" 2>&1
  echo "done $g nk$nk -> $(tail -1 "$csv" 2>/dev/null)"
}

MAXP=4
for g in approx nndescent unpruned; do
  for nk in 0 2 4 6 8 10; do
    while [ "$(jobs -rp | wc -l)" -ge "$MAXP" ]; do sleep 1; done
    run_one "$g" "$nk" &
  done
done
wait
echo "=== ALL RUNS COMPLETE ==="

COMB="$OUT/combined.csv"
echo "graph,query_cut,heap_factor,n_knn,recall_at_10,avg_latency_us,docs_per_query" > "$COMB"
for f in "$OUT"/*_nk*.csv; do
  [ -s "$f" ] || continue
  base=$(basename "$f"); g="${base%%_nk*}"
  tail -n +2 "$f" | sed "s/^/$g,/" >> "$COMB"
done
echo "combined -> $COMB"; echo
sort -t, -k1,1 -k2,2n -k4,4n "$COMB" | column -s, -t