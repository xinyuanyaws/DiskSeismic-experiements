#!/bin/bash
# Round-2 real-engine measurement to close the adversarial gaps:
#   (A) PER-QUERY output at the headline configs (qc3 & qc10, hf0.70, nk10) for the
#       3 graphs -> enables a PAIRED sign-test + bootstrap CI on the nndescent-vs-
#       unpruned recall delta (G1) and p95/p99 tail latency (G7).
#   (B) GENERALIZATION sweep: qc{1,3,10} x hf{0.5,0.70,0.90} at nk10 for the 3 graphs
#       (sweep mode, in-binary recall) -> tests whether the ordering holds off the
#       hf=0.70 / qc{3,10} point (G4,G6).
set -u
cd /home/ec2-user/seismic
BIN=./target/release/perf_inverted_index
IDX=indexes/seismic_bench.index.seismic
Q=data/queries.bin
GT=data/groundtruth.tsv
OUT=knn_refine_analysis/engine_verify2
mkdir -p "$OUT"

graph_path() { case "$1" in
  approx)    echo indexes/seismic_bench.knn.seismic ;;
  nndescent) echo indexes/seismic_bench_nndescent_k10.knn.seismic ;;
  unpruned)  echo indexes/seismic_bench_unpruned_k20.knn.seismic ;;
esac; }

# (A) per-query output runs
perq() {  # $1=graph $2=qc
  local g="$1" qc="$2" of="$OUT/perq_${1}_qc${2}.tsv"
  [ -s "$of" ] && { echo "skip perq $g qc$qc"; return; }
  "$BIN" -i "$IDX" -q "$Q" --n-queries 6980 --k 10 \
    --query-cut "$qc" --heap-factor 0.70 --n-knn 10 \
    --knn-path "$(graph_path "$g")" -o "$of" \
    >"$OUT/perq_${1}_qc${2}.log" 2>&1
  echo "done perq $g qc$qc"
}

# (B) generalization sweep (one run per graph does full qc x hf grid at nk10)
gensweep() {  # $1=graph
  local g="$1" csv="$OUT/gensweep_${1}.csv"
  [ -s "$csv" ] && { echo "skip gensweep $g"; return; }
  "$BIN" -i "$IDX" -q "$Q" --n-queries 6980 --k 10 \
    --qc-sweep "1,3,10" --hf-sweep "0.50,0.70,0.90" --n-knn 10 \
    --knn-path "$(graph_path "$g")" --gt-path "$GT" --sweep-csv "$csv" \
    >"$OUT/gensweep_${1}.log" 2>&1
  echo "done gensweep $g -> $(wc -l <"$csv") rows"
}

MAXP=4
for g in approx nndescent unpruned; do
  for qc in 3 10; do
    while [ "$(jobs -rp | wc -l)" -ge "$MAXP" ]; do sleep 1; done
    perq "$g" "$qc" &
  done
  while [ "$(jobs -rp | wc -l)" -ge "$MAXP" ]; do sleep 1; done
  gensweep "$g" &
done
wait
echo "=== ROUND-2 COMPLETE ==="
echo "--- generalization sweep (graph,qc,hf,nk,recall,lat,docs) ---"
COMB="$OUT/gensweep_combined.csv"
echo "graph,query_cut,heap_factor,n_knn,recall_at_10,avg_latency_us,docs_per_query" > "$COMB"
for f in "$OUT"/gensweep_*.csv; do
  [ -s "$f" ] || continue; base=$(basename "$f"); g="${base#gensweep_}"; g="${g%.csv}"
  tail -n +2 "$f" | sed "s/^/$g,/" >> "$COMB"
done
sort -t, -k1,1 -k2,2n -k3,3n "$COMB" | column -s, -t