#!/bin/bash
# FINER sweep, identical BASIS to exp1_knn_rerun (qc/hf/nk grid) but higher resolution:
#   query_cut  = 1..12            (step 1; exp1 was 3..10, extended per request)
#   heap_factor= 0.700..1.100     (step 0.025; 17 vals; exp1 was step 0.05 / 9 vals)
#   n_knn      = 0..10            (step 1; 11 vals; exp1 was even-only / 6 vals)
#   N_QUERIES=6980, K=10          (identical to exp1)
# Graphs: approx, nndescent, unpruned (+ n_knn 14,20 for unpruned dim=20 only).
# Unit of work = (graph, n_knn): sweep mode loads index once, does full qc x hf grid.
# hf is passed with 3 decimals; the engine's sweep-CSV writes hf %.2f (0.725->"0.72")
# which is DISTINCT (no collisions, verified) but lossy — we RELABEL hf by row position
# in post so output carries exact hf. Recall + docs/q deterministic; latency single-run
# would be cleaner but 6-wide is used for throughput (latency flagged secondary).
# Restartable: skips existing non-empty per-unit CSVs.
set -u
cd /home/ec2-user/seismic
BIN=./target/release/perf_inverted_index
IDX=indexes/seismic_bench.index.seismic
Q=data/queries.bin
GT=data/groundtruth.tsv
OUT=knn_refine_analysis/finer_sweep
mkdir -p "$OUT"
QC="1,2,3,4,5,6,7,8,9,10,11,12"
HF="0.700,0.725,0.750,0.775,0.800,0.825,0.850,0.875,0.900,0.925,0.950,0.975,1.000,1.025,1.050,1.075,1.100"
# Exact hf list in row order (qc-major, hf-minor) for relabeling.
HF_EXACT=(0.700 0.725 0.750 0.775 0.800 0.825 0.850 0.875 0.900 0.925 0.950 0.975 1.000 1.025 1.050 1.075 1.100)
QC_EXACT=(1 2 3 4 5 6 7 8 9 10 11 12)

graph_path() { case "$1" in
  approx)    echo indexes/seismic_bench.knn.seismic ;;
  nndescent) echo indexes/seismic_bench_nndescent_k10.knn.seismic ;;
  unpruned)  echo indexes/seismic_bench_unpruned_k20.knn.seismic ;;
esac; }

run_unit() {  # $1=graph $2=nk
  local g="$1" nk="$2" csv="$OUT/${1}_nk${2}.csv"
  if [ -s "$csv" ]; then echo "skip $g nk$nk"; return; fi
  "$BIN" -i "$IDX" -q "$Q" --n-queries 6980 --k 10 \
    --qc-sweep "$QC" --hf-sweep "$HF" --n-knn "$nk" \
    --knn-path "$(graph_path "$g")" --gt-path "$GT" --sweep-csv "$csv" \
    >"$OUT/${1}_nk${2}.log" 2>&1
  echo "done $g nk$nk ($(tail -n +2 "$csv" 2>/dev/null | wc -l) cells)"
}

JOBS=()
for g in approx nndescent; do for nk in 0 1 2 3 4 5 6 7 8 9 10; do JOBS+=("$g $nk"); done; done
for nk in 0 1 2 3 4 5 6 7 8 9 10 14 20; do JOBS+=("unpruned $nk"); done

MAXP=6
echo "Total units: ${#JOBS[@]} (concurrency $MAXP); grid per unit = ${#QC_EXACT[@]}x${#HF_EXACT[@]} = $(( ${#QC_EXACT[@]} * ${#HF_EXACT[@]} )) cells"
for j in "${JOBS[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge "$MAXP" ]; do sleep 2; done
  run_unit $j &
done
wait
echo "=== FINER SWEEP COMPLETE ==="

# Assemble combined CSV with EXACT hf relabeled by row position.
COMB="$OUT/combined.csv"
echo "graph,query_cut,heap_factor,n_knn,recall_at_10,avg_latency_us,docs_per_query" > "$COMB"
NH=${#HF_EXACT[@]}
for f in "$OUT"/*_nk*.csv; do
  [ -s "$f" ] || continue
  base=$(basename "$f"); g="${base%%_nk*}"
  awk -F, -v g="$g" -v nh="$NH" -v hfs="${HF_EXACT[*]}" '
    BEGIN{ split(hfs,H," ") }
    NR==1{ next }
    { i=(NR-2)%nh; hf=H[i+1];
      # rebuild: graph,qc,exact_hf,nk,recall,lat,docs (c2=raw hf label discarded)
      print g","$1","hf","$3","$4","$5","$6 }
  ' "$f" >> "$COMB"
done
echo "combined rows: $(tail -n +2 "$COMB" | wc -l) -> $COMB"