#!/bin/bash
# EXP 2: SII Latency vs RAM Budget (disk, cgroup-controlled)
# Uses systemd-run to launch benchmark inside a memory-limited cgroup.
# SII only — SEISMIC always runs pure RAM.

set -e

INDEX="/home/ec2-user/seismic/indexes/seismic_bench.index.seismic"
QUERIES="/home/ec2-user/seismic/data/queries.bin"
GT="/home/ec2-user/seismic/data/groundtruth.tsv"
BINARY="/home/ec2-user/seismic/target/release/sii_disk_bench"
MASTER_CSV="/home/ec2-user/seismic/benchmark_results.csv"
FLAT_FI="/tmp/forward_index.flat"
N_BENCH=500
K=10
QUERY_CUT=4
KPRIME="20"
INDEX_BUILD_TIME=202
INDEX_SIZE=6311319611
TODAY=$(date +%Y-%m-%d)

# RAM budgets in MB
RAM_BUDGETS_MB=(7000 6000 5000 4000 3500 3000 2700 2500)

echo "=== EXP 2: SII Latency vs RAM Budget ==="
echo "Index: $INDEX"
echo "Fixed: qc=$QUERY_CUT, K'=$KPRIME, n_bench=$N_BENCH"
echo "RAM budgets: ${RAM_BUDGETS_MB[*]} MB"
echo ""

# Step 1: Create flat FI if needed (unlimited RAM, warm run)
if [ ! -f "$FLAT_FI" ]; then
  echo "Creating flat forward index (first run, unlimited RAM)..."
  "$BINARY" \
    -i "$INDEX" \
    -q "$QUERIES" \
    --gt "$GT" \
    --flat-fi-path "$FLAT_FI" \
    -k "$K" \
    --query-cut "$QUERY_CUT" \
    --kprime "$KPRIME" \
    --n-bench 10 \
     \
    --sii-only
  echo "Flat FI created: $(ls -lh $FLAT_FI)"
  echo ""
fi

# Step 2: Baseline — unlimited RAM (warm)
echo "--- Baseline: unlimited RAM (warm) ---"
"$BINARY" \
  -i "$INDEX" \
  -q "$QUERIES" \
  --gt "$GT" \
  --flat-fi-path "$FLAT_FI" \
  -k "$K" \
  --query-cut "$QUERY_CUT" \
  --kprime "$KPRIME" \
  --n-bench "$N_BENCH" \
   \
  --sii-only 2>&1 | tee /tmp/exp2_baseline.log

echo ""

# Step 3: Sweep RAM budgets using systemd-run
for BUDGET_MB in "${RAM_BUDGETS_MB[@]}"; do
  echo "--- RAM budget: ${BUDGET_MB} MB ---"

  # Drop page cache before each run
  echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null
  sleep 2

  # Run inside memory-limited scope
  sudo systemd-run --scope -p MemoryMax=${BUDGET_MB}M --uid=ec2-user \
    "$BINARY" \
    -i "$INDEX" \
    -q "$QUERIES" \
    --gt "$GT" \
    --flat-fi-path "$FLAT_FI" \
    -k "$K" \
    --query-cut "$QUERY_CUT" \
    --kprime "$KPRIME" \
    --n-bench "$N_BENCH" \
     \
    --sii-only 2>&1 | tee /tmp/exp2_budget_${BUDGET_MB}.log

  # Parse SII output line (format: "  K'  recall  avg  p50  p95  docs/q  blk_vis  [breakdown]")
  SII_LINE=$(grep -E "^\s+${KPRIME}\s+" /tmp/exp2_budget_${BUDGET_MB}.log | tail -1)
  if [ -n "$SII_LINE" ]; then
    RECALL=$(echo "$SII_LINE" | awk '{print $2}')
    AVG=$(echo "$SII_LINE" | awk '{print $3}')
    P50=$(echo "$SII_LINE" | awk '{print $4}')
    P95=$(echo "$SII_LINE" | awk '{print $5}')
    echo "  budget=${BUDGET_MB}MB  avg=${AVG}us  p50=${P50}us  p95=${P95}us  recall=${RECALL}"
    echo "exp2_disk,sii,disk,${BUDGET_MB},kprime,${KPRIME},${QUERY_CUT},${K},${N_BENCH},${AVG},${P50},${P95},${RECALL},,,${INDEX_BUILD_TIME},${INDEX_SIZE},${TODAY}" >> "$MASTER_CSV"
  else
    echo "  WARNING: could not parse results for budget=${BUDGET_MB}MB"
  fi
  echo ""
done

echo "=== Done ==="
echo "Results appended to: $MASTER_CSV"
