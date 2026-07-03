#!/bin/bash
# Orchestrator for the full k-NN graph experiment matrix (NATIVE build).
# Sequential, idempotent where possible (SII jobs resume per (qc,nk); SEISMIC
# jobs restart their CSV but are atomic per config). Run inside one tmux so a
# server reset resumes by re-running this script.
#
# Job matrix:
#   A1  regular  SII     + regular graph    RAM        (resume: 99/432 done)
#   A2  regular  SII     + regular graph    DISK-warm
#   B2  skipsing SEISMIC + skipsing graph   RAM
#   B3  skipsing SII     + skipsing graph   RAM
#   C1  skipsing SEISMIC + REGULAR graph    RAM   (cross: non-skipped graph)
#   C2  skipsing SII     + REGULAR graph    RAM   (cross: non-skipped graph)
set -e
cd /home/ec2-user/seismic
export RUSTFLAGS='-C target-cpu=native'

REG_IDX=/home/ec2-user/seismic/indexes/seismic_bench.index.seismic
SKIP_IDX=/home/ec2-user/seismic/indexes/seismic_bench_skip_singleton.index.seismic
REG_KNN=/home/ec2-user/seismic/indexes/seismic_bench.knn.seismic
SKIP_KNN=/home/ec2-user/seismic/indexes/seismic_bench_skip_singleton.knn.seismic

echo "############## A1: regular SII + regular graph (RAM) — resume ##############"
./run_sii_knn.sh ram regular 2>&1 | tee -a run_sii_knn_ram.log

echo "############## A2: regular SII + regular graph (DISK-warm) ##############"
./run_sii_knn.sh warm regular 2>&1 | tee -a run_sii_knn_warm.log

echo "############## B2: skip_singleton SEISMIC + skip_singleton graph (RAM) ##############"
INDEX="$SKIP_IDX" KNN_PATH="$SKIP_KNN" \
  CSV=/home/ec2-user/seismic/benchmark_results_knn_skipsingleton.csv \
  OUTDIR=/tmp/seismic_knn_skipsingleton \
  MASTER_TAG=exp1_knn_ram_skipsingleton \
  ./run_exp1_rerun_knn_native.sh 2>&1 | tee seismic_knn_skipsingleton.log

echo "############## B3: skip_singleton SII + skip_singleton graph (RAM) ##############"
INDEX="$SKIP_IDX" KNN_RAM="$SKIP_KNN" \
  ./run_sii_knn.sh ram skipsingleton 2>&1 | tee -a run_sii_knn_skip.log

echo "############## C1: skip_singleton SEISMIC + REGULAR graph (RAM) ##############"
INDEX="$SKIP_IDX" KNN_PATH="$REG_KNN" \
  CSV=/home/ec2-user/seismic/benchmark_results_knn_skipidx_reggraph.csv \
  OUTDIR=/tmp/seismic_knn_skipidx_reggraph \
  MASTER_TAG=exp1_knn_ram_skipidx_reggraph \
  ./run_exp1_rerun_knn_native.sh 2>&1 | tee seismic_knn_skipidx_reggraph.log

echo "############## C2: skip_singleton SII + REGULAR graph (RAM) ##############"
INDEX="$SKIP_IDX" KNN_RAM="$REG_KNN" MASTER_TAG=exp1_sii_knn_skipidx_reggraph \
  OUTROOT=/home/ec2-user/seismic/sii_knn_results \
  ./run_sii_knn.sh ram skipidxreggraph 2>&1 | tee -a run_sii_knn_skipidx_reggraph.log

echo "ALL_KNN_JOBS_DONE"
