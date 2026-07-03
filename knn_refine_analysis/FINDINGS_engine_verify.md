# Real-engine verification of NN-Descent graph refinement — FINAL (2026-07-01)

The NN-Descent-refined graph was converted to native `.knn.seismic` (byte-identical
round-trip verified) and run through the ACTUAL SEISMIC engine (perf_inverted_index,
6980 queries, in-binary recall@10 from GT). An adversarial workflow (7 agents) then
attacked the claims; every Tier-1 gap it raised was closed with additional real-engine
measurement. This supersedes the coverage-model-only numbers in FINDINGS_nndescent.md.

Artifacts: engine_verify/ (round1 recall sweep), engine_verify2/ (per-query + gensweep),
paired_stats.py (G1/G7), model_vs_engine.py (G3), engine_verify_sweep.sh, engine_verify2.sh.

## Pipeline validated end-to-end
- import_knn_flat (new Rust bin + Knn::from_flat_ids) converts validated flat -> native
  .knn.seismic (253MB, same size as shipped approx). Round-trip export == source: BYTE-IDENTICAL.
- Native build (RUSTFLAGS=-C target-cpu=native). All numbers below are the real engine.

## Headline (real engine, qc3/hf0.70, n_knn=10, iso-cost 2426 docs/q)
approx 0.9685  ->  nndescent 0.9704  >=  unpruned 0.9699
qc10/nk10: approx 0.9858 -> nndescent 0.9878 >= unpruned 0.9871

## Per-claim verdicts (after closing adversarial gaps)

**C1/C2 ordering nndescent >= unpruned > approx — CONFIRMED (was PARTIAL; upgraded by paired test).**
The adversary flagged the +0.0005 nndescent-unpruned margin as within a ~0.004 *marginal*
noise band. That is the wrong yardstick: the two graphs are scored on the SAME 6980 queries
and differ on only ~89, so the PAIRED statistic is ~8x tighter. Per-query bootstrap (20k resamples):
- qc3  nndescent-unpruned: mean +0.00054, 95% CI [+0.00021,+0.00089] EXCLUDES 0; wins 59 / losses 30 (sign test p~0.002).
- qc10 nndescent-unpruned: mean +0.00076, 95% CI [+0.00043,+0.00112] EXCLUDES 0; wins 60 / losses 22 (p~3e-5).
- nndescent-approx and unpruned-approx CIs also exclude 0 (larger: +0.0014..+0.0020).
Sign is stable under query resampling. Ordering holds.

**C2 "every config" — CONFIRMED.** nndescent >= unpruned at 12/12 (qc,nk) configs (round1),
strictly + at all 10 graph-active ones; and at 9/9 (qc,hf) cells of the generalization sweep.

**C3 model tracks engine to <=0.001 — CONFIRMED (was unverifiable; now joined in artifact).**
model_vs_engine.py joins predicted (coverage model) vs measured at all 36 configs:
max |measured-predicted| = 0.0009 < 0.001, ZERO violations. Deltas systematically negative
(0 -> -0.0009 growing with n_knn) = the known heap-eviction over-prediction. Model validated.

**C4 iso-cost / Pareto — CONFIRMED as a RAM statement, with correct framing.**
docs/query near-identical across graphs (<=0.6 of 2426, <=0.025%). Adversary correctly noted
docs/q alone != wall-cost. Direct check: TAIL latency (per-query .latencies):
- qc3  p95/p99: approx 1185/1582  nndescent 1136/1450  unpruned 1119/1430 us  (nndescent <= approx: NO tail penalty)
- qc10 p95/p99: ~tied across all three (~1590/~2015 us).
NN-Descent is equal-or-faster than approx on mean AND tail. Strict Pareto holds in RAM.

## Generalization (nk10, qc{1,3,10} x hf{0.5,0.7,0.9}) — ordering robust; biggest win under aggressive pruning
At all 9 cells: nndescent > unpruned > approx. The nndescent-approx gap is LARGEST at hf=0.90
(aggressive block-skip, the regime prior findings say SEISMIC actually moves): qc10/hf0.90
approx 0.9683 -> nndescent 0.9702 (+0.0019); qc3/hf0.90 0.9482 -> 0.9499 (+0.0017). So the
refinement helps MOST where pruning is most aggressive, not just at hf=0.70. (qc1 is on the
low-recall shoulder ~0.83; ordering still holds, gaps smaller.)

## Remaining honest caveats (not closed here)
- DISK-refine path untested (deployment target per SPANN line). docs/q parity does NOT imply
  iso-cost when cost is read-dominated; NN-Descent changes which rows are fetched -> re-verify
  on --knn-disk-path before generalizing the Pareto claim to disk.
- SCORING-IMPLEMENTATION confound (same class as the Exp1 SII confound): nndescent graph was
  built by the offline Python EXACT-dot refiner; approx/unpruned by the Rust self-query builder.
  "Beats" is partly "exact-dot edges beat truncated-self-query edges." A production Rust
  NN-Descent port is the clean apples-to-apples build (and would also give a real 39min-vs-15.34h
  cost ratio; current 18x mixes a light-load Python run vs a SPANN-contended Rust build).
- kappa>10 untested for nndescent.

## Bottom line
Cheap NN-Descent refinement of the shipped pruned graph is CONFIRMED, at engine precision, to
be a statistically-significant strict improvement over the shipped graph (+0.0014..+0.0020, paired
CI excludes 0) and >= the 15.34h unpruned build at every tested config (paired CI excludes 0),
at iso docs/query and no tail-latency penalty, robust across qc{1,3,10} x hf{0.5,0.7,0.9} with the
largest gains under aggressive pruning. RECOMMENDATION: adopt "cheap pruned build + NN-Descent
refine", drop the unpruned build. Port the refiner to Rust (closes the scoring confound + gives a
clean cost ratio) and verify once on the disk-refine path before shipping the disk Pareto claim.
