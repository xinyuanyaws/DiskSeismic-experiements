# Full parameter sweep — all three graphs through the real engine (2026-07-01)

Grid: query_cut{3..10} × heap_factor{0.50,0.60,0.70,0.75,0.80,0.85,0.90,0.95,1.00,1.05,1.10}
× n_knn{0,2,4,6,8,10} for approx & nndescent (dim 10); + n_knn{14,20} for unpruned (dim 20).
= 1760 cells, real engine (perf_inverted_index sweep mode, 6980 queries, in-binary recall@10).
20 units run 6-wide, ~few min wall (box idle). full_sweep.sh + analyze_full_sweep.py; data in
full_sweep/combined.csv. Recall + docs/query are deterministic (concurrency-safe); mean latency
secondary. Graphs: approx=shipped pruned k10, nndescent=NN-Descent refine of it, unpruned=15.34h k20.

## Validation (correctness anchor): PASS
approx sweep vs existing exp1_knn_rerun baseline: 432 overlapping configs, max |Δ recall| = 0.0001.
Harness trustworthy.

## Ordering across the ENTIRE grid: perfect, zero exceptions
Over all 440 graph-active cells (nk>0, all 3 graphs present):
- nndescent >  approx  : 440/440 (100%)
- nndescent >= unpruned: 440/440 (100%)
- unpruned  >  approx  : 440/440 (100%)
No corner of the qc×hf×nk grid breaks the ordering.

## nndescent-over-approx gap: stable ~+0.0020, decays only when block-skip is off
Mean Δ(nnd−approx) at nk10 by hf: 0.0019–0.0020 for hf∈[0.50,0.95], falling to +0.0015 at hf=1.10.
Mechanistically clean: at hf≥1.00 there is little/no block-skipping so the sharpened graph edges
matter less. The refinement helps across the whole operating range, most where pruning is active.

## Iso-cost frontier — nndescent dominates at matched degree; κ=20 only raises the ceiling
CRITICAL nuance the fixed-nk view can hide:
- Restricting BOTH to nk<=10 (matched max degree = the dim-10 usable range), nndescent wins EVERY
  docs/q bucket, and head-to-head at identical (qc,hf,nk<=10) nndescent beats unpruned 440–0.
  e.g. bucket [7000,12000): approx 0.9884 < unpruned 0.9895 < nndescent 0.9903.
- Pooling ALL nk, unpruned edges ahead ONLY because it can expand to nk14/nk20 that dim-10 graphs
  structurally cannot use. But that extra degree is marginal + expensive: unpruned nk10→nk20 lifts
  its ceiling just 0.9895→0.9909 (+0.0014) at max docs/q (~8777). nndescent@nk10 (0.9903) nearly
  matches unpruned@nk20 (0.9909) at a fraction of the candidate-scan cost.

## Verdict
Whole-grid, real-engine: **NN-Descent on the cheap pruned graph is the best dim-10 graph at all 440
configs and dominates the iso-cost frontier at matched degree.** The 15.34h unpruned κ=20 build's only
edge is a slightly higher absolute ceiling (+0.0006 at nk20, max cost) — not efficiency, and not worth
15h. Confirms and strengthens FINDINGS_engine_verify.md across the full parameter space.
Caveats unchanged: disk-refine path untested; scoring-impl confound (Python exact-dot refiner vs Rust
self-query); Rust port needed for production + clean apples-to-apples.
