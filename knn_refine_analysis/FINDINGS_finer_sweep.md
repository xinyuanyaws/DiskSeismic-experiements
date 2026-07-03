# Finer k-NN sweep — all 3 graphs, real engine (2026-07-02)

Higher-resolution rerun on the SAME BASIS as exp1_knn_rerun (the previous k-NN graph run).
Grid: query_cut{1..12 step1} × heap_factor{0.700..1.100 step0.025, 17 vals} × n_knn{0..10 step1,
11 vals} for approx & nndescent; + nk{14,20} for unpruned. N_QUERIES=6980, K=10 (identical to prev).
= 7140 cells, real engine (perf_inverted_index sweep mode, in-binary recall@10).
finer_sweep.sh (6-wide) + analyze_finer_sweep.py; data finer_sweep/combined.csv.
hf relabeled by row position (engine writes %.2f; exact hf restored — validated on synthetic).

Previous run for reference: qc{3-10 step1} × hf{0.70-1.10 step0.05, 9} × nk{0,2,4,6,8,10}, approx only.

## Validation (correctness anchor): PASS
Finer approx vs exp1_knn_rerun baseline at all 432 overlapping configs: max |Δ recall| = 0.0001.
The finer sweep reproduces the previous run exactly on the shared subgrid.

## Ordering across finer grid: holds; the only 2 non-strict cells are exact ties
Over 2040 graph-active cells (nk>0, all 3 present):
- nndescent >  approx  : 2040/2040 (100%)
- nndescent >= unpruned: 2040/2040 (100%)
- unpruned  >  approx  : 2038/2040 (99.9%)  — the 2 non-strict cells are qc1/hf1.100/nk{3,4},
  the most-aggressively-pruned worst corner (recall ~0.66), where unpruned == approx EXACTLY
  (Δ=+0.0000). Even there nndescent is strictly higher (0.6566>0.6564, 0.6735>0.6733).
  So: no inversions anywhere; nndescent strictly best at every one of 2040 cells.

## nndescent-over-approx gain, finely resolved by hf (nk=10): stable, decays only at hf>=1.00
mean Δ(nnd−approx) = +0.0018–0.0019 flat across hf∈[0.70,0.975], then monotone decay
+0.0017(1.00) → +0.0014(1.10). Clean mechanism: at hf≥1.00 block-skip is off so the sharpened
graph edges matter less. Finer hf shows NO hidden dip — the gain is smooth across the range.

## Iso-cost frontier (matched degree nk<=10), within the finer grid's docs/q range (<=3342):
nndescent wins EVERY docs/q bucket:
  [400,700) apx0.9378 nnd0.9397 unp0.9392 | [700,1000) 0.9589/0.9609/0.9603 |
  [1000,1500) 0.9746/0.9766/0.9759 | [1500,2500) 0.9832/0.9852/0.9844 |
  [2500,3600) 0.9863/0.9883/0.9875.
(Finer grid hf floor = 0.70, so max docs/q ~3342 at qc12/hf0.70/nk10; the 5000-8800 docs/q
region from the coarse full_sweep required hf 0.50/0.60, out of this run's range — by design,
to match the previous run's hf range.)

## Fine Pareto (nndescent, nk<=10): cheapest config reaching each recall target
  target  min docs/q  qc     hf   recall  lat_us
   0.950       812.1   7  0.975   0.9506     272
   0.960       957.8  11  0.950   0.9602     339
   0.970      1206.9  10  0.900   0.9702     384
   0.975      1378.5  11  0.875   0.9751     430
   0.980      1742.6  10  0.825   0.9805     499
   0.985      2480.3   9  0.750   0.9852     647
   0.990      not reached at nk<=10 within hf>=0.70 (needs lower hf; coarse sweep hit 0.990 at hf0.50)

## Verdict
Finer resolution CONFIRMS and sharpens the coarse sweep: NN-Descent is the strictly-best dim-10
graph at all 2040 grid cells (2 unpruned/approx ties in the worst corner don't touch it), the
nndescent-over-approx gain is smooth ~+0.0018 with no hidden structure, and it dominates the
iso-cost frontier at matched degree. Baseline-validated to 0.0001. Same open items: disk-refine
path, Rust port (scoring confound). Supersedes nothing; adds resolution to FINDINGS_full_sweep.md.
