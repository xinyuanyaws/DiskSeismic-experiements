# SEISMIC k-NN graph refinement — offline experiments (2026-06-29)

Tests experiments #1 (ceiling), #2 (reverse edges), #4 (hubness) from the
graph-refinement plan, **without any rebuild**, by exploiting an exact identity.

## Method: recall = coverage (exact, not a heuristic)

GT (`groundtruth.tsv`) is the exact dot top-10; SEISMIC scores every *candidate*
doc with its exact dot. So a GT doc is returned **iff** it lands in the candidate
union S~ = seeds ∪ expanded-neighbours. Therefore

    recall@10(q) = |GT[q] ∩ S~(q)| / |GT[q]|

— a pure set-coverage computation from the seed TSVs + flat graph + GT. No index,
no recompile, no dot products. Scripts: `coverage_model.py`, `hubness_and_cost.py`.

### Validation (must reproduce the Rust sweep)
Reproduced `exp1_knn_rerun/summary.csv` recall for the RAW graph at qc∈{3,10},
hf=0.70, n_knn=0..10. nk0 Δ=0.0000 (parsing exact); nk>0 Δ≤+0.0008, my model a
slight **upper bound** (it ignores heap eviction of a boundary GT doc by a tied
refine neighbour — ~56 docs/69800). Model trusted.

## Result 1 — Reachability decomposition (qc3/hf0.70, gap to close = 5.20pp)

| recovery mechanism | recall | share of gap |
|---|---|---|
| seeds only (n_knn=0) | 0.9480 | — |
| + raw out-edges (CURRENT) | 0.9694 | 41.1% |
| + reverse edges (symmetrize) | 0.9770 | +14.7% |
| + 2-hop (NN-Descent reach) | 0.9811 | +7.8% |
| **unreachable by ANY graph op** | — | **36.4%** (1322 docs) |

qc10/hf0.70 is the same shape (unreachable = 35.9%).

**→ Over a third of the recall gap is unreachable by any query-time graph
operation.** Those GT docs are not in the graph neighbourhood of any seed. The
lever for them is **seeds** (inverted-index misses) or **graph construction** (the
self-query build inherits SEISMIC's block-skip blind spots) — NOT query-time.

## Result 2 — Cost-matched frontier (the Pareto verdict) — SURPRISE

Cost axis = mean |S~| (docs rescored/query, this project's real cost). On the
shared cost range, **raw out-edges at higher n_knn dominate or tie reverse-aug**:

| cost |S~|≈ | raw recall | rev-aug recall | winner |
|---|---|---|---|---|
| ~28 | 0.9621 (n=4) | 0.9598 (n=2) | **raw** |
| ~45 | 0.9677 (n=8) | 0.9656 (n=4) | **raw** |
| ~55 | 0.9694 (n=10) | 0.9692 (n=6) | raw (less cost) |

Reverse edges pull in hub in-neighbours that bloat S~ faster than they add GT
hits. Reverse augmentation does **not** improve recall-per-doc-scored; it only
**extends the ceiling** beyond what κ=10 out-edges reach (to 0.9738 at |S~|=83),
at a cost premium — and a uniform κ=20 graph would extend the same *efficient*
raw curve instead of jumping to a worse one.

**→ This OVERTURNS my literature-based Tier-A ranking** (which put reverse/
in-degree as the #2 lever). It is the #2 lever for *reachability*, but loses on
*cost*. Cost-matching was essential.

## Result 3 — Hubness census — ip-NSW+ NOT needed

- in-degree: p50=6, mean=10, p99=58, **max=1467**.
- top-5% hubs absorb only **24.5%** of incoming edges (top-1% → 8.2%).
- in-degree==0: **744,333 nodes (8.42%)** — reachable only via reverse edges.

This is **far milder** than the dense-MIPS hub pathology ip-NSW+ targets (80–100%
of work on top-5%-norm). Sparse SPLADE's MIPS graph is not hub-dominated → the
angular-correction (ip-NSW+) Tier-B item is **likely unnecessary here**. Echoes
the flat-mass findings ([[project_splade_duplication_floor]], [[project_diskann_visit_freq]]).

## Result 4 — Refine is ~free in RAM (from validated Rust latency)

n_knn 0→10 at qc3/hf0.70: latency 1286→1310µs (**+1.9%**) for **+2.05pp** recall;
holds across qc3..qc10 (+0.7–1.9%). **→ In pure-RAM SEISMIC, set n_knn=10
unconditionally** — it's a free recall boost. The cost question is entirely about
the DISK regime (rows fetched), where |S~| / pages-per-refine is what bites.

## Bottom line

1. **RAM: turn n_knn to 10 now** — free (+2pp, +2% latency). No graph change.
2. **Don't symmetrize** — loses on the recall-vs-docs/query frontier.
3. **To push the ceiling: build κ=20 (raw out-edges scale efficiently & evenly)**,
   not reverse edges. Decisive test = experiment #1 (exact/κ=20 graph, measure
   frontier). This is the one remaining rebuild worth doing.
4. **Skip ip-NSW+ angular correction** — graph isn't hub-dominated.
5. **The 36% unreachable wall** says the real recall lever is seeds / graph
   *construction* quality, not any query-time refinement rule — same lesson as
   [[project_sii_theta_pruning_negative]] / [[project_cosine_clustering_worse_sii]]
   (SII misses are a construction/tightness problem, not a query-rule problem).
