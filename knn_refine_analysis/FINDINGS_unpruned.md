# Unpruned k-NN graph vs approximate — results (2026-06-30)

Built an UNPRUNED κ=20 graph (Path A): `build_knn --knn-query-cut 400 --knn-heap-factor 0`
(query_cut > max doc nnz 324; hf=0 disables block-skip since SPLADE dots ≥0).
Removes the SeismicWave query-time pruning (cut=10/hf=0.7) but NOT the index's
build-time posting-list truncation. **Build: 15.34 h on 48 cores** (contended with
SPANN job), exit 0, `seismic_bench_unpruned_k20.knn.seismic` 506MB → flat 707MB.
Existing approximate graph untouched. Evaluated via the validated coverage identity
recall@10 = |GT ∩ S̃|/|GT| (compare_graphs.py).

## Q1 — Does removing query-pruning shrink the 36% unreachable wall? YES, partially.

Reachability decomposition of the seed gap (qc3/hf0.70, gap=5.20pp):

| graph | seedR | +out | +rev | +2hop | unreachable (% of gap) |
|---|---|---|---|---|---|
| approx_k10 (shipped) | 0.9480 | 0.9694 | 0.9770 | 0.9811 | **36.4%** (1322 docs) |
| unpruned_k10 | 0.9480 | 0.9765 | 0.9829 | 0.9882 | **22.8%** (827 docs) |
| unpruned_k20 | 0.9480 | 0.9765 | 0.9829 | 0.9882 | 22.8% (827 docs) |

- The wall fell **36.4% → 22.8%** of the gap (1322→827 unreachable docs). So **~37%
  of the old wall was query-pruning loss** in the graph build — recoverable for free
  by building the graph unpruned. The remaining **~63% (827 docs) is NOT query-pruning**:
  it's index posting-list truncation and/or the genuine κ-neighborhood limit.
- Per-edge quality also rose across the board: at full out-degree, raw-out recall
  0.9694→0.9765; reverse ceiling 0.9770→0.9829; 2-hop 0.9811→0.9882. Strictly better edges.
- qc10/hf0.70 mirrors it: wall 35.9%→21.6% (537→323 docs).

## Q2 — κ=10 vs κ=20? Extra degree barely helps recall.

On the recall-vs-docs/query frontier (qc3/hf0.70):

| graph | n_knn | mean|S~| | recall |
|---|---|---|---|
| unpruned_k10 | 10 | 54.8 | 0.9707 |
| unpruned_k20 | 14 | 72.9 | 0.9734 |
| unpruned_k20 | 20 | 99.7 | 0.9765 |

- **unpruned_k10 and unpruned_k20 give byte-identical recall at every shared n_knn**
  (0.9577/0.9628/… at n=2/4/…). Doubling out-degree adds nothing until you actually
  expand into neighbours 11–20.
- Expanding to n_knn=20 reaches 0.9765 but at |S~|≈100 — it just **extends the same
  efficient curve**, no better recall-per-doc-scored. Confirms the earlier finding:
  the lever is recall-per-edge, not bigger κ. Neighbours 11–20 are low-value for
  catching *missed* GT docs (descending-similarity tail).

## Bottom line (updates FINDINGS.md)

1. **Rebuild the shipped graph UNPRUNED at κ=10** (cut=400, hf=0). It's a strict win:
   +0.7–1.1pp recall at matched cost, and it permanently removes the query-pruning
   build loss. One-time 15h cost; the shipped graph leaves recall on the table for no
   query-time reason.
2. **κ=20 is not worth it** — same frontier as κ=10, only extends it at higher |S~|.
   Keep κ=10. (κ=20 artifact retained only as the down-sliceable source for this test.)
3. **The residual 22.8% wall (827 docs) is the real ceiling for graph refinement** —
   it's index-truncation / true-neighborhood loss, not fixable by any query-time rule
   or by unpruning. To probe whether it's truncation vs neighborhood limit, the only
   remaining lever is the TRUE brute-force O(n²) graph (GPU Triton, ~10-30min if built;
   off-the-shelf torch sparse is ~0.17T → hours, see gpu_throughput_bench.py). Worth it
   ONLY to attribute the residual; unlikely to move end-to-end recall much (≤1pp).
4. Still holds: RAM refine ~free (set n_knn=10); don't symmetrize; hubness mild.
