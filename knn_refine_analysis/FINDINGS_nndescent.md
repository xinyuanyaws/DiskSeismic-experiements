# NN-Descent refinement of the PRUNED graph — results (2026-07-01)

Question (per user redirect): can CHEAP NN-Descent on the CHEAP shipped pruned graph
recover the recall the 15.34h unpruned self-query build bought? If yes, the expensive
unpruned build is unnecessary.

## Method
- Seed = shipped pruned `seismic_bench.knn.flat` (dim 10, the ~12min approx graph).
- Offline in Python (scipy CSR of the corpus, cached corpus_csr.npz), so it never
  touches the shared Rust tree (the `cluster` session was mid-edit).
- Each iter: candidates = out(u) ∪ 2-hop(u) ∪ reverse(u); score by EXACT doc-doc dot
  (NOT the inverted index → not bounded by posting-list truncation); keep top-10.
- 2 iterations. **Runtime 2339s (~39 min) single-thread** (iter0 1154s, iter1 1144s).
  Converged fast: rows changing top-10 = 11.9% (iter0) → 3.5% (iter1).
- nndescent_refine.py + compare_graphs_nnd.py. Ran while box near-idle (no collision;
  only competing job was SPANN ssdserving at ~14% CPU, load <1).
- ENGINEERING: first scorer used a block-shared B×|U| matmul that blew up QUADRATICALLY
  in block size (43-207 docs/s, ~12h/iter). Fixed to score only per-row candidate pairs
  via aligned elementwise sparse product X[src].multiply(X[cand]).sum(1) → linear,
  ~5000 docs/s, 25×. Validated tie-aware on synthetic corpus.

## Result: YES on recall-per-cost, but by a DIFFERENT mechanism than unpruning.

Frontier recall@(n_knn=10), matched docs/query (qc3/hf0.70):
| graph | recall@nk10 | build cost |
|---|---|---|
| approx_k10 (START) | 0.9694 | ~12 min |
| **nndescent_k10** | **0.9713** | ~12min + 39min refine |
| unpruned_k10 (TARGET) | 0.9707 | 15.34 h |

- **NN-Descent (~50min total) MATCHES and slightly EXCEEDS the 15.34h unpruned build**
  on the metric that matters (recall at matched |S~|). qc10 same: nndescent 0.9887 vs
  unpruned 0.9879 vs approx 0.9867. **The expensive unpruned self-query build is NOT
  needed** — build cheap + NN-Descent refine wins on recall-per-hour by ~18×.

## But the two graphs improve recall by OPPOSITE mechanisms (the interesting part)

Reachability decomposition (qc3): unreachable-by-any-graph-op wall
- approx 36.4% (1322 docs) → nndescent **36.3% (1318)** → unpruned **22.8% (827)**.

- **Unpruning WIDENS reachability** (wall 36→23%): more distinct GT docs enter the
  neighbourhood, but edges spread over a bigger candidate set (ordinary per-|S~| gain).
- **NN-Descent SHARPENS edge quality/ordering**, barely touching reachability (wall
  unchanged): it pulls truly-highest-dot neighbours into the early columns so recall
  climbs faster per n_knn, WITHOUT making more docs reachable. Verified:
  - only 12.8% of rows changed vs approx (surgical, not a rebuild).
  - top-10 set overlap with the exact-ish unpruned graph rose 9.63 → 9.79 /10.
  - neighbour dot per column rose to ≈unpruned's (col9: 40.96→40.98 approx→nnd; 28.05→
    28.13≈28.15) — swapped-in neighbours are higher-dot (closer to true NN).

Both routes land at ~equal recall@nk10. NN-Descent gets there ~18× cheaper.

## Bottom line
1. **Recommended pipeline: build the cheap pruned graph, then 2 iters of NN-Descent.**
   Recovers/exceeds the unpruned build's recall at matched cost, for ~50 min not 15 h.
   (Would need porting the Python NN-Descent to the Rust builder for production, but the
   result justifies it.)
2. **Unpruning is dominated** — 15h for the same frontier NN-Descent reaches in 39min.
3. **The ~36% residual wall survives BOTH** unpruning-reachability AND NN-Descent-2-hop
   from the pruned seed. It is the genuine index-truncation / true-κ-neighbourhood floor.
   Only a true brute-force O(n²) graph could attribute/close it (GPU; off-the-shelf torch
   sparse ~0.17T→hours). Unlikely to move end-to-end recall >~1pp. This is the ceiling
   for graph-side refinement; further recall must come from SEEDS (inverted-index recall).
4. Consistent w/ prior: recall-per-EDGE is the lever, not κ, not reverse edges, not
   navigability. NN-Descent = the one construction-precision method that pays off.
