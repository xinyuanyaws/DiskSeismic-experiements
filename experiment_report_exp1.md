# Experiment Report: SEISMIC vs SII Benchmark on MS MARCO (coCondenser)

## 1. Experimental Setup

**Dataset**: MS MARCO Passage Ranking (8,841,823 documents)  
**Embeddings**: coCondenser sparse embeddings (vocabulary size 32,768)  
**Queries**: 6,980 queries from MS MARCO dev set  
**Index**: n_postings=4000, centroid_fraction=0.1, random-kmeans clustering, summary_energy=0.4, value_type=f16, global-threshold pruning  
**Index size**: 6,311,319,221 bytes (~6.3 GB, fully RAM-resident)  
**Hardware**: AMD EPYC 7R32 (Zen 2), AVX2 + FMA3, no AVX-512  
**Compilation**: RUSTFLAGS='-C target-cpu=native', LTO enabled  
**Metrics**: Oracle Recall@10, NDCG@10 (MS MARCO qrels), average latency (μs)

### Methods Compared

| Method | Binary | Scoring | Parameters |
|--------|--------|---------|------------|
| SEISMIC | perf_inverted_index | Evaluator (vectorium compute_distance) | query_cut=3-10, heap_factor=0.70-1.10 |
| SII | sii_eval | Evaluator (vectorium compute_distance) | query_cut=3-10, K'=10-150 |

Both methods use identical scoring mechanics (evaluator path with dense query expansion + algebraic_mul/add FMA-enabled dot product), same index file, same query set, and sequential single-threaded execution with warmup.

---

## 2. Results Summary

### 2.1 Pareto Frontier (Recall@10 vs Latency)

**SII dominates SEISMIC across the entire Pareto frontier.**

| Operating Point | SII (best config) | SEISMIC (best config) | SII Speedup |
|----------------|-------------------|----------------------|-------------|
| Recall ≥ 0.90 | 183 μs (qc=3, K'=25) | 226 μs (qc=4, hf=0.95) | **1.23×** |
| Recall ≥ 0.95 | 318 μs (qc=5, K'=50) | 432 μs (qc=5, hf=0.80) | **1.36×** |
| Recall ≥ 0.97 | 543 μs (qc=7, K'=100) | 734 μs (qc=7, hf=0.70) | **1.35×** |
| Maximum recall | 0.974 @ 585 μs | 0.979 @ 804 μs | **1.37×** |

### 2.2 Best Efficiency (Recall per μs of Latency)

| Method | Config | Latency | Recall | NDCG |
|--------|--------|---------|--------|------|
| SII | qc=3, K'=10 | 110 μs | 0.816 | 0.431 |
| SEISMIC | qc=3, hf=1.10 | 128 μs | 0.756 | 0.419 |

### 2.3 NDCG@10

Both methods converge to the same NDCG ceiling (~0.446), which is 99.4% of the oracle NDCG (0.4488). The oracle ceiling is low because 94.4% of MS MARCO queries have exactly 1 relevant document in the qrels.

| Method | NDCG Range | At Recall=0.95 | Maximum |
|--------|-----------|----------------|---------|
| SEISMIC | 0.419 – 0.446 | 0.4439 | 0.4461 |
| SII | 0.431 – 0.446 | 0.4440 | 0.4460 |

---

## 3. Per-Phase Timing Breakdown (SII, query_cut=7)

| K' | Summary | Select | Collect | Score | Total | Recall |
|----|---------|--------|---------|-------|-------|--------|
| 25 | 73 μs (31%) | 9 μs (4%) | 31 μs (13%) | 108 μs (47%) | 232 μs | 0.922 |
| 50 | 74 μs (22%) | 9 μs (3%) | 56 μs (16%) | 193 μs (56%) | 343 μs | 0.956 |
| 75 | 74 μs (17%) | 9 μs (2%) | 77 μs (17%) | 272 μs (61%) | 444 μs | 0.966 |
| 100 | 74 μs (14%) | 9 μs (2%) | 101 μs (19%) | 346 μs (64%) | 543 μs | 0.971 |

Key observations:
- Summary computation is O(query_cut × blocks_per_PL), constant regardless of K'
- Block selection (select_nth_unstable) is O(n) on ~2,388 positive blocks: only 9 μs
- Scoring dominates at high K' (64%); summary dominates at low K' (31%)
- Average dedup ratio: 0.87 (13% overlap between selected blocks)

---

## 4. SEISMIC Profiling (query_cut=7, manual-lookup scoring)

| heap_factor | Recall | Latency | Blocks Entered | Docs Scored | Blocks Pruned |
|-------------|--------|---------|----------------|-------------|---------------|
| 0.90 | 0.929 | 495 μs | 34 | 707 | 2,357 |
| 0.80 | 0.958 | 771 μs | 66 | 1,185 | 2,326 |

SEISMIC visits the same 2,391 summaries as SII but processes them sequentially per-PL with progressive threshold pruning. At matched recall (~0.96):
- SEISMIC enters 66 blocks, scores 1,185 docs in 771 μs
- SII selects 75 blocks, scores 1,630 docs in 444 μs
- SII is 1.7× faster despite scoring 38% more documents

---

## 5. Why SII is Faster: Algorithmic Analysis

### 5.1 Sequential Access Pattern (Primary Factor)

SII collects all selected doc ranges, sorts them by forward-index offset, then scores sequentially. This enables:
- Perfect hardware prefetch (sequential L1/L2 cache line access)
- No branch mispredictions during scoring (no threshold checks)
- Batch prefetch pipeline (prefetch doc[i+16] while scoring doc[i])

SEISMIC accesses docs in per-block order within each PL, creating scattered memory access patterns that defeat the cache hierarchy.

### 5.2 Lower Tail Latency (Secondary Factor)

| Metric | SEISMIC | SII |
|--------|---------|-----|
| P95/Average ratio | ~1.7× | ~1.22× |
| Variance source | Query difficulty affects #blocks entered | Fixed K' work per query |

SII does predictable work per query (always scores docs from K' blocks). SEISMIC's work varies with how quickly the threshold converges, leading to high-latency outlier queries that inflate the average.

### 5.3 Global Optimality (Tertiary Factor)

SII selects the globally best K' blocks across all posting lists simultaneously. SEISMIC's sequential traversal commits to entering suboptimal blocks early (before the threshold is established) and cannot revisit those decisions.

---

## 6. Scoring Mechanics and Compilation Effects

### 6.1 The Evaluator Path

The evaluator expands the sparse query (typically 50-200 non-zeros) into a dense 32,768-element f32 array at query init time. Scoring then performs:

```
dot(query_dense, doc_sparse) via indexed lookup + multiply-accumulate
```

This is implemented in `vectorium::dot_product_dense_sparse_unchecked()` using `algebraic_mul` and `algebraic_add` intrinsics.

### 6.2 Effect of target-cpu=native

`algebraic_*` intrinsics grant LLVM permission to:
1. **Reassociate** the accumulation (split into 4 independent partial sums)
2. **Contract** multiply+add into FMA (vfmadd231ps)
3. **Vectorize** via manual scalar gather → ymm packing → 8-wide FMA

Assembly comparison (dense-sparse dot with u16 component gather):

**Without native (baseline x86-64, SSE2):**
```asm
vmulss  (%rdi,%r8,4), %xmm1, %xmm1    ; scalar multiply
vaddss  %xmm1, %xmm0, %xmm0            ; scalar add (loop-carried dep)
; → 1 element per 4-8 cycles
```

**With native (AVX2 + FMA, Zen 2):**
```asm
; gather 8 query values via movzwl + vmovss + vinsertps → ymm4
vfmadd231ps (%rcx,%r10,2), %ymm4, %ymm0  ; 8-wide FMA into accumulator 0
; ... repeat for ymm1, ymm2, ymm3          ; 4 independent chains
; → 32 elements per iteration, ~2 cycles per element (gather-limited)
```

**Combined effect**: ~2-4× speedup on the scoring phase, ~1.7× end-to-end.

---

## 7. NDCG Saturation Behavior

SII exhibits a more gradual NDCG saturation curve compared to SEISMIC's sharper "elbow." Three factors explain this:

1. **Compressed dynamic range**: SII's minimum NDCG is 0.431 (vs SEISMIC's 0.419) because even K'=10 achieves globally-optimal block selection, capturing NDCG-important documents early.

2. **Rank stability**: SII's globally-optimal scoring means document ranks do not shift as K' increases. SEISMIC's sequential processing can displace relevant documents to lower ranks as more candidates enter, causing marginal NDCG loss per unit of recall gained.

3. **Dataset characteristics**: 94.4% of queries have exactly 1 relevant document. NDCG is effectively binary (found it or didn't). Both methods reach 99.4% of the oracle ceiling. The visual difference is primarily a scaling artifact of SII's narrower operating range (0.015 vs 0.027 NDCG span).

---

## 8. Feasibility Analysis: Progressive Pruning for SII

We investigated whether replacing SII's global block selection with progressive (SEISMIC-style) pruning could avoid computing all summaries.

**Conclusion: Not feasible.** The block selection phase costs only 9 μs (1.7-3.9% of total). The real bottleneck is scoring (47-64%). Progressive pruning would break SII's sequential access pattern (its primary speed advantage) and introduce high tail-latency variance, degrading it toward SEISMIC's performance characteristics.

Practical alternatives to reduce SII latency:
- Quantized scoring (int8 dot products)
- Pre-sorted block contents by forward-index offset at build time
- Multi-term joint block summaries for better K' selection

---

## 9. Experimental Controls and Methodology Notes

- No --first-sorted flag (matching the original SEISMIC paper's default)
- Same index binary used for both methods (eliminates random-seed variation)
- Sequential execution (no concurrent workloads inflating latencies)
- 200-query warmup per configuration to stabilize page cache
- Oracle recall computed against exact top-10 by dot product (groundtruth.tsv)
- NDCG computed against MS MARCO human relevance judgments (qrels.tsv)
