# Research Directions: Disk-Resident SII — Mechanisms from SOTA Disk-ANN

Date: 2026-06-15. Grounded in (a) our measured disk-SII data, (b) a literature sweep of
disk-resident ANN systems, (c) assets already on this box. Every borrowed mechanism is
mapped to one of three levers and tagged by transfer risk.

## The bottleneck, decomposed (from our own measurements)
Disk SII at query_cut=5, K'=50 scores ~1,138 docs/query; each doc is a random ~480 B read.
- **L1 — fewer fetches:** scoring 400–1,100 docs/q; most are non-results.
- **L2 — cheaper per fetch:** mmap+per-doc-madvise = ~207 µs/doc cold, 128 µs under 5 GB cgroup
  pressure (disk_experiment_conclusions.txt §3.4, §3.8). EBS gp3 ~250–478 µs random 4 KB.
- **L3 — locality:** co-accessed docs scattered across the 4.3 GB FI; ~480 B used of each 4 KB page.

## What's ALREADY on this box (grounds the advice)
- `src/quantized_summary.rs`: 8-bit scalar-quantized summaries (`values: Box<[u8]>`, `quantize()`)
  ALREADY EXIST. SII's RAM sketch (lever-1 first half) is built.
- `MmapForwardIndexV2`: the on-disk FI is **f16** — NOT yet int8 (lever #4 open).
- `/home/ec2-user/BMP`: Block-Max Pruning cloned + indexed on this corpus (bp-msmarco-unicoil).
- `cpp-lucene/rabitq_sparse_rp_256bit_report.txt`: **we ALREADY ran RaBitQ on sparse** — see below.

## RANKED DIRECTIONS

### #1 Batched async I/O (io_uring / libaio + O_DIRECT) — LEVER L2 — HIGHEST ROI, LOWEST RISK
Replace mmap + per-doc madvise with O_DIRECT + batched async submission of the per-query
400–1,100 reads. Evidence: io_uring 1,417K IOPS vs sync pread 814K (+75%) (Axboe 2019);
mmap is actively harmful for larger-than-RAM random reads — drops to ~0 IOPS during eviction,
32× readahead amplification (Crotty/Leis/Pavlo, CIDR 2022). DiskANN/Starling both use O_DIRECT
and explicitly rejected mmap. Our own §5.1 already concluded mmap is "fundamentally expensive."
Expected: turns ~80–360 ms serial wait into ~(count / IOPS), bounded by gp3 IOPS not latency×count.
Risk: zero recall change (pure I/O mechanics). Effort: medium (new IO backend in sii_eval).

### #2 Two-stage: score 8-bit summaries in RAM, fetch only top-K full docs — LEVER L1 — HIGH
This is the DiskANN/FusionANNS pattern, already half-built in SII (summaries). The forward-index
fetch should be gated: rank candidates by the in-RAM quantized summary score, fetch full f16
vectors from disk ONLY for the top-N (e.g. 100–200) that can still enter top-10, rerank exactly.
Evidence: SEISMIC evaluates 2,198 docs (0.025%) at 97% acc (arXiv:2404.18812); DiskANN PQ-prefilter
targets "<10 round-trips" vs "several hundred." Lassance SIGIR'23: reranking 1000 from a pruned
index ≈ no loss. Risk: approximate, tunable by N. Effort: medium (we already have CDC pre-filter code).

### #3 Co-access page clustering + read-whole-page (Starling Block Shuffling) — LEVER L3 — HIGH
Reorder the FI so co-fetched docs sit on the same 4 KB page; once a page is read, score all ~8
docs on it. Build the co-access graph from posting-list co-membership or query-log co-fetch, run
BNF reordering. Evidence: Starling (Wang et al., SIGMOD 2024) — 12× higher page overlap than
k-means, vertex utilization 0.0625→0.34, ~2× over DiskANN. ~480 B docs → ~8/page → up to ~8×
fewer reads if well-clustered. Risk: low recall change (just layout); build-time reorder cost.
Effort: high (offline reorder + FI rewrite). NOTE: SII blocks are already clustered (random-kmeans);
the open work is mapping block membership → physical disk-page adjacency in the FI.

### #4 int8 forward index — LEVER L2 (bytes/fetch) — DO REGARDLESS, TRIVIAL
Quantize the on-disk f16 impacts to int8: 4.3 GB → ~2.2 GB. Lets more FI stay in page cache, halves
transfer. Evidence: 8-bit near-lossless at MS MARCO scale (Crane CIKM'13 bit-growth law ~⌈g+h·1e-4·√|D|⌉;
uniCOIL/Guided-Traversal 8-bit "no measurable loss," up to 4×/5.8× P99). int4 is where √|D| starts to bite.
Risk: negligible at int8. Effort: trivial (reuse utils::quantize, already in repo).

### #5 SPANN-style contiguous length-bounded list storage — LEVER L3 — MEDIUM
Store each posting list's FI docs contiguously → one sequential 12–48 KB read replaces N scattered
reads. Evidence: SPANN (Chen et al., NeurIPS 2021) bounds lists to 12 KB(byte)/48 KB(float), 2× over
DiskANN at billion scale, "80% of queries search 6 lists." Caveat: a doc lives in many lists → needs
primary-list assignment or replication (SPANN +20% storage via ε₁=10 closure). Risk: storage blowup.

### #6 Query-aware dynamic pruning of which blocks to open — LEVER L1 — MEDIUM (complements existing)
Add an ε-style stopping rule (skip a block/list whose best-possible contribution can't beat the heap
threshold). SII already has heap_factor block pruning; SPANN's ε₂ posting-list pruning (0.6@R@1, 7.0@R@10)
is a complementary list-level rule. Risk: approximate, already partially present.

## DO NOT PURSUE (evidence-backed dead ends)
- **RaBitQ on the sparse vectors.** We ALREADY ran it (cpp-lucene/rabitq_sparse_rp_256bit): best
  0.852 recall@10 @ 3,281 µs, never cleanly >0.90 — DOMINATED by the current SII evaluator
  (0.92 @ 315 µs RAM). Root cause confirmed by literature: RaBitQ's dense random rotation destroys
  sparsity; bit budget is per-ambient-dim over 30k vocab (Gao&Long SIGMOD'24 — dense-Euclidean only).
  RaBitQ is ONLY viable on the SEPARATE dense co-condenser 768-d embeddings (Extended RaBitQ B=4–5 →
  90–95% recall, 6–8× compression) — a different index, not the sparse FI.

## Suggested experimental sequence
1. #4 int8 FI (trivial, do first; measures cache-pressure relief).
2. #1 io_uring batched O_DIRECT in sii_eval (biggest latency win; we proved mmap is the problem).
3. #2 two-stage summary-gated fetch (biggest docs/query win; reuse CDC code).
4. #3 co-access page reorder (highest-effort, biggest locality win) — only if 1–3 insufficient.

## Key citations
- Starling: Wang, Xu, Yi, Wu, Peng, Ke, Gao, Xu, Guo, Xie. SIGMOD 2024. arXiv:2401.02116
- SPANN: Chen et al. NeurIPS 2021. arXiv:2111.08566
- DiskANN/Vamana: Subramanya et al. NeurIPS 2019
- FusionANNS: Tian et al. USENIX FAST 2025. arXiv:2409.16576
- SEISMIC: Bruch, Nardini, Rulli, Venturini. SIGIR 2024. arXiv:2404.18812
- BMP: Mallia, Suel, Tonellotto. SIGIR 2024. arXiv:2405.01117
- RaBitQ: Gao, Long. SIGMOD 2024. arXiv:2405.12497 (dense-only)
- io_uring: Axboe 2019. mmap caveats: Crotty, Leis, Pavlo, CIDR 2022
- Wacky weights warning: Mackenzie, Trotman, Lin. TOIS 2023. arXiv:2110.11540
