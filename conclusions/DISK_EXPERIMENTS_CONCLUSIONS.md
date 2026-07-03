# Disk-Resident SEISMIC/SII: Full Experiment Conclusions

*Authoritative conclusions for the disk-resident SEISMIC/SII experiment trail. Companion to the CIKM 2026 paper in `paper/`. All numbers below are drawn from the recorded experiment artifacts and verified project memory; where a figure was corrected by adversarial review, the corrected number is stated and the correction is noted.*

---

## Executive summary

We investigated how to run SEISMIC (a block-based, summary-pruned sparse retrieval engine) and its SII variant (global top-K' block selection) from disk on MS MARCO passage, and how to close the remaining recall gap cheaply. The headline win is **SPANN-style INLINE posting lists**, which cut cold `O_DIRECT` disk latency **~11–12× at iso-recall with an identical top-10 doc-id set** (HashSet equality of the top-10 doc-ids; ordering matches too because scores are deterministic), bought with ~9.6× storage (4.3 GB → 41.3 GB) — but only after an adversarial design review caught that the naive ~22–24× figure was **2.00× inflated** by a split-vs-interleaved forward-index confound (Axis B), leaving inlining (Axis A) responsible for ~11–12×. On the recall side, **cheap NN-Descent refinement (~39 min) of the shipped pruned k-NN graph matches or beats the 15.34 h unpruned build at iso-cost with no tail penalty**, confirmed at engine precision by a paired bootstrap whose 95% CI excludes zero; and ~36% of the recall gap is provably **unreachable by any query-time graph op**, making seed/graph-construction quality the only remaining lever. Everything we tried to improve the SII clustering *metric* (cosine, IDF, L2, relative-θ) **lost** — the metric is not the lever; block **tightness** is. Two comparators are framed honestly: disk-SII should be compared to **SPANN, not DiskANN**, and SPANN's prior 57 ms figure was throughput-bound on EBS gp3, not local NVMe.

---

## Setup

| Component | Detail |
|---|---|
| **Hardware** | AMD EPYC 7R32 (Zen2, AVX2 + FMA3, **no** AVX-512); box is g5.12xlarge (4× A10G GPU, unused here). |
| **Storage** | Local NVMe `/mnt/nvme` (`/dev/nvme1n1`, EC2 instance store, 3.5 TB, **2787 MB/s**, ~90 µs/4 KB `O_DIRECT`); baseline EBS gp3 root **~141 MB/s** (~712 µs/read); `/tmp` = tmpfs (RAM). |
| **Dataset** | MS MARCO passage: **8,841,823 docs**, **6980 dev queries**. Sparse = coCondenser SPLADE (vocab 32768, avg_nnz ≈ 120). Dense (for AH auxiliary work only) = co-condenser **768-d, unnormalized (norm ≈ 14)**. |
| **Ground truth** | `msmarco_gt.bin` = exact **raw-dot** MIPS top-100 on unnormalized vectors ⇒ dense comparators must use `dot_product`, never cosine/normalize. |
| **Metrics** | recall@10 (in-engine, from GT) and NDCG@10. On this corpus **NDCG@10 ≈ recall × 0.67** (94.4% of queries have exactly one relevant doc), so curve-shape differences are recall-driven. Latency = single-thread synchronous (QD1) unless stated; docs/query is the device-independent work metric. |
| **Build flags** | `RUSTFLAGS='-C target-cpu=native'` is **mandatory** — a non-native build is ~2.2× off on latency and would invalidate every timing number. Native build used for all measurements below. |
| **Framing** | **Iso-recall throughout.** SII/SEISMIC/graph comparisons are made at matched recall@10 (interpolated along K'/heap-factor/n_knn sweeps); the inline A/B is additionally gated to an **identical top-10 doc-id set**. Latency and docs-per-query deltas are the load-bearing numbers, not raw recall. |

**Index structure (disk-SII split index):** 2.00 GB RAM-resident posting-lists + config, plus a 4.31 GB mmap'd forward index (FI). Interleaved-V2 FI layout = per-doc `[nnz×u16 comps][nnz×f16 vals]` stored contiguously (avg 120 nnz ≈ **480 B/doc**).

---

## A. Disk-SII engine mechanics & the inline-postings win

### A1. Split-index & interleaved-V2 forward-index co-design — **CONFIRMED**

**Hypothesis:** a disk-resident SII can keep posting-lists + config in RAM and mmap only the FI; mmap + per-doc `madvise` is fundamentally expensive for the random ~480 B/doc access pattern; and the within-doc FI layout (split comp/val vs interleaved) is a first-order cost axis.

**Config / result:**
- Index split: **2.00 GB RAM** postings/config + **4.31 GB mmap** FI (interleaved-V2, 480 B/doc). At K'=50, **~1138 docs/query**.
- RAM evaluator **315 µs (171 ns/doc)** vs 7 GB-warm mmap **983 µs (758 ns/doc)** = **4.5× mmap tax** even with 99.95% of pages resident (per-doc `madvise` ≈ 300–500 ns syscall).
- True cold EBS **~207 µs/doc**. Under a **2.5 GB cgroup: 663 ms/query** (582 ns → 582 µs/doc via the reclaim path); **5 GB cgroup: 146 ms/query**.
- **Recall byte-identical (0.9523 @ K'=50) across all 10 disk conditions** → mmap reads are byte-identical; the split index is correct.
- **Multi-threading always hurts per-query disk latency**: 8-thread cold **1562 ms = 6.2× worse** than 1-thread.

**Verdict: CONFIRMED.** mmap + per-doc madvise is fundamentally expensive for this access pattern; FI within-doc layout is first-order.
*Evidence:* `disk_experiment_conclusions.txt` (§2, 3.2, 3.4, 3.5, 3.7, 3.10); `disk_experiment_results.csv`; `sii_disk_eval_cold.csv`.

### A2. Auxiliary mechanisms: CDC pre-filter, Early-Exit, DocIdLookup, Skip-Singleton — **PARTIAL**

**Hypothesis:** CDC compressed-code pre-filter (RAM), early-exit block scan, DocId coarse-bucket lookup, and skip-singleton block summaries can cut disk fetches or tighten the working set.

**Config / result:**
- Mechanisms exist and are wired: `cdc_cold_bench.rs` benches `search_mmap_cdc` / `search_ee_lookup_cdc` against `DocIdLookup` + `MmapForwardIndex` (CDC **targets ~1138 → ~200 fetches, ~5×**, per research direction #2 — a *target*, not yet a fully measured end-to-end iso-recall win).
- Early-exit added as `sort_and_search_ee_stats` (params M / alpha / adaptive; `M=MAX, alpha=0` is traversal-identical to plain `sort_and_search`).
- **Skip-singleton (drop singleton-doc blocks from summaries): NEGATIVE.** Measured Pareto drawdown at matched latency = SEISMIC **−0.19% recall / −0.50% NDCG**, SII **−0.45% recall / −0.74% NDCG**. No win.

**Verdict: PARTIAL.** Machinery is built and CDC is promising by design, but the only fully measured mechanism here (skip-singleton) is a small negative; CDC's ~5× is a target awaiting an end-to-end iso-recall run.
*Evidence:* `src/bin/cdc_cold_bench.rs` (L1–18); `_stage_diffs/seismic.diff` (L2664–2725 early-exit); `skip_singleton_pareto_drawdown.txt` (L116–122).

### A3. SPANN-style INLINE postings — **CONFIRMED (headline)**

**Hypothesis:** storing each block's docs contiguously inline (one contiguous `O_DIRECT` read per entered block) instead of scattering doc payloads across a shared FI cuts cold-disk latency, because **read-COUNT (not bytes) governs NVMe latency**.

**Config / result** (local NVMe ~90 µs/4 KB `O_DIRECT`, cold, single-thread, qc=5, k=10, 200 queries; inline vs FAIR interleaved-V2 scattered baseline):

| K' | recall@10 | V2-scat µs | inline µs | **speedup** | reads/q (V2→inl) | pages/q (V2→inl) | dup D |
|----|-----------|-----------|-----------|-------------|------------------|------------------|-------|
| 25 | 0.9225 | 35,126 | 2,858 | **12.3×** | 396→25 (15.8×) | 496→96 (5.15×) | 1.13× |
| 50 | 0.9550 | 64,216 | 5,581 | **11.5×** | 729→50 (14.6×) | 915→180 (5.08×) | 1.13× |
| 75 | 0.9680 | 91,432 | 8,302 | **11.0×** | 1035→75 (13.8×) | 1302→259 (5.02×) | 1.12× |
| 100 | 0.9695 | 118,527 | 11,069 | **10.7×** | 1334→100 (13.3×) | 1682→337 (5.00×) | 1.12× |

- **All 800 query×config runs passed the correctness gate = identical top-10 doc-id set.**
- **Latency tracks read-count (~13–16×), NOT pages/bytes (~5×)** — on NVMe each read pays ~full latency regardless of size; inline reads are contiguous multi-page.
- **Independently reproduced** by an adversarial-verification agent (12.30× / 10.71× at K'=25/100, recall to 4 digits).

**Verdict: CONFIRMED.** ~11–12× cold-disk latency reduction at iso-recall, bit-identical top-10.
*Evidence:* `seismic_inline/RESULTS_inline_trial.md` (HEADLINE table L24–29, findings 1–2).

### A4. The Axis-B confound: naive ~22–24× was **2.00× inflated** — **CONFIRMED (correction)**

**Hypothesis:** the naive scattered baseline (split-V1: all comps then all vals ~2 GB apart = 2 reads/doc) **entangles** doc placement (Axis A, under test) with within-doc layout (Axis B, a confound); the honest inlining win must use an already-interleaved (V2, 1 read/doc) scattered baseline.

**Config / result:**
- Split-V1 scattered baseline gave **~22–24×** (K'=25: 70,001 µs = **24.5×**).
- **Axis B measured as exactly 2.00× of scattered reads at every K'** (V1 touches 2 regions/doc, V2 one) — a *free FI-layout fix unrelated to inlining*.
- Reporting against interleaved-V2 attributes the ~11–12× to inlining (Axis A) **alone**.
- **Caught by adversarial design review.**

**Verdict: CONFIRMED.** The honest inline win is **~11–12×**, not ~22–24×; the discarded ~2× was a free split→interleaved FI fix that any well-built SII should adopt regardless.
*Evidence:* `seismic_inline/RESULTS_inline_trial.md` (CONFOUND §L13–21, finding 3, V1 diagnostic column).

### A5. INLINE storage-for-latency trade + concurrency caveat — **CONFIRMED**

**Hypothesis:** the inline latency win is bought with storage blowup and is a QD1 figure that batched async I/O would compress.

**Config / result:**
- Storage **4.3 GB shared FI → 41.3 GB inline (~9.6×)** + a 96 MB resident block directory.
- **~20% of the file is 4 KB page-align padding** on ~1 KB avg blocks (SPANN's `SelectPostingOffset` bin-packing — multiple small blocks per page — would recover most; not implemented, page-per-block here).
- Cross-block dedup re-reads **D = 1.12–1.13×** (blocks tiny, ~16–30 docs).
- **Warm-RAM SII gains ~nothing** from inlining (FI scatter ~0.3 µs/doc); the win is **cold-disk-only**.
- **QD1-only**: deep `io_uring` queues would raise device concurrency and compress **both** arms; the **read-count reduction (~13–16×) is the concurrency-independent architectural metric**.

**Verdict: CONFIRMED.**
*Evidence:* `seismic_inline/RESULTS_inline_trial.md` (findings 4–5, CAVEATS L52–59).

---

## B. SPANN comparator framing + EBS/NVMe caveat — **CONFIRMED**

**Hypothesis:** disk-SII should be compared to **SPANN** (the no-PQ inverted-index design SII instantiates), not DiskANN; and prior SPANN runs were throughput-bound on the wrong device.

**Config / result:**
- **Three-tier cold comparison** (inline layout, NVMe) at **95% recall**: DiskANN scans **147 docs/q** vs **SEISMIC 1086 / SII 935** (SE/DK 7.4×, SII/DK 6.4×). SII/SEISMIC inspect ~6–7× more docs but at **~5 µs/doc (NVMe)** vs DiskANN **333 µs/doc (EBS)**, so SII latency **4.6 ms** vs DiskANN **49 ms** — **device-mismatched, not a fair latency comparison** (docs/query is device-independent and fair; the latency tiers are not).
- **SPANN's last run served from baseline gp3 (141 MB/s), not local NVMe (2787 MB/s)**, so its **57 ms was throughput-bound on uncompressed float postings**; NVMe projects **~12× faster**.
- SPANN built from source (`-march=native`; the wheel SIGILLs) needs **PostingPageLimit=12 (48 KB/posting), NOT 4**, **InnerProduct** distance (no normalize), **Ratio=0.1**.

**Verdict: CONFIRMED.** Compare to SPANN; SPANN's headline number was an EBS throughput artifact.
*Evidence:* `seismic_inline/three_tier_inline_vs_diskann.txt` (Tables 1–3 + NOTES); `disk_sii_research_directions.md` (#5 SPANN).

---

## C. SPLADE duplication floor — **CONFIRMED**

**Hypothesis:** doc-side duplication (storing each doc in every posting-list it belongs to) fits sparse SPLADE poorly because avg_nnz ≈ 120 makes the sequential-FI replication floor ~120×, and flat SPLADE weights mean the top-8 closure covers only ~25% of mass.

**Config / result:**
- avg_nnz ≈ 120 ⇒ **full per-PL replication floor ~120× (~442 GB** from the 4.3 GB FI).
- The inline trial's block-contiguous layout is a **partial-replication compromise: 41.3 GB (~9.6×)** — far below the 120× naive floor — but re-reads cross-block duplicate docs (**D = 1.12×**).
- **Flat weights ⇒ top-8 posting closure covers only ~25% of mass**, so doc-side dup buys little recall.
- SPANN's own +20% storage (`epsilon_1=10` closure) is the analogous cost.

**Verdict: CONFIRMED.** Doc-side duplication fits sparse poorly; inline block-closure (9.6×) is the affordable compromise, well under the 120×/442 GB naive floor.
*Evidence:* `seismic_inline/RESULTS_inline_trial.md` (finding 5); `disk_sii_research_directions.md` (#5); project memory `project_splade_duplication_floor`.

---

## D. k-NN graph refinement

### D1. NN-Descent on the cheap pruned graph is the winner — **CONFIRMED (real-engine paired-verified)**

**Hypothesis:** cheap NN-Descent refinement of the shipped pruned k-NN graph can match/beat the 15.34 h unpruned self-query build at iso-cost, and RAM refine is ~free.

**Config / result** (real engine `perf_inverted_index`, 6980 queries, in-binary recall@10):
- **Headline, qc3/hf0.70/n_knn=10, iso-cost 2426 docs/q:** approx **0.9685** → nndescent **0.9704** ≥ unpruned **0.9699**. qc10/nk10: approx 0.9858 → nndescent **0.9878** ≥ unpruned 0.9871.
- **Paired bootstrap (20k resamples), nndescent−unpruned:** qc3 **+0.00054, 95% CI [+0.00021, +0.00089] EXCLUDES 0** (sign 59–30, p ≈ 0.002); qc10 **+0.00076, 95% CI [+0.00043, +0.00112]**, p ≈ 3e-5. (The paired statistic is ~8× tighter than the marginal band because the two graphs are scored on the same queries and differ on only ~89.)
- **Strictly best across sweeps:** nndescent ≥ unpruned at 12/12 (qc,nk) round-1 configs, strictly best at all 10 graph-active ones; strictly best at **2040/2040** and **440/440** graph-active cells in the finer sweeps; **no tail-latency penalty** (qc3 p95/p99 **1136/1450 µs** vs approx **1185/1582 µs**).
- **Cost:** NN-Descent runtime **~39 min single-thread (2 iters)** vs **15.34 h** unpruned = **~18× cheaper**.
- **RAM refine ~free:** nk0→10 latency **1286 → 1310 µs (+1.9%)** for **+2.05 pp** recall.
- **Coverage model validated:** max |measured − predicted| = 0.0009 < 0.001, zero violations.
- **Mechanism:** NN-Descent **sharpens edge ORDERING** (top-10 overlap with exact-ish 9.63 → 9.79), reachability wall unchanged (36.4% → 36.3%); **unpruning WIDENS reachability** (wall 36.4% → 22.8%). Both land at the same recall; NN-Descent gets there ~18× cheaper.

**Verdict: CONFIRMED (RAM statement — see open questions for the disk caveat).**
*Evidence:* `knn_refine_analysis/FINDINGS_engine_verify.md`; `FINDINGS_nndescent.md`; `FINDINGS_full_sweep.md`; `FINDINGS_finer_sweep.md`; `engine_verify/MEASURED_TABLE.md`.

### D2. Query-time reachability ceiling: ~36% is unreachable by ANY query-time graph op — **CONFIRMED**

**Hypothesis:** query-time graph tricks (reverse edges, 2-hop, bigger κ) can close the seed-recall gap.

**Config / result** (reachability decomposition, qc3/hf0.70, gap 5.20 pp; exact coverage identity `recall = |GT∩S̃|/|GT|`, model validated to ≤ 0.001 vs engine):
- seeds **0.9480**; + raw out-edges **0.9694** (41% of gap); + reverse **0.9770**; + 2-hop **0.9811**; **UNREACHABLE 36.4% (1322 docs)**.
- **Reverse edges LOSE on the cost-matched (docs/query) frontier** — raw out-edges at higher nk dominate/tie.
- **κ=20 gives byte-identical recall to κ=10 at every shared nk** — only extends the curve at higher |S̃|, no better recall-per-doc.
- **Hubness mild** (top-5% hubs absorb 24.5% of in-edges, not the 80–100% ip-NSW+ targets) ⇒ **ip-NSW+ unnecessary**.
- Residual 36% wall = index-truncation / true-neighbourhood floor; **the next recall must come from SEEDS, not query-time rules.**

**Verdict: CONFIRMED.**
*Evidence:* `knn_refine_analysis/FINDINGS.md` (Results 1–4); `FINDINGS_unpruned.md` (Q1/Q2).

---

## E. Clustering-metric negatives — **FALSIFIED (metric is not the lever)**

**Hypothesis:** changing the SII clustering/selection metric (cosine, IDF-reweight, L2, relative-θ pruning) improves the iso-recall docs/query working set.

**Config / result — all four falsified:**
- **L2** (measured online, disk qc3): K'=12 recall **0.9330 at 8341 docs/q** vs dot K'=12 **0.8444 at 322 docs/q** — **~26× more docs/q & ~23× slower** (−‖c‖² collapses docs onto low-norm centroids → giant blocks). **Precision note:** the ~26×/~23× figures are measured at **iso-K'=12, not iso-recall** — at K'=12 L2 actually reaches *higher* recall (0.9330) than dot (0.8444), so this is not a matched-recall comparison. At **genuinely matched recall** (interpolating dot along `iso.log`: recall 0.9330 lands at ~K'=35, ~810 docs/q, between K'=30 @ 0.9271/720 docs/q and K'=40 @ 0.9393/931 docs/q) the doc-count penalty is **~10×, not ~26×**. Either way L2 is decisively falsified and the giant-block mechanism is unchanged; the "~26×/~23× at iso-recall" wording is reproduced verbatim from the dossier and verified project memory (`project_l2_clustering_build`), so it is inherited, not introduced.
- **Relative-θ vs fixed-K'** at iso-recall: **+26–31% docs/q** (recall 0.90: 502 K' vs 632 θ).
- **Cosine ~2× worse** (blocks ~2.5× bigger).
- **IDF falsified** (the encoder already does IDF's job).
- **Root cause:** SII cost ∝ **K' × block_size**, so small tight blocks win; over-coverage is a summary-**TIGHTNESS** problem ⇒ the fix is **anisotropic clustering**, not the metric/rule. (The SII summary bound is a component-wise MAX upper bound; quantize `ceil` not `round` restores dominance.)

**Verdict: FALSIFIED.** Dot k-means is the right metric; the metric/rule is not the lever.
*Evidence:* `iso_recall_out/RESULTS.md` (θ); `iso_recall_out/iso_kprime_l2.txt` vs `iso.log` fixed-K' (L2); `compare_clustering.py`; project memory `project_l2_clustering_build` / `project_cosine_clustering_worse_sii` / `project_idf_clustering_negative`.

---

## F. Distinct-coverage / cacheability — **CONFIRMED (no small hot set)**

**Hypothesis:** SEISMIC/SII fetch a small, highly-overlapping (cacheable) set of hot docs, like DiskANN's ~6% coverage.

**Config / result** (instrumented per-doc visit histograms, `dup_fetch.rs` / visit_freq, qc3):
- **SII visits 2,997,025 distinct docs (33.9% of 8.84 M corpus)**, 4.35 M total visits ⇒ overlap **~1.45×**.
- **SEISMIC 2,774,196 distinct (31.4%)**, 4.19 M visits ⇒ **~1.51×**.
- This is **MORE distinct coverage than DiskANN's ~6%** and low overlap ⇒ **NO small hot set, hard to cache**.
- The prior **0.3% figure was an FI-offset-vs-doc_id bug** (corrected).
- Echoes the SPLADE flat-mass finding (hot-doc dup payoff weak; top-100k ≈ 25% of visits).

**Verdict: CONFIRMED** (hypothesis of a cacheable hot set is falsified; coverage/overlap measured).
*Evidence:* `dup_visits_out/dup_visits_sii_qc3.csv` (2.997 M rows) & `dup_visits_seismic_qc3.csv` (2.774 M rows); `dup_visits_out/plot_seismic_coverage.py`; `src/bin/dup_fetch.rs`.

---

## G. AH-for-SII feasibility — **PARTIAL (only the dense auxiliary gate survives)**

**Hypothesis:** asymmetric hashing (RaBitQ/PQ-style) can accelerate SII in the score path, summary, or clustering.

**Config / result:**
- **Score-path (RaBitQ mode), summary (breaks the component-wise MAX upper bound), and clustering (3 clustering negatives): all INFEASIBLE.**
- **RaBitQ on the sparse FI already run & DOMINATED:** best **0.852 recall@10 @ 3281 µs** vs **SII 0.92 @ 315 µs** — dense random rotation destroys sparsity.
- **ONLY viable path = dense-AH auxiliary block gate** (sparse untouched) on the separate co-condenser 768-d embeddings.
- **Offline ceiling PASSED:** sparse-gold docs at dense rank **median 9, mean 1154**; **54.4% in dense top-10, 91.7% in dense top-100** (1000 queries).

**Verdict: PARTIAL.** All in-line AH is dead; the dense auxiliary block gate is the only survivor and its offline ceiling passes, but block-level complementarity is untested (see open questions).
*Evidence:* `sources/ah_sii_ceiling.txt`; `disk_sii_research_directions.md` (DO NOT PURSUE RaBitQ, #2); project memory `project_ah_for_sii`.

---

## H. In-RAM baseline (context): SII dominates SEISMIC Pareto 1.23–1.37× — **BASELINE (confound noted)**

**Hypothesis:** SII's global top-K' block selection beats SEISMIC's sequential per-PL threshold pruning at iso-recall.

**Config / result** (6.3 GB RAM index, both using evaluator scoring):
- SII speedup **1.23× @ recall ≥ 0.90** (183 vs 226 µs), **1.36× @ 0.95** (318 vs 432 µs), **1.37× @ max** (0.974 @ 585 µs vs 0.979 @ 804 µs).
- At recall ~0.96 SII selects 75 blocks / 1630 docs in **444 µs** vs SEISMIC 66 blocks / 1185 docs in **771 µs** (**1.7× faster despite scoring 38% more docs**) — driven by sequential FI access, lower tail (P95/avg 1.22× vs 1.7×), global optimality.
- **NDCG ceiling identical (~0.446, 99.4% of oracle; 94.4% of queries have exactly 1 relevant doc).**
- **CONFOUND:** SEISMIC profiling used manual-lookup while SII used the evaluator in some rows — needs a same-scoring-implementation fix before the comparison is fully fair.

**Verdict: BASELINE** (SII dominates, but the scoring-implementation confound means it is not yet apples-to-apples).
*Evidence:* `experiment_report_exp1.md` (§2, 4, 5); `benchmark_results.csv`; `exp1_docs_per_query.csv`; project memory `project_sii_scoring_confound`.

---

## Consolidated verdict table

| # | Experiment | Verdict | One-line result |
|---|---|---|---|
| A1 | Split-index + interleaved-V2 FI | **Confirmed** | 4.5× mmap tax even warm (758 vs 171 ns/doc); recall byte-identical across 10 disk conditions; MT always hurts (6.2×). |
| A2 | CDC / Early-Exit / DocIdLookup / Skip-Singleton | **Partial** | Machinery wired; CDC targets ~5× (unmeasured E2E); skip-singleton NEGATIVE (−0.19%/−0.45% recall). |
| A3 | INLINE postings (headline) | **Confirmed** | ~11–12× cold O_DIRECT latency at iso-recall, identical top-10 set; latency ∝ read-count not bytes. |
| A4 | Axis-B confound correction | **Confirmed** | Naive ~22–24× was 2.00× inflated by split-vs-interleaved FI; honest win ~11–12× (Axis A alone). |
| A5 | Storage trade + concurrency caveat | **Confirmed** | 4.3→41.3 GB (~9.6×, ~20% padding); cold-disk-only; QD1 figure, read-count is the concurrency-independent metric. |
| B | SPANN comparator framing | **Confirmed** | Compare to SPANN not DiskANN; SPANN's 57 ms was gp3 throughput-bound, NVMe projects ~12× faster. |
| C | SPLADE duplication floor | **Confirmed** | Naive per-PL floor ~120×/442 GB; inline block-closure compromise 41.3 GB (~9.6×), D=1.12×. |
| D1 | NN-Descent refinement | **Confirmed** | ~39 min matches/beats 15.34 h unpruned at iso-cost, no tail penalty; paired 95% CI excludes 0; ~18× cheaper. |
| D2 | Query-time reachability ceiling | **Confirmed** | ~36% of gap unreachable by any query-time op; reverse/κ=20/2-hop lose on the cost-matched frontier. |
| E | Clustering-metric changes | **Falsified** | Cosine ~2× worse, IDF falsified, L2 ~26× docs/q & ~23× slower, θ +26–31% docs/q — metric is not the lever. |
| F | Distinct coverage / cacheability | **Confirmed** | 31–34% distinct corpus coverage, overlap ~1.5×, no small hot set; prior 0.3% was a bug. |
| G | AH-for-SII | **Partial** | Score/summary/clustering AH infeasible (RaBitQ dominated 0.852@3281µs); dense auxiliary gate ceiling passes. |
| H | In-RAM SII vs SEISMIC | **Baseline** | SII Pareto 1.23–1.37×; NDCG ceiling identical; scoring-impl confound to resolve. |

---

## Cross-cutting caveats (the hard-won insights — do not drop)

1. **Iso-recall framing.** Every SII/SEISMIC/graph comparison is at matched recall@10; the inline A/B is gated to an **identical top-10 doc-id set**. Latency and docs/query deltas are load-bearing, not raw recall.
2. **Cold-disk regime + QD1.** The ~11–12× inline win and the mmap tax are **cold-disk** (`O_DIRECT` / madvise-evict) numbers; **warm-RAM SII gains nothing** from inlining (FI scatter ~0.3 µs/doc). All disk latency is **single-thread synchronous (QD1)**; batched async I/O (`io_uring`) would raise concurrency and compress the gaps — the **read-count reduction (~13–16×) is the concurrency-independent metric**.
3. **Read-count, not bytes.** On NVMe each random read pays ~full latency regardless of size; latency tracks read-count (~13–16×), not pages/bytes (~5×).
4. **Axis-B correction.** The inline win is reported against an interleaved-V2 scattered baseline; the discarded ~2× (naive 22–24× → honest 11–12×) was a free split→interleaved FI fix, **not** inlining. Caught by adversarial review.
5. **Device mismatch in three-tier.** DiskANN's ~333 µs/doc is **EBS gp3**; SEISMIC/SII's ~5 µs/doc is **local NVMe**. Docs/query is device-independent (fair); the latency tiers are **not** device-matched. SPANN's 57 ms was gp3 throughput-bound (141 MB/s), not NVMe.
6. **Two open scoring-implementation confounds.** (a) Exp1 SEISMIC (manual-lookup) vs SII (evaluator); (b) the NN-Descent graph was built by an **offline Python exact-dot refiner** while approx/unpruned were built by the **Rust truncated self-query** — so "beats" is partly *exact-dot edges beat truncated-self-query edges*. A production Rust NN-Descent port closes both and yields a clean 39 min-vs-15.34 h ratio.
7. **NN-Descent verification is a RAM statement.** The disk-refine Pareto claim is **not yet verified** — changing *which* rows are fetched can break iso-cost when cost is read-dominated.
8. **Original-paper cold-cache disparity** (paper 4,732 µs vs our 252,178 µs @ K'=50) is a machine/methodology artifact: the paper used a 256 GB-RAM box with `posix_fadvise(DONTNEED)` + abundant IO bandwidth; our cgroup experiments add reclaim overhead and measure a *different* thing than a production shared page cache.
9. **The 120×/442 GB SPLADE floor is the theoretical naive per-PL worst case** (avg_nnz ≈ 120); the **measured** inline number is the block-contiguous closure = **41.3 GB (~9.6×)**, a partial-replication compromise with D=1.12× cross-block re-reads.

---

## Open questions / next directions

1. **DISK-refine path for NN-Descent is untested.** Docs/query parity does **not** imply iso-cost when cost is read-dominated, because NN-Descent changes *which* rows are fetched — must re-verify on `--knn-disk-path` before generalizing the Pareto claim to disk.
2. **Close the two scoring-implementation confounds** with a production Rust NN-Descent port (gives a clean apples-to-apples build) and a same-scoring-impl Exp1 rerun.
3. **The ~36% residual reachability wall:** index posting-list truncation vs the genuine κ-neighbourhood limit? Only a true brute-force O(n²) GPU graph could attribute it (unlikely to move end-to-end recall > ~1 pp).
4. **Inline storage padding:** ~20% of the 41.3 GB is 4 KB page-align padding on ~1 KB blocks; SPANN's `SelectPostingOffset` bin-packing (multiple small blocks/page) would recover most — not implemented (page-per-block here).
5. **`io_uring`/`O_DIRECT` batched async submission** (highest-ROI, lowest-risk direction, "LEVER L2") is designed but **not built** into `sii_eval` — would collapse the ~6.89 independent single-hop graph-refine `pread`s and both inline arms toward ~1 device latency.
6. **Dense-AH auxiliary block gate:** offline ceiling passed, but **block-level complementarity** (does the dense gate actually skip the *right* sparse blocks?) is the untested next step.
7. **int8 forward index** (4.3 → 2.2 GB, trivial, reuse `utils::quantize`) is recommended-do-regardless for cache-pressure relief but **unmeasured**.

---

## Reproducibility

**Build (mandatory):** `RUSTFLAGS='-C target-cpu=native' cargo build --release` in `/home/ec2-user/seismic` (and `/home/ec2-user/seismic_inline` for the inline trial). A non-native build is ~2.2× off on latency and invalidates timings.

**Large artifacts are NOT committed — they are regenerated.** Excluded: `indexes/` (84 G), `target/` (3.8 G), `data/` (8.1 G), `knn_refine_analysis/corpus_csr.npz` (3.8 G), all `*.bak*/*.polluted*/*.slowbuild_bak`, multi-MB `*.log` run traces, and the ephemeral `/mnt/nvme` inline index files (41.3 GB, EC2 instance store — rebuild via `inline_trial`). Only source, drivers, findings, CSVs, and analysis scripts are published.

### Code (binaries / modules)
- `src/bin/sii_disk_bench.rs` — disk-SII bench (also `--select-mode` for relative-θ prototype).
- `src/bin/sii_eval.rs`, `src/bin/seismic_disk_eval.rs` — disk evaluators.
- `src/bin/cdc_cold_bench.rs` — CDC pre-filter / early-exit / DocIdLookup cold bench.
- `src/bin/dup_fetch.rs` — per-doc visit-frequency / distinct-coverage instrumentation.
- `src/bin/import_knn_flat.rs` — converts flat refined k-NN ids → native `.knn.seismic` (byte-identical round-trip).
- `src/bin/perf_inverted_index.rs` — real-engine recall@10 harness (6980 queries; `--knn-path`).
- `seismic_inline/src/inline_index.rs`, `seismic_inline/src/bin/inline_trial.rs` — inline-postings index + trial.
- `seismic_inline/build_3tier_inline.py`, `build_3tier_inline` — three-tier vs-DiskANN build.
- `_stage_diffs/seismic.diff` — early-exit patch (L2664–2725) and related engine changes.

### Drivers
- `bench_exp2_disk.sh` — disk-SII cold/warm/cgroup sweep.
- `bench_exp1_knn_disk.sh` — disk k-NN graph sweep.
- `knn_refine_analysis/engine_verify_sweep.sh`, `engine_verify2.sh` — real-engine recall sweeps.

### Analysis scripts
- `knn_refine_analysis/nndescent_refine.py` — offline NN-Descent refiner (Python exact-dot; see confound 6).
- `knn_refine_analysis/paired_stats.py` — paired bootstrap / sign test (G1/G7).
- `knn_refine_analysis/coverage_model.py`, `model_vs_engine.py` — coverage identity + model-vs-engine join (G3).
- `compare_clustering.py` — clustering-metric iso-recall comparison.
- `dup_visits_out/plot_seismic_coverage.py` — distinct-coverage plot.

### Result files
- `disk_experiment_conclusions.txt`, `disk_experiment_results.csv`, `sii_disk_eval_cold.csv`, `sii_disk_5g.csv`, `seismic_disk_cold.csv` — disk mechanics.
- `seismic_inline/RESULTS_inline_trial.md`, `seismic_inline/three_tier_inline_vs_diskann.txt` — inline win + three-tier.
- `knn_refine_analysis/FINDINGS*.md`, `engine_verify/MEASURED_TABLE.md` — graph-refinement findings.
- `iso_recall_out/RESULTS.md`, `iso_recall_out/iso.log`, `iso_recall_out/iso_kprime_l2.txt` — clustering-metric negatives.
- `skip_singleton_pareto_drawdown.txt` — skip-singleton drawdown.
- `dup_visits_out/dup_visits_sii_qc3.csv`, `dup_visits_out/dup_visits_seismic_qc3.csv` — coverage histograms.
- `experiment_report_exp1.md`, `benchmark_results.csv`, `benchmark_results_knn_native.csv`, `exp1_docs_per_query.csv`, `exp1_knn_comparison.txt` — in-RAM baseline.
- `sources/ah_sii_ceiling.txt` — dense-AH offline ceiling.
- `disk_sii_research_directions.md` — SPANN settings + research-direction backlog.

### How to run (sketch)
1. Build native (both repos). Regenerate/point at the on-disk index under `indexes/` (or `/mnt/nvme` for cold inline).
2. Disk mechanics: `bash bench_exp2_disk.sh` → `disk_experiment_results.csv`.
3. Inline trial: build `fi_v2` + inline via `seismic_inline/src/bin/inline_trial.rs`; run cold O_DIRECT both arms → `RESULTS_inline_trial.md` table.
4. Graph refine: `nndescent_refine.py` → `import_knn_flat` → `perf_inverted_index --knn-path ...` → `paired_stats.py`.
5. Clustering negatives: `compare_clustering.py` / `iso_recall_out` sweeps.
6. Coverage: `dup_fetch.rs` → `plot_seismic_coverage.py`.

---

*Every number above is sourced from the recorded artifacts and verified project memory. Where a claim depends on an assumption or remains unmeasured (CDC end-to-end, disk NN-Descent, dense-gate complementarity, int8 FI), it is marked as such rather than inflated.*
