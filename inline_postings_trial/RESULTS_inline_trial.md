# SPANN-style INLINE posting lists vs scattered shared-FI — cold-O_DIRECT latency trial (CORRECTED)

Disk-SII (SEISMIC inverted index) on MS MARCO v1 SPLADE (8,841,823 docs, 30,511 PLs, 3,985,491 blocks).
Isolated build /home/ec2-user/seismic_inline (original repo untouched). All files on LOCAL NVMe /mnt/nvme
(/dev/nvme1n1, EC2 instance store, ~90µs/4KB O_DIRECT) — NOT EBS root (712µs) nor /tmp (tmpfs=RAM).
qc=5, k=10, 200 queries, single thread, cold O_DIRECT both arms. All 800 query×config runs passed the
correctness gate = **identical top-10 doc-id SET** (HashSet equality, not ordered/bit-level; scores are
deterministic so ordering also matches, but the gate asserts set membership).

INDEPENDENTLY REPRODUCED: an adversarial-verification agent re-ran both arms from scratch and matched
these figures (12.30× / 10.71× at K'=25/100, recall to 4 digits) — the numbers are not a one-off.

## THE CONFOUND WE FIXED (adversarial design review caught it; both lenses + synthesis)
Two layout axes were entangled in the naive comparison:
- Axis A (UNDER TEST): doc placement — doc-id-order scattered vs block-contiguous inline.
- Axis B (CONFOUND): within-doc storage — split comp/val regions (V1: all comps, then all vals ~2GB
  apart → 2 reads/doc) vs interleaved (V2: comp+val contiguous per doc → 1 read/doc).
The original scattered baseline used split-V1, so ~HALF the naive "32× fewer reads" was the free
split→interleaved fix (Axis B, measured exactly 2.00× of reads), NOT inlining. The HEADLINE below uses
the interleaved-V2 scattered baseline so the win is attributable to inlining (Axis A) alone. V1 shown
as a diagnostic row.

## HEADLINE RESULT (cold, single-thread, /mnt/nvme): interleaved-V2 scattered vs inline
| K' | recall@10 | V2-scat µs | inline µs | **speedup** | reads/q V2→inl | pages/q V2→inl | dup D | (V1-scat µs, confounded) |
|----|-----------|-----------|-----------|-------------|----------------|----------------|-------|--------------------------|
| 25 | 0.9225 | 35,126 | 2,858 | **12.3×** | 396→25 (15.8×) | 496→96 (5.15×) | 1.13× | 70,001 (24.5×) |
| 50 | 0.9550 | 64,216 | 5,581 | **11.5×** | 729→50 (14.6×) | 915→180 (5.08×) | 1.13× | 128,495 (23.0×) |
| 75 | 0.9680 | 91,432 | 8,302 | **11.0×** | 1035→75 (13.8×) | 1302→259 (5.02×) | 1.12× | 183,803 (22.1×) |
|100 | 0.9695 | 118,527 | 11,069 | **10.7×** | 1334→100 (13.3×) | 1682→337 (5.00×) | 1.12× | 239,328 (21.6×) |

## THE TRADEOFF IN ONE LINE
Inline postings buy a **~11–12× cold-disk latency reduction** at iso-recall (identical top-10) by paying
**~9.6× storage** (4.3 GB shared FI → 41.3 GB inline) + a 96 MB resident block directory. It is a
storage-for-latency trade, cold-disk-only, and only meaningful vs an already-well-built (interleaved) FI.

## FINDINGS
1. **~11–12× cold-latency speedup at iso-recall, identical top-10 doc-id set** — vs a FAIR interleaved-V2
   scattered baseline. (The naive vs-split-V1 number was ~22–24×; the ~2× inflation was Axis B, a
   free FI-layout fix unrelated to inlining. Reporting the V2 headline is the honest result.)
2. **Latency tracks the READ-COUNT reduction (~13–16×), NOT the page/byte reduction (~5×).** On NVMe
   (~90µs/random read) each read pays ~full latency regardless of size; inline's reads are contiguous
   multi-page. Both arms I/O-bound (V2-scat 35ms ≈ 396 reads × 90µs).
3. **Axis B is exactly 2.00× of scattered reads** at every K' — split-V1 touches two regions/doc,
   V2 one. Verified, stable. This is the part that is NOT inlining.
4. **Dedup asymmetry small & honest**: inline re-reads cross-block duplicate docs, D=1.12–1.13×
   (~12–13% re-reads; blocks tiny ~16–30 docs). Charged into pages, so the ~5× page win is conservative.
5. **Storage = 41.3 GB inline** vs 4.3 GB shared FI (~9.6×; higher than 31GB nnz-estimate due to 4KB
   page-align padding on ~1KB avg blocks — a real inline cost, ~20% of the file). SPANN's SelectPostingOffset
   bin-packing (multiple small blocks per page) would recover most of it; not implemented (page-per-block here).

## CAVEATS
- COLD-disk only; warm-RAM SII gains ~nothing (FI scatter ~0.3µs/doc). This is the disk-SII regime.
- The interleaved-V2 FI is itself a cheap improvement to plain SII (no inlining) — worth ~2× reads on its
  own. Inline's marginal win OVER a well-built V2 scattered FI is the ~11× reported here.
- p50≈mean (tight cold distribution). Instance store ephemeral — rebuild fi_v2/inline via inline_trial.
- SINGLE-THREAD SYNCHRONOUS regime. Batched/async I/O (io_uring, high queue depth) would raise device
  concurrency and COMPRESS both arms' latency — the ~11× gap is the QD1 figure and would shrink under
  deep queues (concurrency is an orthogonal axis this trial does not test). The read-COUNT reduction
  (~13–16×) is the concurrency-independent architectural metric.

## FILES (all /home/ec2-user/seismic_inline; original repo untouched)
- src/inline_index.rs — inline builder + O_DIRECT inline reader + V1 & V2 scattered O_DIRECT readers
- src/bin/inline_trial.rs — build / build-v2 / bench (dual correctness-gated A/B)
- /mnt/nvme/idx/{inline_postings.bin 41.3GB (+.dir), fi.flat V1 4.3GB, fi_v2.flat interleaved 4.3GB} — EPHEMERAL
- /mnt/nvme/idx/bench_v2.log — corrected sweep; bench.log — original (V1-only) sweep
