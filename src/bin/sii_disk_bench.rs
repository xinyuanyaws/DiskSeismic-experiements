//! SII vs SEISMIC disk benchmark (cold-cache, mmap forward index).
//!
//! Both algorithms use the same summaries/posting lists (RAM-resident).
//! Forward index is mmap'd and evicted between queries for cold-start.
//!
//! SEISMIC: native PL-sequential, heap-factor pruning, NO early-exit, NO skip-singleton.
//! SII: global block ranking, top-K' selection, sorted FI access, batch prefetch.
//!
//! Usage:
//!   sii_disk_bench -i index.seismic -q queries.bin --gt gt.tsv --flat-fi-path /tmp/fi.flat

use clap::Parser;
use half::f16;
use itertools::Itertools;
use rustc_hash::FxHashSet;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

use seismic::inverted_index::MmapForwardIndex;
use seismic::InvertedIndexBase;
use vectorium::{
    Dataset, DotProduct, IndexSerializer, PlainSparseDataset, SparseVectorView,
    read_seismic_format,
};

type PlainDS = PlainSparseDataset<u16, f16, DotProduct>;
type InvertedIndex = InvertedIndexBase<PlainDS>;

const VOCAB_SIZE: usize = 32768;

#[derive(Parser)]
struct Args {
    #[clap(short, long)]
    index_file: String,

    #[clap(short, long)]
    query_file: String,

    #[clap(long)]
    gt: String,

    #[clap(long, default_value = "/tmp/forward_index.flat")]
    flat_fi_path: String,

    #[clap(short, long, default_value_t = 10)]
    k: usize,

    #[clap(long, default_value_t = 10)]
    query_cut: usize,

    /// SEISMIC heap factor
    #[clap(long, default_value_t = 0.9)]
    heap_factor: f32,

    /// SII K' values (comma-separated)
    #[clap(long, default_value = "25,30,50,75,100")]
    kprime: String,

    /// Number of queries to benchmark
    #[clap(long, default_value_t = 200)]
    n_bench: usize,

    /// Whether to evict FI cache between each query (true cold)
    #[clap(long, default_value_t = true)]
    cold: bool,

    /// Skip SEISMIC benchmark (run SII only)
    #[clap(long, default_value_t = false)]
    sii_only: bool,

    /// Skip SII benchmark (run SEISMIC only)
    #[clap(long, default_value_t = false)]
    seismic_only: bool,
}

fn load_gt(path: &str, k: usize) -> HashMap<usize, HashSet<u64>> {
    use std::io::BufRead;
    let mut gt: HashMap<usize, Vec<(u64, usize)>> = HashMap::new();
    let file = std::fs::File::open(path).unwrap();
    for line in std::io::BufReader::new(file).lines() {
        let line = line.unwrap();
        let parts: Vec<&str> = line.trim().split('\t').collect();
        if parts.len() < 3 {
            continue;
        }
        let qid: usize = parts[0].parse().unwrap();
        let doc_id: u64 = parts[1].parse().unwrap();
        let rank: usize = parts[2].parse().unwrap();
        gt.entry(qid).or_default().push((doc_id, rank));
    }
    gt.into_iter()
        .map(|(qid, mut docs)| {
            docs.sort_by_key(|(_, r)| *r);
            docs.truncate(k);
            (qid, docs.into_iter().map(|(d, _)| d).collect())
        })
        .collect()
}

fn percentile(sorted: &[u128], p: usize) -> u128 {
    if sorted.is_empty() {
        return 0;
    }
    sorted[sorted.len() * p / 100]
}

fn compute_recall(results: &[(u64, f32)], gt: &HashSet<u64>, k: usize) -> f64 {
    let res_set: HashSet<u64> = results.iter().map(|&(d, _)| d).collect();
    let hits = gt.iter().filter(|d| res_set.contains(d)).count();
    let denom = k.min(gt.len());
    if denom > 0 {
        hits as f64 / denom as f64
    } else {
        0.0
    }
}

// ── SEISMIC native disk search (no early-exit, no skip-singleton) ────────

struct SeismicDiskStats {
    docs_scored: usize,
    blocks_entered: usize,
    t_summary_ns: u64,
    t_prefetch_ns: u64,
    t_score_ns: u64,
}

/// SEISMIC native disk search: PL-sequential with heap-factor block pruning.
/// No early-exit within blocks. All docs in entered blocks are scored.
/// Uses batch madvise prefetch per block.
fn seismic_disk_search(
    index: &InvertedIndex,
    mmap_fi: &MmapForwardIndex,
    query_components: &[u16],
    query_values: &[f32],
    k: usize,
    query_cut: usize,
    heap_factor: f32,
) -> (Vec<(u64, f32)>, SeismicDiskStats) {
    let query_view = SparseVectorView::new(query_components, query_values);

    // Build lookup table
    let mut lookup = [0.0f32; VOCAB_SIZE];
    for (&c, &v) in query_components.iter().zip(query_values.iter()) {
        lookup[c as usize] = v;
    }

    // Select top-query_cut terms
    let term_vals: Vec<(u16, f32)> = query_components
        .iter()
        .zip(query_values.iter())
        .map(|(&c, &v)| (c, v))
        .k_largest_by(query_cut, |a, b| a.1.total_cmp(&b.1))
        .collect();

    let n_pls = index.n_posting_lists();
    let mut visited = FxHashSet::default();
    let mut heap: Vec<(f32, std::ops::Range<usize>)> = Vec::with_capacity(k + 1);
    let mut threshold = f32::NEG_INFINITY;

    let mut total_docs = 0usize;
    let mut total_blocks = 0usize;
    let mut t_summary_ns = 0u64;
    let mut t_prefetch_ns = 0u64;
    let mut t_score_ns = 0u64;

    for (pl_order, &(comp, _)) in term_vals.iter().enumerate() {
        let pl_idx = comp as usize;
        if pl_idx >= n_pls {
            continue;
        }

        // Summary distances
        let ts = Instant::now();
        let dots = index.posting_list_distances(pl_idx, &query_view);
        t_summary_ns += ts.elapsed().as_nanos() as u64;

        // First PL sorted by dot descending, rest sequential
        let block_order: Vec<(usize, f32)> = if pl_order == 0 {
            let mut indexed: Vec<(usize, f32)> = dots.iter().copied().enumerate().collect();
            indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            indexed
        } else {
            dots.into_iter().enumerate().collect()
        };

        for (block_id, dot) in block_order {
            // Heap-factor block pruning
            if heap.len() >= k && dot < heap_factor * threshold {
                continue;
            }

            total_blocks += 1;

            // Get all doc ranges in this block
            let ranges = index.block_doc_ranges(pl_idx, block_id);

            // Collect unvisited ranges
            let mut unvisited_ranges: Vec<std::ops::Range<usize>> = Vec::new();
            for range in &ranges {
                if !visited.contains(&range.start) {
                    unvisited_ranges.push(range.clone());
                }
            }

            if unvisited_ranges.is_empty() {
                continue;
            }

            // Sort by FI offset for sequential prefetch
            unvisited_ranges.sort_unstable_by_key(|r| r.start);

            // Batch prefetch all docs in block
            let tp = Instant::now();
            mmap_fi.prefetch_batch(&unvisited_ranges);
            t_prefetch_ns += tp.elapsed().as_nanos() as u64;

            // Score all docs in block (no early exit)
            let tsc = Instant::now();
            for range in ranges {
                if !visited.insert(range.start) {
                    continue;
                }
                total_docs += 1;

                let score = mmap_fi.dot_with_lookup(&range, &lookup);

                if heap.len() < k {
                    heap.push((score, range));
                    if heap.len() == k {
                        heap.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                        threshold = heap[0].0;
                    }
                } else if score > threshold {
                    heap[0] = (score, range);
                    heap.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    threshold = heap[0].0;
                }
            }
            t_score_ns += tsc.elapsed().as_nanos() as u64;
        }
    }

    // Resolve doc IDs
    heap.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let results = heap
        .into_iter()
        .map(|(s, r)| (index.doc_id_from_range(r), s))
        .collect();

    (
        results,
        SeismicDiskStats {
            docs_scored: total_docs,
            blocks_entered: total_blocks,
            t_summary_ns,
            t_prefetch_ns,
            t_score_ns,
        },
    )
}

// ── SII disk search ──────────────────────────────────────────────────────

struct SiiDiskStats {
    docs_scored: usize,
    blocks_visited: usize,
    t_summary_ns: u64,
    t_sort_ns: u64,
    t_collect_ns: u64,
    t_prefetch_ns: u64,
    t_score_ns: u64,
}

/// SII disk search: global block ranking → collect ranges → sort by FI offset
/// → batch prefetch → score sequentially.
fn sii_disk_search(
    index: &InvertedIndex,
    mmap_fi: &MmapForwardIndex,
    query_components: &[u16],
    query_values: &[f32],
    k: usize,
    query_cut: usize,
    kprime: usize,
) -> (Vec<(u64, f32)>, SiiDiskStats) {
    let query_view = SparseVectorView::new(query_components, query_values);

    // Build lookup table
    let mut lookup = [0.0f32; VOCAB_SIZE];
    for (&c, &v) in query_components.iter().zip(query_values.iter()) {
        lookup[c as usize] = v;
    }

    // Select top-query_cut terms
    let term_vals: Vec<(u16, f32)> = query_components
        .iter()
        .zip(query_values.iter())
        .map(|(&c, &v)| (c, v))
        .k_largest_by(query_cut, |a, b| a.1.total_cmp(&b.1))
        .collect();

    let n_pls = index.n_posting_lists();

    // Step 1: compute summary distances for all blocks across selected PLs
    let t0 = Instant::now();
    let mut block_scores: Vec<(f32, usize, usize)> = Vec::with_capacity(4096);
    for &(comp, _) in &term_vals {
        let pl_idx = comp as usize;
        if pl_idx >= n_pls {
            continue;
        }
        let dots = index.posting_list_distances(pl_idx, &query_view);
        for (block_id, dot) in dots.into_iter().enumerate() {
            if dot > 0.0 {
                block_scores.push((dot, pl_idx, block_id));
            }
        }
    }
    let t1 = Instant::now();
    let t_summary_ns = t1.duration_since(t0).as_nanos() as u64;

    // Step 2: partial sort for top-K'
    let limit = kprime.min(block_scores.len());
    if limit < block_scores.len() {
        block_scores.select_nth_unstable_by(limit, |a, b| b.0.total_cmp(&a.0));
        block_scores.truncate(limit);
    }
    let t2 = Instant::now();
    let t_sort_ns = t2.duration_since(t1).as_nanos() as u64;

    // Step 3: collect all unique doc ranges from top-K' blocks
    let mut visited = FxHashSet::default();
    let blocks_visited = limit;

    let mut all_ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(limit * 12);
    for i in 0..limit {
        let (_score, pl_idx, block_id) = block_scores[i];
        let ranges = index.block_doc_ranges(pl_idx, block_id);
        for range in ranges {
            if visited.insert(range.start) {
                all_ranges.push(range);
            }
        }
    }

    // Sort by FI offset for sequential I/O
    all_ranges.sort_unstable_by_key(|r| r.start);
    let t3 = Instant::now();
    let t_collect_ns = t3.duration_since(t2).as_nanos() as u64;

    // Step 4: batch prefetch all ranges
    let tp = Instant::now();
    mmap_fi.prefetch_batch(&all_ranges);
    let t_prefetch_ns = tp.elapsed().as_nanos() as u64;

    // Step 5: score all docs sequentially (already sorted by FI offset)
    let tsc = Instant::now();
    let mut heap: Vec<(f32, usize)> = Vec::with_capacity(k + 1);
    let mut threshold = f32::NEG_INFINITY;

    for (idx, range) in all_ranges.iter().enumerate() {
        let score = mmap_fi.dot_with_lookup(range, &lookup);

        if heap.len() < k {
            heap.push((score, idx));
            if heap.len() == k {
                heap.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                threshold = heap[0].0;
            }
        } else if score > threshold {
            heap[0] = (score, idx);
            heap.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            threshold = heap[0].0;
        }
    }
    let t_score_ns = tsc.elapsed().as_nanos() as u64;

    let docs_scored = all_ranges.len();

    // Resolve doc IDs for final results
    heap.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let results = heap
        .into_iter()
        .map(|(s, ri)| (index.doc_id_from_range(all_ranges[ri].clone()), s))
        .collect();

    (
        results,
        SiiDiskStats {
            docs_scored,
            blocks_visited,
            t_summary_ns,
            t_sort_ns,
            t_collect_ns,
            t_prefetch_ns,
            t_score_ns,
        },
    )
}

fn main() {
    let args = Args::parse();
    let kprime_values: Vec<usize> = args
        .kprime
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();

    // Load index (RAM-resident: posting lists + summaries)
    eprintln!("Loading index: {}", args.index_file);
    let index: InvertedIndex = InvertedIndex::load_index(&args.index_file).unwrap();
    eprintln!("  {} docs, {} PLs", index.len(), index.n_posting_lists());

    // Open mmap forward index
    if !std::path::Path::new(&args.flat_fi_path).exists() {
        eprintln!("Creating flat forward index at {}...", args.flat_fi_path);
        index.dump_forward_index(&args.flat_fi_path).unwrap();
    }
    let mmap_fi = MmapForwardIndex::open(&args.flat_fi_path).unwrap();
    let fi_bytes = std::fs::metadata(&args.flat_fi_path).unwrap().len();
    eprintln!("  FI: {:.2} GB (mmap)", fi_bytes as f64 / 1e9);

    // Load queries
    eprintln!("Loading queries: {}", args.query_file);
    let queries: PlainDS = read_seismic_format(&args.query_file).unwrap();
    let n_bench = args.n_bench.min(queries.len());

    let gt = load_gt(&args.gt, args.k);

    // Helper: prepare query
    let get_query = |qi: usize| -> (Vec<u16>, Vec<f32>) {
        let qv = queries.get(qi as u64);
        let qcomps: Vec<u16> = qv.components().to_vec();
        let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
        (qcomps, qvals)
    };

    // ── SEISMIC disk benchmark ──────────────────────────────────────
    if !args.sii_only {
        println!(
            "=== SEISMIC disk (native, no EE, hf={}, query_cut={}, cold={}) ===",
            args.heap_factor, args.query_cut, args.cold
        );

        let mut latencies = Vec::with_capacity(n_bench);
        let mut recall_sum = 0.0f64;
        let mut recall_count = 0usize;
        let mut total_docs = 0usize;
        let mut total_blocks = 0usize;
        let mut sum_summary_ns = 0u64;
        let mut sum_prefetch_ns = 0u64;
        let mut sum_score_ns = 0u64;

        for qi in 0..n_bench {
            if args.cold {
                mmap_fi.evict_all();
            }

            let (qcomps, qvals) = get_query(qi);

            let t = Instant::now();
            let (results, stats) = seismic_disk_search(
                &index,
                &mmap_fi,
                &qcomps,
                &qvals,
                args.k,
                args.query_cut,
                args.heap_factor,
            );
            latencies.push(t.elapsed().as_micros());

            total_docs += stats.docs_scored;
            total_blocks += stats.blocks_entered;
            sum_summary_ns += stats.t_summary_ns;
            sum_prefetch_ns += stats.t_prefetch_ns;
            sum_score_ns += stats.t_score_ns;

            if let Some(gt_set) = gt.get(&qi) {
                recall_sum += compute_recall(&results, gt_set, args.k);
                recall_count += 1;
            }

            if (qi + 1) % 50 == 0 {
                eprintln!("  SEISMIC: {}/{} queries done", qi + 1, n_bench);
            }
        }

        latencies.sort();
        let recall = recall_sum / recall_count.max(1) as f64;
        let avg = latencies.iter().sum::<u128>() / n_bench as u128;
        let p50 = percentile(&latencies, 50);
        let p95 = percentile(&latencies, 95);
        let docs_per_q = total_docs as f64 / n_bench as f64;
        let blocks_per_q = total_blocks as f64 / n_bench as f64;
        let avg_summary_us = sum_summary_ns as f64 / n_bench as f64 / 1000.0;
        let avg_prefetch_us = sum_prefetch_ns as f64 / n_bench as f64 / 1000.0;
        let avg_score_us = sum_score_ns as f64 / n_bench as f64 / 1000.0;

        println!(
            "  recall={:.4}  avg={} μs  p50={} μs  p95={} μs",
            recall, avg, p50, p95
        );
        println!(
            "  docs/q={:.0}  blocks/q={:.0}",
            docs_per_q, blocks_per_q
        );
        println!(
            "  breakdown: summary={:.0}μs  prefetch={:.0}μs  score={:.0}μs",
            avg_summary_us, avg_prefetch_us, avg_score_us
        );
    }

    // ── SII disk benchmark ──────────────────────────────────────────
    if !args.seismic_only {
        println!(
            "\n=== SII disk (query_cut={}, cold={}) ===",
            args.query_cut, args.cold
        );
        println!(
            "{:>6}  {:>8}  {:>8}  {:>8}  {:>8}  {:>8}  {:>8}  {:>28}",
            "K'",
            "recall",
            "avg_μs",
            "p50_μs",
            "p95_μs",
            "docs/q",
            "blk_vis",
            "[sum/sort/coll/pf/score]"
        );
        println!("{}", "-".repeat(100));

        for &kp in &kprime_values {
            let mut latencies = Vec::with_capacity(n_bench);
            let mut recall_sum = 0.0f64;
            let mut recall_count = 0usize;
            let mut total_docs = 0usize;
            let mut total_blk_vis = 0usize;
            let mut sum_summary_ns = 0u64;
            let mut sum_sort_ns = 0u64;
            let mut sum_collect_ns = 0u64;
            let mut sum_prefetch_ns = 0u64;
            let mut sum_score_ns = 0u64;

            for qi in 0..n_bench {
                if args.cold {
                    mmap_fi.evict_all();
                }

                let (qcomps, qvals) = get_query(qi);

                let t = Instant::now();
                let (results, stats) = sii_disk_search(
                    &index, &mmap_fi, &qcomps, &qvals, args.k, args.query_cut, kp,
                );
                latencies.push(t.elapsed().as_micros());

                total_docs += stats.docs_scored;
                total_blk_vis += stats.blocks_visited;
                sum_summary_ns += stats.t_summary_ns;
                sum_sort_ns += stats.t_sort_ns;
                sum_collect_ns += stats.t_collect_ns;
                sum_prefetch_ns += stats.t_prefetch_ns;
                sum_score_ns += stats.t_score_ns;

                if let Some(gt_set) = gt.get(&qi) {
                    recall_sum += compute_recall(&results, gt_set, args.k);
                    recall_count += 1;
                }
            }

            latencies.sort();
            let recall = recall_sum / recall_count.max(1) as f64;
            let avg = latencies.iter().sum::<u128>() / n_bench as u128;
            let p50 = percentile(&latencies, 50);
            let p95 = percentile(&latencies, 95);
            let docs_per_q = total_docs as f64 / n_bench as f64;
            let blk_vis = total_blk_vis as f64 / n_bench as f64;
            let avg_summary_us = sum_summary_ns as f64 / n_bench as f64 / 1000.0;
            let avg_sort_us = sum_sort_ns as f64 / n_bench as f64 / 1000.0;
            let avg_collect_us = sum_collect_ns as f64 / n_bench as f64 / 1000.0;
            let avg_prefetch_us = sum_prefetch_ns as f64 / n_bench as f64 / 1000.0;
            let avg_score_us = sum_score_ns as f64 / n_bench as f64 / 1000.0;

            println!(
                "{:>6}  {:>8.4}  {:>8}  {:>8}  {:>8}  {:>8.0}  {:>8.0}  [{:.0}/{:.0}/{:.0}/{:.0}/{:.0}]",
                kp, recall, avg, p50, p95, docs_per_q, blk_vis,
                avg_summary_us, avg_sort_us, avg_collect_us, avg_prefetch_us, avg_score_us
            );

            if (kp == kprime_values[kprime_values.len() - 1]) || true {
                eprintln!("  SII K'={}: done ({} queries)", kp, n_bench);
            }
        }
    }
}
