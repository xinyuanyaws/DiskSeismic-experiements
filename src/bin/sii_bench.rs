//! SII (Summary Inverted Index) RAM benchmark.
//!
//! Implements the full SII search pipeline:
//!   1. Compute summary distances for top-query_cut PLs (same as SEISMIC)
//!   2. Global block ranking by summary-query dot product
//!   3. Visit top-K' blocks in descending score order
//!   4. Score docs in each block via lookup table
//!   5. Heap-factor early stop: when summary UB < hf * kth_score, stop
//!
//! Compares against SEISMIC baseline at multiple operating points.
//!
//! Usage:
//!   sii_bench -i index.seismic -q queries.bin --gt gt.tsv

use clap::Parser;
use half::f16;
use itertools::Itertools;
use rustc_hash::FxHashSet;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

use seismic::{InvertedIndexBase, QueryLookup};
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

    #[clap(short, long, default_value_t = 10)]
    k: usize,

    #[clap(long, default_value_t = 10)]
    query_cut: usize,

    /// Comma-separated K' values to benchmark
    #[clap(long, default_value = "10,15,20,25,30,40,50,75,100")]
    kprime: String,

    /// Comma-separated heap_factor values for SEISMIC sweep
    #[clap(long, default_value = "0.50,0.60,0.70,0.80,0.85,0.90,0.93,0.95,0.97,0.99")]
    seismic_hf: String,

    /// Number of queries
    #[clap(long, default_value_t = 6980)]
    n_queries: usize,

    /// Warmup queries
    #[clap(long, default_value_t = 200)]
    warmup: usize,

    /// SEISMIC early exit M
    #[clap(long, default_value_t = 15)]
    ee_m: usize,

    /// SEISMIC early exit alpha
    #[clap(long, default_value_t = 0.7)]
    ee_alpha: f32,
}

fn load_gt(path: &str, k: usize) -> HashMap<usize, HashSet<u64>> {
    use std::io::BufRead;
    let mut gt: HashMap<usize, Vec<(u64, usize)>> = HashMap::new();
    let file = std::fs::File::open(path).unwrap();
    for line in std::io::BufReader::new(file).lines() {
        let line = line.unwrap();
        let parts: Vec<&str> = line.trim().split('\t').collect();
        if parts.len() < 3 { continue; }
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
    if sorted.is_empty() { return 0; }
    sorted[sorted.len() * p / 100]
}

struct SiiStats {
    docs_scored: usize,
    blocks_visited: usize,
    blocks_total: usize,
    t_summary_ns: u64,
    t_sort_ns: u64,
    t_collect_ns: u64,
    t_score_ns: u64,
}

/// SII search: global block ranking + heap-factor early stop.
/// Returns (doc_id, score) pairs for top-k, plus stats.
fn sii_search(
    index: &InvertedIndex,
    query_components: &[u16],
    query_values: &[f32],
    k: usize,
    query_cut: usize,
    kprime: usize,
    heap_factor: f32,
    lookup: &mut [f32; VOCAB_SIZE],
) -> (Vec<(u64, f32)>, SiiStats) {
    // Build lookup table
    for (&c, &v) in query_components.iter().zip(query_values.iter()) {
        lookup[c as usize] = v;
    }

    let query_view = SparseVectorView::new(query_components, query_values);

    // Step 1: compute summary distances for top-query_cut PLs
    let term_vals: Vec<(u16, f32)> = query_components.iter()
        .zip(query_values.iter())
        .map(|(&c, &v)| (c, v))
        .k_largest_by(query_cut, |a, b| a.1.total_cmp(&b.1))
        .collect();

    let n_pls = index.n_posting_lists();

    let t0 = Instant::now();

    // Collect all (score, pl_idx, block_id)
    let mut block_scores: Vec<(f32, usize, usize)> = Vec::with_capacity(4096);
    for &(comp, _) in &term_vals {
        let pl_idx = comp as usize;
        if pl_idx >= n_pls { continue; }

        let dots = index.posting_list_distances(pl_idx, &query_view);
        for (block_id, dot) in dots.into_iter().enumerate() {
            if dot > 0.0 {
                block_scores.push((dot, pl_idx, block_id));
            }
        }
    }

    let t1 = Instant::now();
    let t_summary_ns = t1.duration_since(t0).as_nanos() as u64;

    let blocks_total = block_scores.len();

    // Step 2: partial sort — only need top kprime, not full sort
    let limit = kprime.min(block_scores.len());
    if limit < block_scores.len() {
        block_scores.select_nth_unstable_by(limit, |a, b| b.0.total_cmp(&a.0));
        block_scores.truncate(limit);
    }
    block_scores.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let t2 = Instant::now();
    let t_sort_ns = t2.duration_since(t1).as_nanos() as u64;

    // Step 3: collect all unique doc ranges, then score with prefetch pipeline.
    let fi = index.forward_index_ref();
    let mut visited = FxHashSet::default();
    let mut blocks_visited = 0usize;

    // Phase 1: collect all unique ranges from top blocks
    let mut all_ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(limit * 12);
    for i in 0..limit {
        let (_summary_ub, pl_idx, block_id) = block_scores[i];
        blocks_visited += 1;
        let ranges = index.block_doc_ranges(pl_idx, block_id);
        for range in ranges {
            if visited.insert(range.start) {
                all_ranges.push(range);
            }
        }
    }

    // Sort ranges by FI offset for sequential access (better cache/TLB locality)
    all_ranges.sort_unstable_by_key(|r| r.start);

    let t_collect = Instant::now();
    let t_collect_ns = t_collect.duration_since(t2).as_nanos() as u64;

    // Phase 2: score with prefetch pipeline — prefetch AHEAD docs while scoring current
    // Store (score, range_index) in heap to defer doc_id resolution (same as SEISMIC)
    const AHEAD: usize = 16;
    let mut heap: Vec<(f32, usize)> = Vec::with_capacity(k + 1); // (score, range_idx)
    let mut threshold = f32::NEG_INFINITY;

    // Issue initial prefetches
    for r in all_ranges.iter().take(AHEAD) {
        fi.prefetch_with_range(r.clone());
    }

    for (idx, range) in all_ranges.iter().enumerate() {
        // Prefetch AHEAD docs ahead of current scoring position
        if idx + AHEAD < all_ranges.len() {
            fi.prefetch_with_range(all_ranges[idx + AHEAD].clone());
        }

        // Score via lookup table (skip zero query components, same as SEISMIC)
        let vec = fi.get_with_range(range.clone());
        let mut score = 0.0f32;
        for (&c, &v) in vec.components().iter().zip(vec.values().iter()) {
            let qv = unsafe { *lookup.get_unchecked(c as usize) };
            if qv != 0.0 {
                score += f16::to_f32(v) * qv;
            }
        }

        // Min-heap maintenance (store range index, resolve doc_id only at end)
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

    let t3 = Instant::now();
    let t_score_ns = t3.duration_since(t_collect).as_nanos() as u64;

    let docs_scored = all_ranges.len();

    // Clear lookup
    for &c in query_components {
        lookup[c as usize] = 0.0;
    }

    // Resolve doc IDs only for final results (same as SEISMIC)
    heap.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let results = heap.into_iter().map(|(s, ri)| {
        let doc_id = index.doc_id_from_range(all_ranges[ri].clone());
        (doc_id, s)
    }).collect();
    (results, SiiStats { docs_scored, blocks_visited, blocks_total, t_summary_ns, t_sort_ns, t_collect_ns, t_score_ns })
}

fn compute_recall(results: &[(u64, f32)], gt: &HashSet<u64>, k: usize) -> f64 {
    let res_set: HashSet<u64> = results.iter().map(|&(d, _)| d).collect();
    let hits = gt.iter().filter(|d| res_set.contains(d)).count();
    let denom = k.min(gt.len());
    if denom > 0 { hits as f64 / denom as f64 } else { 0.0 }
}

/// Measure FI locality: average stride between consecutive doc ranges
/// within a block vs. across blocks from different PLs.
fn measure_fi_locality(index: &InvertedIndex) {
    let mut within_block_strides: Vec<usize> = Vec::new();
    let n_pls = index.n_posting_lists();

    // Sample 100 PLs, first 20 blocks each
    let step = (n_pls / 100).max(1);
    for pl_idx in (0..n_pls).step_by(step) {
        let csizes = index.cluster_sizes(pl_idx);
        for block_id in 0..csizes.len().min(20) {
            let ranges = index.block_doc_ranges(pl_idx, block_id);
            if ranges.len() < 2 { continue; }
            for w in ranges.windows(2) {
                let stride = if w[1].start > w[0].start {
                    w[1].start - w[0].start
                } else {
                    w[0].start - w[1].start
                };
                within_block_strides.push(stride);
            }
        }
    }

    within_block_strides.sort();
    let n = within_block_strides.len();
    if n == 0 { return; }
    let avg = within_block_strides.iter().sum::<usize>() as f64 / n as f64;
    let med = within_block_strides[n / 2];
    let p95 = within_block_strides[n * 95 / 100];

    // Each FI entry is (u16, f16) = 4 bytes. Average doc has ~126 entries = ~504 bytes.
    eprintln!("\n=== FI Locality: within-block consecutive doc stride ===");
    eprintln!("  avg={:.0} positions  median={} positions  p95={} positions  ({} pairs)",
        avg, med, p95, n);
    eprintln!("  In bytes (×4): avg={:.0}B  median={}B  p95={}B",
        avg * 4.0, med * 4, p95 * 4);
    eprintln!("  Avg doc size: ~504B. Page=4096B. L2 line=64B.");
    if med * 4 < 4096 {
        eprintln!("  → Median stride < 1 page: docs within a block ARE co-located!");
    } else {
        eprintln!("  → Median stride ≥ 1 page: docs within a block are NOT co-located.");
    }
}

/// Result from a SEISMIC sweep point.
struct SeismicPoint {
    hf: f32,
    recall: f64,
    avg_us: u128,
    p50_us: u128,
    p95_us: u128,
    docs_per_q: f64,
    blocks_entered_per_q: f64,
}

/// Result from an SII sweep point.
struct SiiPoint {
    kprime: usize,
    recall: f64,
    avg_us: u128,
    p50_us: u128,
    p95_us: u128,
    docs_per_q: f64,
    blocks_visited: f64,
    t_summary_us: f64,
    t_sort_us: f64,
    t_collect_us: f64,
    t_score_us: f64,
}

/// Simulate SEISMIC work (docs scored, blocks entered) at a given heap_factor.
fn simulate_seismic_work(
    index: &InvertedIndex,
    queries: &PlainDS,
    n_queries: usize,
    k: usize,
    query_cut: usize,
    heap_factor: f32,
    ee_m: usize,
    ee_alpha: f32,
) -> (f64, f64) {
    let mut sii_lookup_sim = [0.0f32; VOCAB_SIZE];
    let mut total_docs = 0usize;
    let mut total_blocks_entered = 0usize;

    let fi = index.forward_index_ref();
    let n_pls = index.n_posting_lists();

    for qi in 0..n_queries {
        let qv = queries.get(qi as u64);
        let qcomps: Vec<u16> = qv.components().to_vec();
        let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
        let query_view = SparseVectorView::new(&qcomps, &qvals);

        for (&c, &v) in qcomps.iter().zip(qvals.iter()) {
            sii_lookup_sim[c as usize] = v;
        }

        let term_vals: Vec<(u16, f32)> = qcomps.iter()
            .zip(qvals.iter())
            .map(|(&c, &v)| (c, v))
            .k_largest_by(query_cut, |a, b| a.1.total_cmp(&b.1))
            .collect();

        let mut visited_sim = FxHashSet::default();
        let mut heap_sim: Vec<(f32, u64)> = Vec::with_capacity(k + 1);
        let mut threshold_sim = f32::NEG_INFINITY;

        for (pl_order, &(comp, _)) in term_vals.iter().enumerate() {
            let pl_idx = comp as usize;
            if pl_idx >= n_pls { continue; }

            let dots = index.posting_list_distances(pl_idx, &query_view);
            let block_order: Vec<usize> = if pl_order == 0 {
                let mut indexed: Vec<(usize, f32)> = dots.iter().copied().enumerate().collect();
                indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                indexed.into_iter().map(|(i, _)| i).collect()
            } else {
                (0..dots.len()).collect()
            };

            for &block_id in &block_order {
                let dot = dots[block_id];
                if heap_sim.len() >= k && dot < heap_factor * threshold_sim {
                    continue;
                }

                total_blocks_entered += 1;
                let ranges = index.block_doc_ranges(pl_idx, block_id);
                let mut max_score_block = f32::NEG_INFINITY;
                let mut scored_in_block = 0usize;

                for range in ranges {
                    if !visited_sim.insert(range.start) { continue; }

                    let vec = fi.get_with_range(range.clone());
                    let mut score = 0.0f32;
                    for (&c, &v) in vec.components().iter().zip(vec.values().iter()) {
                        let qv = unsafe { *sii_lookup_sim.get_unchecked(c as usize) };
                        score += f16::to_f32(v) * qv;
                    }

                    if heap_sim.len() < k {
                        heap_sim.push((score, 0));
                        if heap_sim.len() == k {
                            heap_sim.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                            threshold_sim = heap_sim[0].0;
                        }
                    } else if score > threshold_sim {
                        heap_sim[0] = (score, 0);
                        heap_sim.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                        threshold_sim = heap_sim[0].0;
                    }

                    scored_in_block += 1;
                    if score > max_score_block { max_score_block = score; }

                    if scored_in_block >= ee_m
                        && heap_sim.len() >= k
                        && max_score_block < ee_alpha * threshold_sim {
                        break;
                    }
                }
            }
        }

        total_docs += visited_sim.len();

        for &c in &qcomps {
            sii_lookup_sim[c as usize] = 0.0;
        }
    }

    (total_docs as f64 / n_queries as f64, total_blocks_entered as f64 / n_queries as f64)
}

fn main() {
    let args = Args::parse();
    let kprime_values: Vec<usize> = args.kprime.split(',')
        .map(|s| s.trim().parse().unwrap()).collect();
    let seismic_hf_values: Vec<f32> = args.seismic_hf.split(',')
        .map(|s| s.trim().parse().unwrap()).collect();

    // Load
    eprintln!("Loading index: {}", args.index_file);
    let index: InvertedIndex = InvertedIndex::load_index(&args.index_file).unwrap();
    eprintln!("  {} docs, {} PLs", index.len(), index.n_posting_lists());

    eprintln!("Loading queries: {}", args.query_file);
    let queries: PlainDS = read_seismic_format(&args.query_file).unwrap();
    let n_queries = args.n_queries.min(queries.len());

    let gt = load_gt(&args.gt, args.k);

    // ── SEISMIC sweep across heap_factor values ─────────────────────
    eprintln!("\n=== SEISMIC sweep (query_cut={}, ee_m={}, ee_alpha={}) ===",
        args.query_cut, args.ee_m, args.ee_alpha);

    let mut lookup = QueryLookup::new();
    let mut seismic_points: Vec<SeismicPoint> = Vec::new();

    // Warmup once
    for qi in 0..args.warmup.min(queries.len()) {
        let qv = queries.get(qi as u64);
        let qcomps: Vec<u16> = qv.components().to_vec();
        let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
        let query_view = SparseVectorView::new(&qcomps, &qvals);
        let _ = index.search_ee_lookup(
            query_view, args.k, args.query_cut, 0.9,
            0, true, args.ee_m, args.ee_alpha, &mut lookup,
        );
    }

    println!("=== SEISMIC sweep (query_cut={}, ee_m={}, ee_alpha={}) ===",
        args.query_cut, args.ee_m, args.ee_alpha);
    println!("{:>6}  {:>8}  {:>8}  {:>8}  {:>8}  {:>8}  {:>8}",
        "hf", "recall", "avg_μs", "p50_μs", "p95_μs", "docs/q", "blk/q");
    println!("{}", "-".repeat(64));

    for &hf in &seismic_hf_values {
        let mut latencies = Vec::with_capacity(n_queries);
        let mut recall_sum = 0.0f64;
        let mut recall_count = 0usize;

        for qi in 0..n_queries {
            let qv = queries.get(qi as u64);
            let qcomps: Vec<u16> = qv.components().to_vec();
            let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
            let query_view = SparseVectorView::new(&qcomps, &qvals);

            let t = Instant::now();
            let results = index.search_ee_lookup(
                query_view, args.k, args.query_cut, hf,
                0, true, args.ee_m, args.ee_alpha, &mut lookup,
            );
            latencies.push(t.elapsed().as_micros());

            if let Some(gt_set) = gt.get(&qi) {
                let res_set: HashSet<u64> = results.iter().map(|r| r.vector).collect();
                let hits = gt_set.iter().filter(|d| res_set.contains(d)).count();
                let denom = args.k.min(gt_set.len());
                if denom > 0 {
                    recall_sum += hits as f64 / denom as f64;
                    recall_count += 1;
                }
            }
        }

        // Simulate work (docs scored, blocks entered) at this hf
        let (docs_per_q, blk_per_q) = simulate_seismic_work(
            &index, &queries, n_queries, args.k, args.query_cut,
            hf, args.ee_m, args.ee_alpha,
        );

        latencies.sort();
        let recall = recall_sum / recall_count.max(1) as f64;
        let avg = latencies.iter().sum::<u128>() / n_queries as u128;
        let p50 = percentile(&latencies, 50);
        let p95 = percentile(&latencies, 95);

        println!("{:>6.2}  {:>8.4}  {:>8}  {:>8}  {:>8}  {:>8.0}  {:>8.0}",
            hf, recall, avg, p50, p95, docs_per_q, blk_per_q);

        seismic_points.push(SeismicPoint {
            hf, recall, avg_us: avg, p50_us: p50, p95_us: p95,
            docs_per_q, blocks_entered_per_q: blk_per_q,
        });
    }

    // ── SII sweep at different K' (no heap-factor) ──────────────────
    println!("\n=== SII sweep (query_cut={}, hf=0) ===", args.query_cut);
    println!("{:>6}  {:>8}  {:>8}  {:>8}  {:>8}  {:>8}  {:>8}  {:>24}",
        "K'", "recall", "avg_μs", "p50_μs", "p95_μs", "docs/q", "blk_vis", "[sum/sort/coll/score]");
    println!("{}", "-".repeat(96));

    let mut sii_lookup = [0.0f32; VOCAB_SIZE];
    let mut sii_points: Vec<SiiPoint> = Vec::new();

    for &kp in &kprime_values {
        // Warmup
        for qi in 0..args.warmup.min(queries.len()) {
            let qv = queries.get(qi as u64);
            let qcomps: Vec<u16> = qv.components().to_vec();
            let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
            let _ = sii_search(
                &index, &qcomps, &qvals,
                args.k, args.query_cut, kp, 0.0,
                &mut sii_lookup,
            );
        }

        let mut latencies = Vec::with_capacity(n_queries);
        let mut recall_sum = 0.0f64;
        let mut recall_count = 0usize;
        let mut total_docs = 0usize;
        let mut total_blk_vis = 0usize;
        let mut sum_summary_ns = 0u64;
        let mut sum_sort_ns = 0u64;
        let mut sum_collect_ns = 0u64;
        let mut sum_score_ns = 0u64;

        for qi in 0..n_queries {
            let qv = queries.get(qi as u64);
            let qcomps: Vec<u16> = qv.components().to_vec();
            let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();

            let t = Instant::now();
            let (results, stats) = sii_search(
                &index, &qcomps, &qvals,
                args.k, args.query_cut, kp, 0.0,
                &mut sii_lookup,
            );
            latencies.push(t.elapsed().as_micros());
            total_docs += stats.docs_scored;
            total_blk_vis += stats.blocks_visited;
            sum_summary_ns += stats.t_summary_ns;
            sum_sort_ns += stats.t_sort_ns;
            sum_collect_ns += stats.t_collect_ns;
            sum_score_ns += stats.t_score_ns;

            if let Some(gt_set) = gt.get(&qi) {
                let recall = compute_recall(&results, gt_set, args.k);
                recall_sum += recall;
                recall_count += 1;
            }
        }

        latencies.sort();
        let recall = recall_sum / recall_count.max(1) as f64;
        let avg = latencies.iter().sum::<u128>() / n_queries as u128;
        let p50 = percentile(&latencies, 50);
        let p95 = percentile(&latencies, 95);
        let docs_per_q = total_docs as f64 / n_queries as f64;
        let blk_vis = total_blk_vis as f64 / n_queries as f64;
        let avg_summary_us = sum_summary_ns as f64 / n_queries as f64 / 1000.0;
        let avg_sort_us = sum_sort_ns as f64 / n_queries as f64 / 1000.0;
        let avg_collect_us = sum_collect_ns as f64 / n_queries as f64 / 1000.0;
        let avg_score_us = sum_score_ns as f64 / n_queries as f64 / 1000.0;

        println!("{:>6}  {:>8.4}  {:>8}  {:>8}  {:>8}  {:>8.0}  {:>8.0}  [{:.0}/{:.0}/{:.0}/{:.0}]",
            kp, recall, avg, p50, p95, docs_per_q, blk_vis,
            avg_summary_us, avg_sort_us, avg_collect_us, avg_score_us);

        sii_points.push(SiiPoint {
            kprime: kp, recall, avg_us: avg, p50_us: p50, p95_us: p95,
            docs_per_q, blocks_visited: blk_vis,
            t_summary_us: avg_summary_us, t_sort_us: avg_sort_us,
            t_collect_us: avg_collect_us, t_score_us: avg_score_us,
        });
    }

    // ── Iso-recall comparison table ─────────────────────────────────
    // For each SII point, find the closest SEISMIC point by recall.
    println!("\n=== Iso-recall comparison (SEISMIC vs SII) ===");
    println!("{:>8} | {:>8} {:>8} {:>8} | {:>6} {:>8} {:>8} | {:>7}  {:>7}",
        "recall", "S_avg_μs", "S_docs/q", "S_hf",
        "K'", "I_avg_μs", "I_docs/q",
        "lat_rat", "doc_rat");
    println!("{}", "-".repeat(96));

    // Sort SEISMIC points by recall
    let mut seismic_sorted = seismic_points.iter().collect::<Vec<_>>();
    seismic_sorted.sort_by(|a, b| a.recall.partial_cmp(&b.recall).unwrap());

    for sii in &sii_points {
        // Find closest SEISMIC point by recall
        let best = seismic_sorted.iter()
            .min_by(|a, b| {
                (a.recall - sii.recall).abs()
                    .partial_cmp(&(b.recall - sii.recall).abs())
                    .unwrap()
            });

        if let Some(s) = best {
            let lat_ratio = sii.avg_us as f64 / s.avg_us as f64;
            let doc_ratio = sii.docs_per_q / s.docs_per_q;
            println!("{:>8.4} | {:>8} {:>8.0} {:>8.2} | {:>6} {:>8} {:>8.0} | {:>7.2}x {:>7.2}x",
                (sii.recall + s.recall) / 2.0,
                s.avg_us, s.docs_per_q, s.hf,
                sii.kprime, sii.avg_us, sii.docs_per_q,
                lat_ratio, doc_ratio);
        }
    }
}
