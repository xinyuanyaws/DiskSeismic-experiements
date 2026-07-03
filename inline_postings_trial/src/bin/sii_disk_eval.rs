//! SII disk benchmark with batch-prefetch scoring (original strategy).
//!
//! Uses FixedOverheadIndex (RAM) + MmapForwardIndexV2 (interleaved, mmap'd).
//! Prefetch: single batch madvise upfront + hardware prefetch in scoring loop.
//! Scoring: manual dot_with_lookup (no evaluator overhead, matches original).

use clap::Parser;
use half::f16;
use itertools::Itertools;
use rustc_hash::FxHashSet;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

use seismic::inverted_index::{FixedOverheadIndex, MmapForwardIndexV2};
use vectorium::{
    Dataset, DotProduct, PlainSparseDataset, SparseVectorView,
    read_seismic_format,
};

type PlainDS = PlainSparseDataset<u16, f16, DotProduct>;

const VOCAB_SIZE: usize = 32768;

#[derive(Parser)]
#[clap(about = "SII disk benchmark — batch prefetch, manual lookup scoring")]
struct Args {
    /// Fixed overhead file (posting lists + config)
    #[clap(long)]
    fixed_overhead: String,

    /// Interleaved forward index v2 file (mmap'd)
    #[clap(long)]
    fi_v2: String,

    #[clap(short, long)]
    query_file: String,

    #[clap(long)]
    gt: String,

    #[clap(short, long, default_value_t = 10)]
    k: usize,

    #[clap(long, default_value_t = 10)]
    query_cut: usize,

    /// Comma-separated K' values to benchmark
    #[clap(long, default_value = "25,50,75,100")]
    kprime: String,

    /// Number of queries
    #[clap(long, default_value_t = 6980)]
    n_queries: usize,

    /// Warmup queries
    #[clap(long, default_value_t = 200)]
    warmup: usize,

    /// Output CSV path
    #[clap(long, default_value = "/tmp/sii_disk_eval_results.csv")]
    output_csv: String,

    /// Evict FI pages between each query (true cold-cache)
    #[clap(long, default_value_t = false)]
    cold: bool,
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

struct SiiDiskProfile {
    t_summary_ns: u64,
    t_select_ns: u64,
    t_collect_ns: u64,
    t_prefetch_ns: u64,
    t_score_ns: u64,
    unique_docs_scored: usize,
}

/// SII disk search with batch prefetch + hardware prefetch in loop.
/// Scoring uses manual lookup (same as original sii_disk_bench).
fn sii_search_disk_batch(
    index: &FixedOverheadIndex,
    fi: &MmapForwardIndexV2,
    query_components: &[u16],
    query_values: &[f32],
    lookup: &[f32; VOCAB_SIZE],
    k: usize,
    query_cut: usize,
    kprime: usize,
) -> (Vec<(u64, f32)>, SiiDiskProfile) {
    // Phase 1: Summary distances
    let query_view = SparseVectorView::new(query_components, query_values);
    let t1 = Instant::now();
    let term_vals: Vec<(u16, f32)> = query_components.iter()
        .zip(query_values.iter())
        .map(|(&c, &v)| (c, v))
        .k_largest_by(query_cut, |a, b| a.1.total_cmp(&b.1))
        .collect();

    let n_pls = index.n_posting_lists();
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
    let t_summary_ns = t1.elapsed().as_nanos() as u64;

    // Phase 2: Block selection
    let t2 = Instant::now();
    let limit = kprime.min(block_scores.len());
    if limit < block_scores.len() {
        block_scores.select_nth_unstable_by(limit, |a, b| b.0.total_cmp(&a.0));
        block_scores.truncate(limit);
    }
    let t_select_ns = t2.elapsed().as_nanos() as u64;

    // Phase 3: Range collection, dedup, sort by offset
    let t3 = Instant::now();
    let mut visited = FxHashSet::default();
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
    all_ranges.sort_unstable_by_key(|r| r.start);
    let t_collect_ns = t3.elapsed().as_nanos() as u64;

    // Phase 4: Single batch prefetch (all ranges, merged madvise)
    let tp = Instant::now();
    fi.prefetch_batch(&all_ranges);
    let t_prefetch_ns = tp.elapsed().as_nanos() as u64;

    // Phase 5: Score with hardware prefetch in loop, manual dot product
    let t4 = Instant::now();
    let mut heap: Vec<(f32, usize)> = Vec::with_capacity(k + 1);
    let mut threshold = f32::NEG_INFINITY;

    for (idx, range) in all_ranges.iter().enumerate() {
        // Hardware prefetch 16 docs ahead (no syscall)
        if idx + 16 < all_ranges.len() {
            let ahead = &all_ranges[idx + 16];
            let nnz_ahead = ahead.end - ahead.start;
            let byte_base_ahead = fi.data_byte_offset() + ahead.start * 4;
            let ptr = unsafe { fi.mmap_ptr().add(byte_base_ahead) };
            let prefetch_len = (nnz_ahead * 4).min(256);
            let mut off = 0;
            while off < prefetch_len {
                unsafe { std::arch::x86_64::_mm_prefetch::<1>(ptr.add(off) as *const i8); }
                off += 64;
            }
        }

        // Manual dot product (same as original sii_disk_bench)
        let vec = fi.get_view(range);
        let mut score = 0.0f32;
        for (&c, &v) in vec.components().iter().zip(vec.values().iter()) {
            let qv = unsafe { *lookup.get_unchecked(c as usize) };
            if qv != 0.0 {
                score += f16::to_f32(v) * qv;
            }
        }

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
    let t_score_ns = t4.elapsed().as_nanos() as u64;

    let unique_docs_scored = all_ranges.len();

    // Resolve doc IDs
    heap.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let results = heap.into_iter().map(|(s, ri)| {
        let doc_id = fi.id_from_range(&all_ranges[ri]);
        (doc_id, s)
    }).collect();

    let profile = SiiDiskProfile {
        t_summary_ns,
        t_select_ns,
        t_collect_ns,
        t_prefetch_ns,
        t_score_ns,
        unique_docs_scored,
    };
    (results, profile)
}

fn main() {
    let args = Args::parse();
    let kprime_values: Vec<usize> = args.kprime.split(',')
        .map(|s| s.trim().parse().unwrap()).collect();

    eprintln!("Loading fixed overhead: {}", args.fixed_overhead);
    let index = FixedOverheadIndex::load(&args.fixed_overhead).unwrap();
    eprintln!("  {} docs, {} PLs", index.len(), index.n_posting_lists());

    eprintln!("Opening mmap FI v2: {}", args.fi_v2);
    let mmap_fi = MmapForwardIndexV2::open(&args.fi_v2).unwrap();
    eprintln!(
        "  {} docs, {} nnz, {:.2} GB",
        mmap_fi.n_docs(), mmap_fi.total_nnz(), mmap_fi.file_size() as f64 / 1e9
    );

    eprintln!("Loading queries: {}", args.query_file);
    let queries: PlainDS = read_seismic_format(&args.query_file).unwrap();
    let n_queries = args.n_queries.min(queries.len());

    let gt = load_gt(&args.gt, args.k);
    eprintln!("GT: {} queries", gt.len());

    println!(
        "=== SII Disk Eval — Batch Prefetch (qc={}, k={}, n={}, cold={}) ===\n",
        args.query_cut, args.k, n_queries, args.cold
    );

    let mut csv_lines: Vec<String> = vec![
        "kprime,recall,avg_latency_us,p50_us,p95_us,score_us,prefetch_us,docs_per_q".to_string()
    ];

    let mut lookup = [0.0f32; VOCAB_SIZE];

    for &kp in &kprime_values {
        // Warmup
        for qi in 0..args.warmup.min(queries.len()) {
            let qv = queries.get(qi as u64);
            let qcomps: Vec<u16> = qv.components().to_vec();
            let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
            for (&c, &v) in qcomps.iter().zip(qvals.iter()) { lookup[c as usize] = v; }
            let _ = sii_search_disk_batch(&index, &mmap_fi, &qcomps, &qvals, &lookup, args.k, args.query_cut, kp);
            for &c in &qcomps { lookup[c as usize] = 0.0; }
        }

        let mut latencies = Vec::with_capacity(n_queries);
        let mut recall_sum = 0.0f64;
        let mut recall_count = 0usize;
        let mut sum_summary_ns = 0u64;
        let mut sum_select_ns = 0u64;
        let mut sum_collect_ns = 0u64;
        let mut sum_prefetch_ns = 0u64;
        let mut sum_score_ns = 0u64;
        let mut sum_docs = 0usize;

        for qi in 0..n_queries {
            let qv = queries.get(qi as u64);
            let qcomps: Vec<u16> = qv.components().to_vec();
            let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();

            // Build lookup
            for (&c, &v) in qcomps.iter().zip(qvals.iter()) { lookup[c as usize] = v; }

            if args.cold {
                mmap_fi.evict_all();
            }

            let t = Instant::now();
            let (results, profile) = sii_search_disk_batch(
                &index, &mmap_fi, &qcomps, &qvals, &lookup, args.k, args.query_cut, kp,
            );
            latencies.push(t.elapsed().as_micros());

            // Clear lookup
            for &c in &qcomps { lookup[c as usize] = 0.0; }

            sum_summary_ns += profile.t_summary_ns;
            sum_select_ns += profile.t_select_ns;
            sum_collect_ns += profile.t_collect_ns;
            sum_prefetch_ns += profile.t_prefetch_ns;
            sum_score_ns += profile.t_score_ns;
            sum_docs += profile.unique_docs_scored;

            if let Some(gt_set) = gt.get(&qi) {
                let res_set: HashSet<u64> = results.iter().map(|&(d, _)| d).collect();
                let hits = gt_set.iter().filter(|d| res_set.contains(d)).count();
                let denom = args.k.min(gt_set.len());
                if denom > 0 {
                    recall_sum += hits as f64 / denom as f64;
                    recall_count += 1;
                }
            }
        }

        latencies.sort();
        let recall = recall_sum / recall_count.max(1) as f64;
        let avg = latencies.iter().sum::<u128>() / n_queries as u128;
        let p50 = percentile(&latencies, 50);
        let p95 = percentile(&latencies, 95);
        let nq = n_queries as f64;
        let avg_summary_us = sum_summary_ns as f64 / nq / 1000.0;
        let avg_select_us = sum_select_ns as f64 / nq / 1000.0;
        let avg_collect_us = sum_collect_ns as f64 / nq / 1000.0;
        let avg_prefetch_us = sum_prefetch_ns as f64 / nq / 1000.0;
        let avg_score_us = sum_score_ns as f64 / nq / 1000.0;
        let avg_docs = sum_docs as f64 / nq;

        println!("┌─ K'={:<4} ─────────────────────────────────────────────────────────────────┐", kp);
        println!("│ Recall: {:.4}   Avg: {}μs   P50: {}μs   P95: {}μs{:>20}│",
            recall, avg, p50, p95, "");
        println!("│{:>76}│", "");
        println!("│ Timing (μs): summary={:.0}  select={:.0}  collect={:.0}  prefetch={:.0}  score={:.0}{:>4}│",
            avg_summary_us, avg_select_us, avg_collect_us, avg_prefetch_us, avg_score_us, "");
        println!("│ Docs scored: {:<63}│", format!("{:.0}", avg_docs));
        println!("└──────────────────────────────────────────────────────────────────────────────┘");
        println!();

        csv_lines.push(format!("{},{:.6},{},{},{},{:.0},{:.0},{:.0}",
            kp, recall, avg, p50, p95, avg_score_us, avg_prefetch_us, avg_docs));
    }

    std::fs::write(&args.output_csv, csv_lines.join("\n")).unwrap();
    eprintln!("\nResults saved to: {}", args.output_csv);
}
