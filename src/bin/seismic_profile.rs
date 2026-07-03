//! SEISMIC profiling benchmark with per-phase timing.
//! Reimplements SEISMIC's search logic using the same building blocks and scoring
//! as search_ee_lookup (manual lookup, same as SII), with timing between phases.

use clap::Parser;
use half::f16;
use itertools::Itertools;
use rustc_hash::FxHashSet;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

use seismic::InvertedIndexBase;
use vectorium::{
    Dataset, DotProduct, IndexSerializer, PlainSparseDataset, SparseVectorView,
    read_seismic_format,
};

type PlainDS = PlainSparseDataset<u16, f16, DotProduct>;
type InvertedIndex = InvertedIndexBase<PlainDS>;

const VOCAB_SIZE: usize = 32768;

#[derive(Parser, Debug)]
#[clap(about = "SEISMIC profiling benchmark — per-phase timing with manual lookup scoring")]
struct Args {
    #[clap(short, long)]
    index_file: String,

    #[clap(short, long)]
    query_file: String,

    #[clap(long)]
    gt: String,

    #[clap(long, default_value_t = 6980)]
    n_queries: usize,

    #[clap(short, long, default_value_t = 10)]
    k: usize,

    #[clap(long, default_value_t = 10)]
    query_cut: usize,

    #[clap(long, default_value_t = 0.9)]
    heap_factor: f32,

    /// Early exit M (docs to score before checking exit condition)
    #[clap(long, default_value_t = 15)]
    ee_m: usize,

    /// Early exit alpha threshold
    #[clap(long, default_value_t = 0.7)]
    ee_alpha: f32,

    /// Number of warmup queries
    #[clap(long, default_value_t = 200)]
    warmup: usize,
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

struct SeismicProfile {
    t_lookup_ns: u64,
    t_summary_and_score_ns: u64,
    summaries_computed: usize,
    blocks_pruned: usize,
    blocks_entered: usize,
    raw_docs_in_entered: usize,
    docs_scored: usize,
    docs_skipped_by_ee: usize,
}

/// SEISMIC search reimplemented with profiling.
/// Uses manual lookup scoring (same as search_ee_lookup / SII).
/// Phases:
///   1. Build lookup table
///   2. Per-PL: summary + prune + score (interleaved, timed as one block)
fn seismic_search_profiled(
    index: &InvertedIndex,
    query_components: &[u16],
    query_values: &[f32],
    k: usize,
    query_cut: usize,
    heap_factor: f32,
    ee_m: usize,
    ee_alpha: f32,
    lookup: &mut [f32; VOCAB_SIZE],
) -> (Vec<(u64, f32)>, SeismicProfile) {
    // Phase 1: Build lookup table
    let t0 = Instant::now();
    for (&c, &v) in query_components.iter().zip(query_values.iter()) {
        lookup[c as usize] = v;
    }
    let t_lookup_ns = t0.elapsed().as_nanos() as u64;

    let query_view = SparseVectorView::new(query_components, query_values);
    let fi = index.forward_index_ref();
    let n_pls = index.n_posting_lists();

    // Phase 2: Per-PL traversal (summary + prune + score interleaved)
    let t1 = Instant::now();

    let term_vals: Vec<(u16, f32)> = query_components.iter()
        .zip(query_values.iter())
        .map(|(&c, &v)| (c, v))
        .k_largest_by(query_cut, |a, b| a.1.total_cmp(&b.1))
        .collect();

    let mut visited = FxHashSet::default();
    let mut heap: Vec<(f32, std::ops::Range<usize>)> = Vec::with_capacity(k + 1);
    let mut threshold = f32::NEG_INFINITY;
    let mut total_docs = 0usize;
    let mut total_blocks = 0usize;
    let mut summaries_computed = 0usize;
    let mut blocks_pruned = 0usize;
    let mut raw_docs_in_entered = 0usize;
    let mut docs_skipped_by_ee = 0usize;

    for (pl_order, &(comp, _)) in term_vals.iter().enumerate() {
        let pl_idx = comp as usize;
        if pl_idx >= n_pls { continue; }

        let dots = index.posting_list_distances(pl_idx, &query_view);
        summaries_computed += dots.len();

        // First PL sorted by dot descending, rest sequential
        let block_order: Vec<usize> = if pl_order == 0 {
            let mut indexed: Vec<(usize, f32)> = dots.iter().copied().enumerate().collect();
            indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            indexed.into_iter().map(|(i, _)| i).collect()
        } else {
            (0..dots.len()).collect()
        };

        for &block_id in &block_order {
            let dot = dots[block_id];
            // Heap-factor pruning
            if heap.len() >= k && dot < heap_factor * threshold {
                blocks_pruned += 1;
                continue;
            }

            total_blocks += 1;
            let ranges = index.block_doc_ranges(pl_idx, block_id);
            raw_docs_in_entered += ranges.len();

            // Prefetch all docs in block
            for range in &ranges {
                if !visited.contains(&range.start) {
                    fi.prefetch_with_range(range.clone());
                }
            }

            // Score docs with early exit
            let mut max_score_block = f32::NEG_INFINITY;
            let mut scored_in_block = 0usize;
            let block_size = ranges.len();
            let mut early_exited = false;

            for range in ranges {
                if !visited.insert(range.start) { continue; }

                let vec = fi.get_with_range(range.clone());
                let mut score = 0.0f32;
                for (&c, &v) in vec.components().iter().zip(vec.values().iter()) {
                    let qv = unsafe { *lookup.get_unchecked(c as usize) };
                    if qv != 0.0 {
                        score += f16::to_f32(v) * qv;
                    }
                }

                total_docs += 1;
                scored_in_block += 1;
                if score > max_score_block { max_score_block = score; }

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

                // Early exit
                if scored_in_block >= ee_m
                    && heap.len() >= k
                    && max_score_block < ee_alpha * threshold
                {
                    early_exited = true;
                    break;
                }
            }
            if early_exited {
                docs_skipped_by_ee += block_size - scored_in_block;
            }
        }
    }
    let t_summary_and_score_ns = t1.elapsed().as_nanos() as u64;

    // Cleanup lookup
    for &c in query_components {
        lookup[c as usize] = 0.0;
    }

    // Resolve doc IDs
    heap.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let results = heap.into_iter().map(|(s, range)| {
        let doc_id = index.doc_id_from_range(range);
        (doc_id, s)
    }).collect();

    let profile = SeismicProfile {
        t_lookup_ns,
        t_summary_and_score_ns,
        summaries_computed,
        blocks_pruned,
        blocks_entered: total_blocks,
        raw_docs_in_entered,
        docs_scored: total_docs,
        docs_skipped_by_ee,
    };
    (results, profile)
}

fn main() {
    let args = Args::parse();

    eprintln!("Loading index: {}", args.index_file);
    let index: InvertedIndex = InvertedIndex::load_index(&args.index_file)
        .unwrap_or_else(|err| panic!("Failed to load index: {err:?}"));
    eprintln!("  {} docs, {} PLs", index.len(), index.n_posting_lists());

    eprintln!("Loading queries: {}", args.query_file);
    let queries: PlainDS = read_seismic_format(&args.query_file).unwrap();
    let n_queries = std::cmp::min(args.n_queries, queries.len());

    let gt = load_gt(&args.gt, args.k);
    eprintln!("GT: {} queries", gt.len());

    let mut lookup = [0.0f32; VOCAB_SIZE];

    // Warmup
    for qi in 0..args.warmup.min(queries.len()) {
        let qv = queries.get(qi as u64);
        let qcomps: Vec<u16> = qv.components().to_vec();
        let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
        let _ = seismic_search_profiled(
            &index, &qcomps, &qvals, args.k, args.query_cut,
            args.heap_factor, args.ee_m, args.ee_alpha, &mut lookup,
        );
    }

    // Benchmark
    let mut latencies = Vec::with_capacity(n_queries);
    let mut recall_sum = 0.0f64;
    let mut recall_count = 0usize;
    let mut sum_lookup_ns = 0u64;
    let mut sum_search_ns = 0u64;
    let mut sum_summaries = 0usize;
    let mut sum_pruned = 0usize;
    let mut sum_blocks = 0usize;
    let mut sum_raw_docs = 0usize;
    let mut sum_docs = 0usize;
    let mut sum_ee_skipped = 0usize;

    for qi in 0..n_queries {
        let qv = queries.get(qi as u64);
        let qcomps: Vec<u16> = qv.components().to_vec();
        let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();

        let t = Instant::now();
        let (results, profile) = seismic_search_profiled(
            &index, &qcomps, &qvals, args.k, args.query_cut,
            args.heap_factor, args.ee_m, args.ee_alpha, &mut lookup,
        );
        latencies.push(t.elapsed().as_micros());

        sum_lookup_ns += profile.t_lookup_ns;
        sum_search_ns += profile.t_summary_and_score_ns;
        sum_summaries += profile.summaries_computed;
        sum_pruned += profile.blocks_pruned;
        sum_blocks += profile.blocks_entered;
        sum_raw_docs += profile.raw_docs_in_entered;
        sum_docs += profile.docs_scored;
        sum_ee_skipped += profile.docs_skipped_by_ee;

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
    let p50 = latencies[n_queries / 2];
    let p95 = latencies[n_queries * 95 / 100];
    let nq = n_queries as f64;

    println!("┌─ qc={} hf={:.2} ────────────────────────────────────────────────────────────┐", args.query_cut, args.heap_factor);
    println!("│ Recall: {:.4}   Avg: {}μs   P50: {}μs   P95: {}μs{:>20}│",
        recall, avg, p50, p95, "");
    println!("│{:>76}│", "");
    println!("│ Profiling metrics:{:>58}│", "");
    println!("│   summaries computed: {:<54}│", format!("{:.0}", sum_summaries as f64 / nq));
    println!("│   blocks pruned: {:<59}│", format!("{:.0}", sum_pruned as f64 / nq));
    println!("│   blocks entered: {:<58}│", format!("{:.0}", sum_blocks as f64 / nq));
    println!("│   raw docs in entered blocks: {:<46}│", format!("{:.0}", sum_raw_docs as f64 / nq));
    println!("│   docs scored (after dedup+EE): {:<44}│", format!("{:.0}", sum_docs as f64 / nq));
    println!("│   early exit savings: {:<54}│", format!("{:.0} docs skipped", sum_ee_skipped as f64 / nq));
    println!("└──────────────────────────────────────────────────────────────────────────────┘");
}
