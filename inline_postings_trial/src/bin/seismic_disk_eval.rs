//! SEISMIC disk benchmark using FixedOverheadIndex + MmapForwardIndexV2.
//! PL-sequential traversal with heap-factor block pruning.
//! Per-block batch prefetch in cold mode, evaluator (FMA) scoring.

use clap::Parser;
use half::f16;
use itertools::Itertools;
use rustc_hash::FxHashSet;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

use seismic::inverted_index::{FixedOverheadIndex, MmapForwardIndexV2};
use vectorium::{
    Dataset, Distance, DotProduct, PlainSparseDataset, PlainSparseQuantizer,
    SparseVectorView, QueryEvaluator, VectorEncoder, read_seismic_format,
};

type PlainDS = PlainSparseDataset<u16, f16, DotProduct>;

#[derive(Parser)]
#[clap(about = "SEISMIC disk benchmark — evaluator scoring, per-block batch prefetch")]
struct Args {
    #[clap(long)]
    fixed_overhead: String,

    #[clap(long)]
    fi_v2: String,

    #[clap(short, long)]
    query_file: String,

    #[clap(long)]
    gt: String,

    #[clap(short, long, default_value_t = 10)]
    k: usize,

    #[clap(long, default_value_t = 5)]
    query_cut: usize,

    #[clap(long, default_value_t = 0.9)]
    heap_factor: f32,

    #[clap(long, default_value_t = 500)]
    n_queries: usize,

    #[clap(long, default_value_t = 0)]
    warmup: usize,

    #[clap(long, default_value_t = false)]
    cold: bool,

    /// Sort the first posting list's blocks best-first (first_sorted in the
    /// library search). Default true preserves the disk binary's prior
    /// behavior; --first-sorted false runs natural block order.
    #[clap(long, action = clap::ArgAction::Set, default_value_t = true)]
    first_sorted: bool,

    /// Early-exit: number of docs to probe per block before the EE check.
    #[clap(long, default_value_t = 15)]
    ee_m: usize,

    /// Early-exit alpha: after probing ee_m docs, if the block's best score is
    /// below ee_alpha * threshold, cancel the block's remaining I/O + scoring.
    /// 0.0 disables EE (original behavior).
    #[clap(long, default_value_t = 0.0)]
    ee_alpha: f32,

    #[clap(long, default_value = "/tmp/seismic_disk_eval.csv")]
    output_csv: String,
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

struct SeismicDiskStats {
    docs_scored: usize,
    blocks_entered: usize,
    ee_cancelled_docs: usize,
    ee_triggered_blocks: usize,
    t_summary_ns: u64,
    t_prefetch_ns: u64,
    t_score_ns: u64,
}

#[allow(clippy::too_many_arguments)]
fn seismic_disk_search(
    index: &FixedOverheadIndex,
    fi: &MmapForwardIndexV2,
    query_components: &[u16],
    query_values: &[f32],
    k: usize,
    query_cut: usize,
    heap_factor: f32,
    cold: bool,
    first_sorted: bool,
    ee_m: usize,
    ee_alpha: f32,
) -> (Vec<(u64, f32)>, SeismicDiskStats) {
    let encoder = PlainSparseQuantizer::<u16, f16, DotProduct>::new(32768, 32768);
    let query_view = SparseVectorView::new(query_components, query_values);
    let evaluator = encoder.query_evaluator(query_view);

    let query_view = SparseVectorView::new(query_components, query_values);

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

    let ee_on = ee_alpha > 0.0;
    let mut total_docs = 0usize;
    let mut total_blocks = 0usize;
    let mut ee_cancelled_docs = 0usize;
    let mut ee_triggered_blocks = 0usize;
    let mut t_summary_ns = 0u64;
    let mut t_prefetch_ns = 0u64;
    let mut t_score_ns = 0u64;

    for (pl_order, &(comp, _)) in term_vals.iter().enumerate() {
        let pl_idx = comp as usize;
        if pl_idx >= n_pls {
            continue;
        }

        let ts = Instant::now();
        let dots = index.posting_list_distances(pl_idx, &query_view);
        t_summary_ns += ts.elapsed().as_nanos() as u64;

        let block_order: Vec<(usize, f32)> = if pl_order == 0 && first_sorted {
            let mut indexed: Vec<(usize, f32)> = dots.iter().copied().enumerate().collect();
            indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            indexed
        } else {
            dots.into_iter().enumerate().collect()
        };

        for (block_id, dot) in block_order {
            if heap.len() >= k && dot < heap_factor * threshold {
                continue;
            }

            total_blocks += 1;

            let ranges = index.block_doc_ranges(pl_idx, block_id);

            let mut unvisited_ranges: Vec<std::ops::Range<usize>> = Vec::new();
            for range in &ranges {
                if !visited.contains(&range.start) {
                    unvisited_ranges.push(range.clone());
                }
            }

            if unvisited_ranges.is_empty() {
                continue;
            }

            unvisited_ranges.sort_unstable_by_key(|r| r.start);

            // ===== Early-exit branch (only entered when --ee-alpha > 0). =====
            // Probe the first ee_m docs of the block; if their best score can't
            // beat ee_alpha*threshold, cancel the block's remaining disk reads +
            // scoring. When EE is off this branch is skipped and the original
            // path below runs unchanged.
            if ee_on && heap.len() >= k && unvisited_ranges.len() > ee_m {
                let (stage1, stage2) = unvisited_ranges.split_at(ee_m);

                // Stage 1: prefetch + score the probe.
                let tp = Instant::now();
                if cold { fi.prefetch_batch(stage1); } else { for r in stage1 { fi.prefetch(r); } }
                t_prefetch_ns += tp.elapsed().as_nanos() as u64;

                let tsc = Instant::now();
                let mut max_score_in_block = f32::NEG_INFINITY;
                for range in stage1 {
                    visited.insert(range.start);
                    total_docs += 1;
                    let score = evaluator.compute_distance(fi.get_view(range)).distance();
                    if score > max_score_in_block { max_score_in_block = score; }
                    if score > threshold {
                        heap[0] = (score, range.clone());
                        heap.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                        threshold = heap[0].0;
                    }
                }
                t_score_ns += tsc.elapsed().as_nanos() as u64;

                // EE check: cancel remaining I/O if the probe is hopeless.
                if max_score_in_block < ee_alpha * threshold {
                    ee_triggered_blocks += 1;
                    ee_cancelled_docs += stage2.len();
                    for range in stage2 { visited.insert(range.start); }
                    continue;
                }

                // Stage 2: block is promising -> read + score the remainder.
                let tp = Instant::now();
                if cold { fi.prefetch_batch(stage2); } else { for r in stage2 { fi.prefetch(r); } }
                t_prefetch_ns += tp.elapsed().as_nanos() as u64;

                let tsc = Instant::now();
                for range in stage2 {
                    visited.insert(range.start);
                    total_docs += 1;
                    let score = evaluator.compute_distance(fi.get_view(range)).distance();
                    if score > threshold {
                        heap[0] = (score, range.clone());
                        heap.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                        threshold = heap[0].0;
                    }
                }
                t_score_ns += tsc.elapsed().as_nanos() as u64;
                continue;
            }

            // ===== Original retrieval path (verbatim, runs when EE off). =====
            let tp = Instant::now();
            if cold {
                fi.prefetch_batch(&unvisited_ranges);
            } else {
                for r in &unvisited_ranges {
                    fi.prefetch(r);
                }
            }
            t_prefetch_ns += tp.elapsed().as_nanos() as u64;

            let tsc = Instant::now();
            for range in ranges {
                if !visited.insert(range.start) {
                    continue;
                }
                total_docs += 1;

                let vec = fi.get_view(&range);
                let score = evaluator.compute_distance(vec).distance();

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

    heap.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let results = heap
        .into_iter()
        .map(|(s, r)| (fi.id_from_range(&r), s))
        .collect();

    (
        results,
        SeismicDiskStats {
            docs_scored: total_docs,
            blocks_entered: total_blocks,
            ee_cancelled_docs,
            ee_triggered_blocks,
            t_summary_ns,
            t_prefetch_ns,
            t_score_ns,
        },
    )
}

fn main() {
    let args = Args::parse();

    eprintln!("Loading fixed overhead: {}", args.fixed_overhead);
    let index = FixedOverheadIndex::load(&args.fixed_overhead).unwrap();
    eprintln!("  {} docs, {} PLs", index.len(), index.n_posting_lists());

    eprintln!("Opening mmap FI v2: {}", args.fi_v2);
    let fi = MmapForwardIndexV2::open(&args.fi_v2).unwrap();
    eprintln!(
        "  {} docs, {} nnz, {:.2} GB",
        fi.n_docs(), fi.total_nnz(), fi.file_size() as f64 / 1e9
    );

    eprintln!("Loading queries: {}", args.query_file);
    let queries: PlainDS = read_seismic_format(&args.query_file).unwrap();
    let n_queries = args.n_queries.min(queries.len());

    let gt = load_gt(&args.gt, args.k);
    eprintln!("GT: {} queries", gt.len());

    println!(
        "=== SEISMIC Disk Eval (qc={}, hf={}, k={}, n={}, cold={}, first_sorted={}) ===\n",
        args.query_cut, args.heap_factor, args.k, n_queries, args.cold, args.first_sorted
    );

    // Warmup
    for qi in 0..args.warmup.min(queries.len()) {
        let qv = queries.get(qi as u64);
        let qcomps: Vec<u16> = qv.components().to_vec();
        let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
        let _ = seismic_disk_search(&index, &fi, &qcomps, &qvals, args.k, args.query_cut, args.heap_factor, true, args.first_sorted, args.ee_m, args.ee_alpha);
    }

    let mut latencies = Vec::with_capacity(n_queries);
    let mut recall_sum = 0.0f64;
    let mut recall_count = 0usize;
    let mut total_docs = 0usize;
    let mut total_blocks = 0usize;
    let mut total_ee_cancelled = 0usize;
    let mut total_ee_blocks = 0usize;
    let mut sum_summary_ns = 0u64;
    let mut sum_prefetch_ns = 0u64;
    let mut sum_score_ns = 0u64;

    for qi in 0..n_queries {
        let qv = queries.get(qi as u64);
        let qcomps: Vec<u16> = qv.components().to_vec();
        let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();

        if args.cold {
            fi.evict_all();
        }

        let t = Instant::now();
        let (results, stats) = seismic_disk_search(
            &index, &fi, &qcomps, &qvals, args.k, args.query_cut, args.heap_factor, args.cold, args.first_sorted, args.ee_m, args.ee_alpha,
        );
        latencies.push(t.elapsed().as_micros());

        total_docs += stats.docs_scored;
        total_blocks += stats.blocks_entered;
        total_ee_cancelled += stats.ee_cancelled_docs;
        total_ee_blocks += stats.ee_triggered_blocks;
        sum_summary_ns += stats.t_summary_ns;
        sum_prefetch_ns += stats.t_prefetch_ns;
        sum_score_ns += stats.t_score_ns;

        if let Some(gt_set) = gt.get(&qi) {
            let res_set: HashSet<u64> = results.iter().map(|&(d, _)| d).collect();
            let hits = gt_set.iter().filter(|d| res_set.contains(d)).count();
            let denom = args.k.min(gt_set.len());
            if denom > 0 {
                recall_sum += hits as f64 / denom as f64;
                recall_count += 1;
            }
        }

        if (qi + 1) % 100 == 0 {
            eprintln!("  {}/{} queries done", qi + 1, n_queries);
        }
    }

    latencies.sort();
    let recall = recall_sum / recall_count.max(1) as f64;
    let avg = latencies.iter().sum::<u128>() / n_queries as u128;
    let p50 = percentile(&latencies, 50);
    let p95 = percentile(&latencies, 95);
    let nq = n_queries as f64;
    let docs_per_q = total_docs as f64 / nq;
    let blocks_per_q = total_blocks as f64 / nq;
    let avg_summary_us = sum_summary_ns as f64 / nq / 1000.0;
    let avg_prefetch_us = sum_prefetch_ns as f64 / nq / 1000.0;
    let avg_score_us = sum_score_ns as f64 / nq / 1000.0;

    let ee_cancelled_per_q = total_ee_cancelled as f64 / nq;
    let ee_blocks_per_q = total_ee_blocks as f64 / nq;

    println!("EE: alpha={}  ee_m={}  cancelled_docs/q={:.1}  ee_blocks/q={:.1}",
        args.ee_alpha, args.ee_m, ee_cancelled_per_q, ee_blocks_per_q);
    println!("Recall: {:.4}   Avg: {}μs   P50: {}μs   P95: {}μs", recall, avg, p50, p95);
    println!("Docs/q: {:.0}   Blocks/q: {:.0}", docs_per_q, blocks_per_q);
    println!("Breakdown: summary={:.0}μs  prefetch={:.0}μs  score={:.0}μs",
        avg_summary_us, avg_prefetch_us, avg_score_us);

    let csv = format!(
        "ee_alpha,ee_m,recall,avg_us,p50_us,p95_us,docs_per_q,blocks_per_q,ee_cancelled_per_q,ee_blocks_per_q,summary_us,prefetch_us,score_us\n{},{},{:.6},{},{},{},{:.0},{:.0},{:.1},{:.1},{:.0},{:.0},{:.0}",
        args.ee_alpha, args.ee_m, recall, avg, p50, p95, docs_per_q, blocks_per_q, ee_cancelled_per_q, ee_blocks_per_q, avg_summary_us, avg_prefetch_us, avg_score_us
    );
    std::fs::write(&args.output_csv, csv).unwrap();
    eprintln!("\nResults: {}", args.output_csv);
}
