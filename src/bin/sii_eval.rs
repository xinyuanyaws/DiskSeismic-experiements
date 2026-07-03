//! SII benchmark with EVALUATOR scoring (same as perf_inverted_index).
//! Sweeps K' values and reports recall + latency with per-phase profiling.
//! Uses vectorium's compute_distance() for the scoring phase.
//!
//! Two modes:
//!   RAM mode (default): loads full .seismic index into RAM
//!   Disk mode: loads fixed overhead (posting lists) into RAM,
//!              forward index accessed via mmap (interleaved v2 layout)

use clap::Parser;
use half::f16;
use itertools::Itertools;
use rustc_hash::FxHashSet;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

use seismic::InvertedIndexBase;
use seismic::inverted_index::{DiskKnn, FixedOverheadIndex, Knn, MmapForwardIndexV2};

/// Optional k-NN graph source for SII single-hop refine: in-RAM bit-packed
/// graph, or a disk-resident flat graph (warm=mmap / cold=O_DIRECT).
enum SiiKnn {
    Ram(Knn),
    Disk(DiskKnn),
}

impl SiiKnn {
    fn dim(&self) -> usize {
        match self {
            SiiKnn::Ram(k) => k.dim(),
            SiiKnn::Disk(k) => k.dim(),
        }
    }
    #[inline]
    fn neighbours_into(&self, doc_id: usize, n_knn: usize, out: &mut Vec<u64>) {
        match self {
            SiiKnn::Ram(k) => k.neighbours_into(doc_id, n_knn, out),
            SiiKnn::Disk(k) => k.neighbours_into(doc_id, n_knn, out),
        }
    }
}
use vectorium::{
    Dataset, Distance, DotProduct, IndexSerializer, PlainSparseDataset, PlainSparseQuantizer,
    SparseVectorView, QueryEvaluator, VectorEncoder, read_seismic_format,
};

type PlainDS = PlainSparseDataset<u16, f16, DotProduct>;
type InvertedIndex = InvertedIndexBase<PlainDS>;

#[derive(Parser)]
#[clap(about = "SII benchmark with evaluator scoring — sweep K' for recall-latency curve")]
struct Args {
    /// Full .seismic index (RAM mode). Ignored if --fixed-overhead is set.
    #[clap(short, long, default_value = "")]
    index_file: String,

    /// Fixed overhead file (disk mode): posting lists + config
    #[clap(long)]
    fixed_overhead: Option<String>,

    /// Interleaved forward index v2 file (disk mode, mmap'd)
    #[clap(long)]
    fi_v2: Option<String>,

    #[clap(short, long)]
    query_file: String,

    #[clap(long)]
    gt: String,

    #[clap(short, long, default_value_t = 10)]
    k: usize,

    #[clap(long, default_value_t = 10)]
    query_cut: usize,

    /// Comma-separated K' values to benchmark
    #[clap(long, default_value = "10,15,20,25,30,40,50,75,100,150,200")]
    kprime: String,

    /// Number of queries
    #[clap(long, default_value_t = 6980)]
    n_queries: usize,

    /// Warmup queries
    #[clap(long, default_value_t = 200)]
    warmup: usize,

    /// Output CSV path
    #[clap(long, default_value = "/tmp/sii_eval_results.csv")]
    output_csv: String,

    /// Output results directory
    #[clap(long, default_value = "/tmp/sii_eval_results")]
    output_dir: String,

    /// Evict FI pages between K' configs (cold-cache measurement)
    #[clap(long, default_value_t = false)]
    cold: bool,

    /// Number of threads for disk mode (concurrent query processing)
    #[clap(long, default_value_t = 1)]
    threads: usize,

    /// Number of graph neighbours to expand per top-k seed in the single-hop
    /// refine (0 = no refine; matches SEISMIC's --n-knn). Requires --knn-path
    /// or --knn-disk-path.
    #[clap(long, default_value_t = 0)]
    n_knn: usize,

    /// In-RAM k-NN graph (*.knn.seismic) for SII refine. Mutually exclusive
    /// with --knn-disk-path.
    #[clap(long)]
    knn_path: Option<String>,

    /// Disk-resident flat k-NN graph (from export_knn_flat) for SII refine.
    #[clap(long)]
    knn_disk_path: Option<String>,

    /// Disk fetch mode for --knn-disk-path: warm (mmap) or cold (O_DIRECT).
    #[clap(long, default_value = "warm")]
    disk_mode: String,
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

struct SiiProfile {
    t_eval_create_ns: u64,
    t_summary_ns: u64,
    t_select_ns: u64,
    t_collect_ns: u64,
    t_score_ns: u64,
    summaries_computed: usize,
    blocks_positive: usize,
    blocks_selected: usize,
    raw_doc_slots: usize,
    unique_docs_scored: usize,
}

#[allow(clippy::too_many_arguments)]
fn sii_search_evaluator(
    index: &InvertedIndex,
    query_components: &[u16],
    query_values: &[f32],
    k: usize,
    query_cut: usize,
    kprime: usize,
    knn: Option<&SiiKnn>,
    n_knn: usize,
) -> (Vec<(u64, f32)>, SiiProfile) {
    // Phase 1: Create evaluator (same as SEISMIC's search())
    let t0 = Instant::now();
    let fi = index.forward_index_ref();
    let query_view = SparseVectorView::new(query_components, query_values);
    let evaluator = fi.encoder().query_evaluator(query_view);
    let t_eval_create_ns = t0.elapsed().as_nanos() as u64;

    // Rebuild query_view for summary computation
    let query_view = SparseVectorView::new(query_components, query_values);

    // Phase 2: Compute summary distances for top-qc posting lists
    let t1 = Instant::now();
    let term_vals: Vec<(u16, f32)> = query_components.iter()
        .zip(query_values.iter())
        .map(|(&c, &v)| (c, v))
        .k_largest_by(query_cut, |a, b| a.1.total_cmp(&b.1))
        .collect();

    let n_pls = index.n_posting_lists();

    let mut block_scores: Vec<(f32, usize, usize)> = Vec::with_capacity(4096);
    let mut summaries_computed = 0usize;
    for &(comp, _) in &term_vals {
        let pl_idx = comp as usize;
        if pl_idx >= n_pls { continue; }
        let dots = index.posting_list_distances(pl_idx, &query_view);
        summaries_computed += dots.len();
        for (block_id, dot) in dots.into_iter().enumerate() {
            if dot > 0.0 {
                block_scores.push((dot, pl_idx, block_id));
            }
        }
    }
    let t_summary_ns = t1.elapsed().as_nanos() as u64;
    let blocks_positive = block_scores.len();

    // Phase 3: Global block selection (partial sort)
    let t2 = Instant::now();
    let limit = kprime.min(block_scores.len());
    if limit < block_scores.len() {
        block_scores.select_nth_unstable_by(limit, |a, b| b.0.total_cmp(&a.0));
        block_scores.truncate(limit);
    }
    let t_select_ns = t2.elapsed().as_nanos() as u64;

    // Phase 4: Range collection, dedup, sort by offset
    let t3 = Instant::now();
    let mut visited = FxHashSet::default();
    let mut all_ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(limit * 12);
    let mut raw_doc_slots = 0usize;
    for i in 0..limit {
        let (_score, pl_idx, block_id) = block_scores[i];
        let ranges = index.block_doc_ranges(pl_idx, block_id);
        raw_doc_slots += ranges.len();
        for range in ranges {
            if visited.insert(range.start) {
                all_ranges.push(range);
            }
        }
    }
    all_ranges.sort_unstable_by_key(|r| r.start);
    let t_collect_ns = t3.elapsed().as_nanos() as u64;

    // Phase 5: Scoring with evaluator (same as perf_inverted_index)
    let t4 = Instant::now();
    let mut heap: Vec<(f32, usize)> = Vec::with_capacity(k + 1);
    let mut threshold = f32::NEG_INFINITY;

    for r in all_ranges.iter().take(16) {
        fi.prefetch_with_range(r.clone());
    }

    for (idx, range) in all_ranges.iter().enumerate() {
        if idx + 16 < all_ranges.len() {
            fi.prefetch_with_range(all_ranges[idx + 16].clone());
        }

        let vec = fi.get_with_range(range.clone());
        let score = evaluator.compute_distance(vec).distance();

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

    // Phase 5b: single-hop k-NN graph refine (mirrors Knn::refine).
    // Seeds = the current top-k. Expand each seed via the graph, dedup against
    // the SAME `visited` set, score new neighbours against the SAME evaluator,
    // and merge into the SAME top-k heap. Only the ORIGINAL top-k are expanded
    // (single hop): seeds are snapshotted before any neighbour is added.
    if n_knn > 0 {
        if let Some(g) = knn {
            let nk = n_knn.min(g.dim());
            let mut seeds: Vec<(f32, usize)> = heap.clone();
            seeds.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let mut nbrs: Vec<u64> = Vec::with_capacity(nk);
            for (_s, seed_idx) in seeds {
                let seed_doc = index.doc_id_from_range(all_ranges[seed_idx].clone()) as usize;
                nbrs.clear();
                g.neighbours_into(seed_doc, nk, &mut nbrs);
                for &nbr in &nbrs {
                    let range = index.forward_index_ref().range_from_id(nbr);
                    if visited.insert(range.start) {
                        let vec = fi.get_with_range(range.clone());
                        let score = evaluator.compute_distance(vec).distance();
                        let idx = all_ranges.len();
                        all_ranges.push(range);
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
                }
            }
        }
    }

    let unique_docs_scored = all_ranges.len();

    heap.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let results = heap.into_iter().map(|(s, ri)| {
        let doc_id = index.doc_id_from_range(all_ranges[ri].clone());
        (doc_id, s)
    }).collect();

    let profile = SiiProfile {
        t_eval_create_ns,
        t_summary_ns,
        t_select_ns,
        t_collect_ns,
        t_score_ns,
        summaries_computed,
        blocks_positive,
        blocks_selected: limit,
        raw_doc_slots,
        unique_docs_scored,
    };
    (results, profile)
}

/// Disk-mode search: fixed overhead in RAM, forward index on mmap.
fn sii_search_disk(
    index: &FixedOverheadIndex,
    fi: &MmapForwardIndexV2,
    query_components: &[u16],
    query_values: &[f32],
    k: usize,
    query_cut: usize,
    kprime: usize,
    cold: bool,
) -> (Vec<(u64, f32)>, SiiProfile) {
    // Phase 1: Create evaluator directly (no FI needed — just dim)
    let t0 = Instant::now();
    let encoder = PlainSparseQuantizer::<u16, f16, DotProduct>::new(32768, 32768);
    let query_view = SparseVectorView::new(query_components, query_values);
    let evaluator = encoder.query_evaluator(query_view);
    let t_eval_create_ns = t0.elapsed().as_nanos() as u64;

    // Phase 2: Summary distances (identical to RAM path)
    let query_view = SparseVectorView::new(query_components, query_values);
    let t1 = Instant::now();
    let term_vals: Vec<(u16, f32)> = query_components.iter()
        .zip(query_values.iter())
        .map(|(&c, &v)| (c, v))
        .k_largest_by(query_cut, |a, b| a.1.total_cmp(&b.1))
        .collect();

    let n_pls = index.n_posting_lists();
    let mut block_scores: Vec<(f32, usize, usize)> = Vec::with_capacity(4096);
    let mut summaries_computed = 0usize;
    for &(comp, _) in &term_vals {
        let pl_idx = comp as usize;
        if pl_idx >= n_pls { continue; }
        let dots = index.posting_list_distances(pl_idx, &query_view);
        summaries_computed += dots.len();
        for (block_id, dot) in dots.into_iter().enumerate() {
            if dot > 0.0 {
                block_scores.push((dot, pl_idx, block_id));
            }
        }
    }
    let t_summary_ns = t1.elapsed().as_nanos() as u64;
    let blocks_positive = block_scores.len();

    // Phase 3: Block selection (identical)
    let t2 = Instant::now();
    let limit = kprime.min(block_scores.len());
    if limit < block_scores.len() {
        block_scores.select_nth_unstable_by(limit, |a, b| b.0.total_cmp(&a.0));
        block_scores.truncate(limit);
    }
    let t_select_ns = t2.elapsed().as_nanos() as u64;

    // Phase 4: Range collection, dedup, sort by offset (identical)
    let t3 = Instant::now();
    let mut visited = FxHashSet::default();
    let mut all_ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(limit * 12);
    let mut raw_doc_slots = 0usize;
    for i in 0..limit {
        let (_score, pl_idx, block_id) = block_scores[i];
        let ranges = index.block_doc_ranges(pl_idx, block_id);
        raw_doc_slots += ranges.len();
        for range in ranges {
            if visited.insert(range.start) {
                all_ranges.push(range);
            }
        }
    }
    all_ranges.sort_unstable_by_key(|r| r.start);
    let t_collect_ns = t3.elapsed().as_nanos() as u64;

    // Phase 5: Scoring via mmap FI (interleaved v2)
    // Cold path: batch prefetch upfront (all IO issued at once, NVMe parallelism).
    // Warm path: per-doc madvise 16-ahead (pages mostly resident, interleaves with compute).
    let t4 = Instant::now();
    if cold {
        fi.prefetch_batch(&all_ranges);
    } else {
        for r in all_ranges.iter().take(16) {
            fi.prefetch(r);
        }
    }

    let mut heap: Vec<(f32, usize)> = Vec::with_capacity(k + 1);
    let mut threshold = f32::NEG_INFINITY;

    for (idx, range) in all_ranges.iter().enumerate() {
        if !cold && idx + 16 < all_ranges.len() {
            fi.prefetch(&all_ranges[idx + 16]);
        }

        let vec = fi.get_view(range);
        let score = evaluator.compute_distance(vec).distance();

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

    // Phase 6: Doc ID resolution via mmap'd offsets
    heap.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let results = heap.into_iter().map(|(s, ri)| {
        let doc_id = fi.id_from_range(&all_ranges[ri]);
        (doc_id, s)
    }).collect();

    let profile = SiiProfile {
        t_eval_create_ns,
        t_summary_ns,
        t_select_ns,
        t_collect_ns,
        t_score_ns,
        summaries_computed,
        blocks_positive,
        blocks_selected: limit,
        raw_doc_slots,
        unique_docs_scored,
    };
    (results, profile)
}

fn main() {
    let args = Args::parse();
    let kprime_values: Vec<usize> = args.kprime.split(',')
        .map(|s| s.trim().parse().unwrap()).collect();

    std::fs::create_dir_all(&args.output_dir).unwrap();

    let use_disk = args.fixed_overhead.is_some() && args.fi_v2.is_some();

    if use_disk {
        run_disk_mode(&args, &kprime_values);
    } else {
        run_ram_mode(&args, &kprime_values);
    }
}

fn run_ram_mode(args: &Args, kprime_values: &[usize]) {
    eprintln!("Loading index: {}", args.index_file);
    let index: InvertedIndex = InvertedIndex::load_index(&args.index_file).unwrap();
    eprintln!("  {} docs, {} PLs", index.len(), index.n_posting_lists());

    // Optional k-NN graph for single-hop refine (RAM or disk-hot).
    let knn: Option<SiiKnn> = if let Some(p) = args.knn_path.as_ref() {
        assert!(args.knn_disk_path.is_none(), "--knn-path and --knn-disk-path are mutually exclusive");
        eprintln!("Loading RAM k-NN graph: {p}");
        Some(SiiKnn::Ram(Knn::new_from_serialized(p, None)))
    } else if let Some(p) = args.knn_disk_path.as_ref() {
        eprintln!("Loading DISK k-NN graph ({}): {p}", args.disk_mode);
        Some(SiiKnn::Disk(DiskKnn::open(p, &args.disk_mode).unwrap()))
    } else {
        if args.n_knn > 0 {
            eprintln!("WARNING: --n-knn {} but no graph given; refine skipped.", args.n_knn);
        }
        None
    };
    let n_knn = if knn.is_some() { args.n_knn } else { 0 };

    eprintln!("Loading queries: {}", args.query_file);
    let queries: PlainDS = read_seismic_format(&args.query_file).unwrap();
    let n_queries = args.n_queries.min(queries.len());

    let gt = load_gt(&args.gt, args.k);
    eprintln!("GT: {} queries", gt.len());

    println!("=== SII Evaluator Scoring Benchmark (query_cut={}, k={}, n_queries={}) ===\n",
        args.query_cut, args.k, n_queries);

    let mut csv_lines: Vec<String> = vec!["kprime,recall,avg_latency_us,p50_us,p95_us,docs_scored_per_query".to_string()];

    for &kp in kprime_values {
        // Warmup
        for qi in 0..args.warmup.min(queries.len()) {
            let qv = queries.get(qi as u64);
            let qcomps: Vec<u16> = qv.components().to_vec();
            let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
            let _ = sii_search_evaluator(&index, &qcomps, &qvals, args.k, args.query_cut, kp, knn.as_ref(), n_knn);
        }

        let mut latencies = Vec::with_capacity(n_queries);
        let mut recall_sum = 0.0f64;
        let mut recall_count = 0usize;
        let mut all_results: Vec<Vec<(u64, f32)>> = Vec::with_capacity(n_queries);
        let mut sum_eval_ns = 0u64;
        let mut sum_summary_ns = 0u64;
        let mut sum_select_ns = 0u64;
        let mut sum_collect_ns = 0u64;
        let mut sum_score_ns = 0u64;
        let mut sum_summaries_computed = 0usize;
        let mut sum_blocks_positive = 0usize;
        let mut sum_blocks_selected = 0usize;
        let mut sum_raw_doc_slots = 0usize;
        let mut sum_unique_docs = 0usize;

        for qi in 0..n_queries {
            let qv = queries.get(qi as u64);
            let qcomps: Vec<u16> = qv.components().to_vec();
            let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();

            let t = Instant::now();
            let (results, profile) = sii_search_evaluator(&index, &qcomps, &qvals, args.k, args.query_cut, kp, knn.as_ref(), n_knn);
            latencies.push(t.elapsed().as_micros());

            sum_eval_ns += profile.t_eval_create_ns;
            sum_summary_ns += profile.t_summary_ns;
            sum_select_ns += profile.t_select_ns;
            sum_collect_ns += profile.t_collect_ns;
            sum_score_ns += profile.t_score_ns;
            sum_summaries_computed += profile.summaries_computed;
            sum_blocks_positive += profile.blocks_positive;
            sum_blocks_selected += profile.blocks_selected;
            sum_raw_doc_slots += profile.raw_doc_slots;
            sum_unique_docs += profile.unique_docs_scored;

            if let Some(gt_set) = gt.get(&qi) {
                let res_set: HashSet<u64> = results.iter().map(|&(d, _)| d).collect();
                let hits = gt_set.iter().filter(|d| res_set.contains(d)).count();
                let denom = args.k.min(gt_set.len());
                if denom > 0 {
                    recall_sum += hits as f64 / denom as f64;
                    recall_count += 1;
                }
            }

            all_results.push(results);
        }

        // Write result file
        let result_path = format!("{}/results_kp{}.tsv", args.output_dir, kp);
        let mut result_file = std::fs::File::create(&result_path).unwrap();
        use std::io::Write;
        for (qi, results) in all_results.iter().enumerate() {
            for (rank, &(doc_id, score)) in results.iter().enumerate() {
                writeln!(result_file, "{}\t{}\t{}\t{}", qi, doc_id, rank + 1, score).unwrap();
            }
        }

        latencies.sort();
        let recall = recall_sum / recall_count.max(1) as f64;
        let avg = latencies.iter().sum::<u128>() / n_queries as u128;
        let p50 = percentile(&latencies, 50);
        let p95 = percentile(&latencies, 95);
        let nq = n_queries as f64;
        let avg_eval_us = sum_eval_ns as f64 / nq / 1000.0;
        let avg_summary_us = sum_summary_ns as f64 / nq / 1000.0;
        let avg_select_us = sum_select_ns as f64 / nq / 1000.0;
        let avg_collect_us = sum_collect_ns as f64 / nq / 1000.0;
        let avg_score_us = sum_score_ns as f64 / nq / 1000.0;
        let avg_summaries = sum_summaries_computed as f64 / nq;
        let avg_positive = sum_blocks_positive as f64 / nq;
        let avg_selected = sum_blocks_selected as f64 / nq;
        let avg_raw_slots = sum_raw_doc_slots as f64 / nq;
        let avg_unique = sum_unique_docs as f64 / nq;
        let dedup_ratio = if avg_raw_slots > 0.0 { avg_unique / avg_raw_slots } else { 1.0 };

        println!("┌─ K'={:<4} ─────────────────────────────────────────────────────────────────┐", kp);
        println!("│ Recall: {:.4}   Avg: {}μs   P50: {}μs   P95: {}μs{:>20}│",
            recall, avg, p50, p95, "");
        println!("│{:>76}│", "");
        println!("│ Timing breakdown (μs):{:>54}│", "");
        println!("│   eval_create={:.0}   summary={:.0}   select={:.0}   collect={:.0}   score={:.0}{:>8}│",
            avg_eval_us, avg_summary_us, avg_select_us, avg_collect_us, avg_score_us, "");
        println!("│{:>76}│", "");
        println!("│ Profiling metrics:{:>58}│", "");
        println!("│   summaries computed: {:<54}│", format!("{:.0}", avg_summaries));
        println!("│   blocks with score>0: {:<53}│", format!("{:.0}", avg_positive));
        println!("│   blocks selected (K'): {:<52}│", format!("{:.0}", avg_selected));
        println!("│   raw doc slots in selected: {:<47}│", format!("{:.0}", avg_raw_slots));
        println!("│   unique docs scored: {:<54}│", format!("{:.0}", avg_unique));
        println!("│   dedup ratio: {:<61}│", format!("{:.2}", dedup_ratio));
        println!("└──────────────────────────────────────────────────────────────────────────────┘");
        println!();

        csv_lines.push(format!("{},{:.6},{},{},{},{:.1}", kp, recall, avg, p50, p95, avg_unique));
    }

    // Write CSV
    std::fs::write(&args.output_csv, csv_lines.join("\n")).unwrap();
    eprintln!("\nResults saved to: {}", args.output_csv);
    eprintln!("Result files in: {}", args.output_dir);
}

fn run_disk_mode(args: &Args, kprime_values: &[usize]) {
    let fixed_path = args.fixed_overhead.as_ref().unwrap();
    let fi_path = args.fi_v2.as_ref().unwrap();

    eprintln!("Loading fixed overhead: {}", fixed_path);
    let index = FixedOverheadIndex::load(fixed_path).unwrap();
    eprintln!("  {} docs, {} PLs", index.len(), index.n_posting_lists());

    eprintln!("Opening mmap FI v2: {}", fi_path);
    let mmap_fi = MmapForwardIndexV2::open(fi_path).unwrap();
    eprintln!(
        "  {} docs, {} nnz, {:.2} GB",
        mmap_fi.n_docs(),
        mmap_fi.total_nnz(),
        mmap_fi.file_size() as f64 / 1e9
    );

    eprintln!("Loading queries: {}", args.query_file);
    let queries: PlainDS = read_seismic_format(&args.query_file).unwrap();
    let n_queries = args.n_queries.min(queries.len());

    let gt = load_gt(&args.gt, args.k);
    eprintln!("GT: {} queries", gt.len());

    if args.threads > 1 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(args.threads)
            .build_global()
            .unwrap();
    }

    println!(
        "=== SII Disk Mode (query_cut={}, k={}, n_queries={}, cold={}, threads={}) ===\n",
        args.query_cut, args.k, n_queries, args.cold, args.threads
    );

    let mut csv_lines: Vec<String> = vec!["kprime,recall,avg_latency_us,p50_us,p95_us".to_string()];

    for &kp in kprime_values {
        // Warmup: use batch prefetch to load pages efficiently into cache
        for qi in 0..args.warmup.min(queries.len()) {
            let qv = queries.get(qi as u64);
            let qcomps: Vec<u16> = qv.components().to_vec();
            let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
            let _ = sii_search_disk(&index, &mmap_fi, &qcomps, &qvals, args.k, args.query_cut, kp, true);
        }

        if args.cold {
            mmap_fi.evict_all();
        }

        // Prepare query data
        let query_data: Vec<(Vec<u16>, Vec<f32>)> = (0..n_queries)
            .map(|qi| {
                let qv = queries.get(qi as u64);
                let qcomps: Vec<u16> = qv.components().to_vec();
                let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
                (qcomps, qvals)
            })
            .collect();

        // Run queries (parallel or sequential)
        let query_results: Vec<(Vec<(u64, f32)>, SiiProfile, u128)> = if args.threads > 1 {
            use rayon::prelude::*;
            query_data.par_iter().map(|(qcomps, qvals)| {
                let t = Instant::now();
                let (results, profile) = sii_search_disk(
                    &index, &mmap_fi, qcomps, qvals, args.k, args.query_cut, kp, args.cold,
                );
                (results, profile, t.elapsed().as_micros())
            }).collect()
        } else {
            query_data.iter().enumerate().map(|(qi, (qcomps, qvals))| {
                if args.cold {
                    mmap_fi.evict_all();
                }
                let t = Instant::now();
                let (results, profile) = sii_search_disk(
                    &index, &mmap_fi, qcomps, qvals, args.k, args.query_cut, kp, args.cold,
                );
                let _ = qi;
                (results, profile, t.elapsed().as_micros())
            }).collect()
        };

        // Aggregate results
        let mut latencies = Vec::with_capacity(n_queries);
        let mut recall_sum = 0.0f64;
        let mut recall_count = 0usize;
        let mut all_results: Vec<Vec<(u64, f32)>> = Vec::with_capacity(n_queries);
        let mut sum_eval_ns = 0u64;
        let mut sum_summary_ns = 0u64;
        let mut sum_select_ns = 0u64;
        let mut sum_collect_ns = 0u64;
        let mut sum_score_ns = 0u64;
        let mut sum_summaries_computed = 0usize;
        let mut sum_blocks_positive = 0usize;
        let mut sum_blocks_selected = 0usize;
        let mut sum_raw_doc_slots = 0usize;
        let mut sum_unique_docs = 0usize;

        for (qi, (results, profile, latency)) in query_results.into_iter().enumerate() {
            latencies.push(latency);
            sum_eval_ns += profile.t_eval_create_ns;
            sum_summary_ns += profile.t_summary_ns;
            sum_select_ns += profile.t_select_ns;
            sum_collect_ns += profile.t_collect_ns;
            sum_score_ns += profile.t_score_ns;
            sum_summaries_computed += profile.summaries_computed;
            sum_blocks_positive += profile.blocks_positive;
            sum_blocks_selected += profile.blocks_selected;
            sum_raw_doc_slots += profile.raw_doc_slots;
            sum_unique_docs += profile.unique_docs_scored;

            if let Some(gt_set) = gt.get(&qi) {
                let res_set: HashSet<u64> = results.iter().map(|&(d, _)| d).collect();
                let hits = gt_set.iter().filter(|d| res_set.contains(d)).count();
                let denom = args.k.min(gt_set.len());
                if denom > 0 {
                    recall_sum += hits as f64 / denom as f64;
                    recall_count += 1;
                }
            }

            all_results.push(results);
        }

        // Write result file
        let result_path = format!("{}/results_kp{}.tsv", args.output_dir, kp);
        let mut result_file = std::fs::File::create(&result_path).unwrap();
        use std::io::Write;
        for (qi, results) in all_results.iter().enumerate() {
            for (rank, &(doc_id, score)) in results.iter().enumerate() {
                writeln!(result_file, "{}\t{}\t{}\t{}", qi, doc_id, rank + 1, score).unwrap();
            }
        }

        latencies.sort();
        let recall = recall_sum / recall_count.max(1) as f64;
        let avg = latencies.iter().sum::<u128>() / n_queries as u128;
        let p50 = percentile(&latencies, 50);
        let p95 = percentile(&latencies, 95);
        let nq = n_queries as f64;
        let avg_eval_us = sum_eval_ns as f64 / nq / 1000.0;
        let avg_summary_us = sum_summary_ns as f64 / nq / 1000.0;
        let avg_select_us = sum_select_ns as f64 / nq / 1000.0;
        let avg_collect_us = sum_collect_ns as f64 / nq / 1000.0;
        let avg_score_us = sum_score_ns as f64 / nq / 1000.0;
        let avg_summaries = sum_summaries_computed as f64 / nq;
        let avg_positive = sum_blocks_positive as f64 / nq;
        let avg_selected = sum_blocks_selected as f64 / nq;
        let avg_raw_slots = sum_raw_doc_slots as f64 / nq;
        let avg_unique = sum_unique_docs as f64 / nq;
        let dedup_ratio = if avg_raw_slots > 0.0 { avg_unique / avg_raw_slots } else { 1.0 };

        println!("┌─ K'={:<4} ─────────────────────────────────────────────────────────────────┐", kp);
        println!("│ Recall: {:.4}   Avg: {}μs   P50: {}μs   P95: {}μs{:>20}│",
            recall, avg, p50, p95, "");
        println!("│{:>76}│", "");
        println!("│ Timing breakdown (μs):{:>54}│", "");
        println!("│   eval_create={:.0}   summary={:.0}   select={:.0}   collect={:.0}   score={:.0}{:>8}│",
            avg_eval_us, avg_summary_us, avg_select_us, avg_collect_us, avg_score_us, "");
        println!("│{:>76}│", "");
        println!("│ Profiling metrics:{:>58}│", "");
        println!("│   summaries computed: {:<54}│", format!("{:.0}", avg_summaries));
        println!("│   blocks with score>0: {:<53}│", format!("{:.0}", avg_positive));
        println!("│   blocks selected (K'): {:<52}│", format!("{:.0}", avg_selected));
        println!("│   raw doc slots in selected: {:<47}│", format!("{:.0}", avg_raw_slots));
        println!("│   unique docs scored: {:<54}│", format!("{:.0}", avg_unique));
        println!("│   dedup ratio: {:<61}│", format!("{:.2}", dedup_ratio));
        println!("└──────────────────────────────────────────────────────────────────────────────┘");
        println!();

        csv_lines.push(format!("{},{:.6},{},{},{}", kp, recall, avg, p50, p95));
    }

    // Write CSV
    std::fs::write(&args.output_csv, csv_lines.join("\n")).unwrap();
    eprintln!("\nResults saved to: {}", args.output_csv);
    eprintln!("Result files in: {}", args.output_dir);
}
