//! SII pure RAM benchmark (no SEISMIC comparison).
//! Sweeps K' values and reports recall + latency with per-phase profiling.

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

#[derive(Parser)]
#[clap(about = "SII pure RAM benchmark — sweep K' for recall-latency curve")]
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
    #[clap(long, default_value = "10,15,20,25,30,40,50,75,100,150,200")]
    kprime: String,

    /// Number of queries
    #[clap(long, default_value_t = 6980)]
    n_queries: usize,

    /// Warmup queries
    #[clap(long, default_value_t = 200)]
    warmup: usize,

    /// Output CSV path
    #[clap(long, default_value = "/tmp/sii_ram_results.csv")]
    output_csv: String,

    /// Output results directory (per-K' result files for NDCG post-processing)
    #[clap(long, default_value = "/tmp/sii_ram_results")]
    output_dir: String,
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
    t_lookup_ns: u64,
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

fn sii_search(
    index: &InvertedIndex,
    query_components: &[u16],
    query_values: &[f32],
    k: usize,
    query_cut: usize,
    kprime: usize,
    lookup: &mut [f32; VOCAB_SIZE],
) -> (Vec<(u64, f32)>, SiiProfile) {
    // Phase 1: Build lookup table
    let t0 = Instant::now();
    for (&c, &v) in query_components.iter().zip(query_values.iter()) {
        lookup[c as usize] = v;
    }
    let t_lookup_ns = t0.elapsed().as_nanos() as u64;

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
    let fi = index.forward_index_ref();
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

    // Phase 5: Scoring with prefetch pipeline (manual lookup, same as search_ee_lookup)
    let t4 = Instant::now();
    const AHEAD: usize = 16;
    let mut heap: Vec<(f32, usize)> = Vec::with_capacity(k + 1);
    let mut threshold = f32::NEG_INFINITY;

    for r in all_ranges.iter().take(AHEAD) {
        fi.prefetch_with_range(r.clone());
    }

    for (idx, range) in all_ranges.iter().enumerate() {
        if idx + AHEAD < all_ranges.len() {
            fi.prefetch_with_range(all_ranges[idx + AHEAD].clone());
        }

        let vec = fi.get_with_range(range.clone());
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

    // Cleanup lookup
    for &c in query_components {
        lookup[c as usize] = 0.0;
    }

    heap.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let results = heap.into_iter().map(|(s, ri)| {
        let doc_id = index.doc_id_from_range(all_ranges[ri].clone());
        (doc_id, s)
    }).collect();

    let profile = SiiProfile {
        t_lookup_ns,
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

    eprintln!("Loading index: {}", args.index_file);
    let index: InvertedIndex = InvertedIndex::load_index(&args.index_file).unwrap();
    eprintln!("  {} docs, {} PLs", index.len(), index.n_posting_lists());

    eprintln!("Loading queries: {}", args.query_file);
    let queries: PlainDS = read_seismic_format(&args.query_file).unwrap();
    let n_queries = args.n_queries.min(queries.len());

    let gt = load_gt(&args.gt, args.k);
    eprintln!("GT: {} queries", gt.len());

    let mut lookup = [0.0f32; VOCAB_SIZE];

    println!("=== SII Profiling Benchmark (query_cut={}, k={}, n_queries={}) ===\n",
        args.query_cut, args.k, n_queries);

    let mut csv_lines: Vec<String> =
        vec!["kprime,recall,avg_latency_us,p50_us,p95_us,blocks_selected,unique_docs_scored".to_string()];

    for &kp in &kprime_values {
        // Warmup
        for qi in 0..args.warmup.min(queries.len()) {
            let qv = queries.get(qi as u64);
            let qcomps: Vec<u16> = qv.components().to_vec();
            let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
            let _ = sii_search(&index, &qcomps, &qvals, args.k, args.query_cut, kp, &mut lookup);
        }

        let mut latencies = Vec::with_capacity(n_queries);
        let mut recall_sum = 0.0f64;
        let mut recall_count = 0usize;
        let mut all_results: Vec<Vec<(u64, f32)>> = Vec::with_capacity(n_queries);
        let mut sum_lookup_ns = 0u64;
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
            let (results, profile) = sii_search(&index, &qcomps, &qvals, args.k, args.query_cut, kp, &mut lookup);
            latencies.push(t.elapsed().as_micros());

            sum_lookup_ns += profile.t_lookup_ns;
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

        // Write result file (for NDCG post-processing)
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
        let avg_lookup_us = sum_lookup_ns as f64 / nq / 1000.0;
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
        println!("│   lookup={:.0}   summary={:.0}   select={:.0}   collect={:.0}   score={:.0}{:>14}│",
            avg_lookup_us, avg_summary_us, avg_select_us, avg_collect_us, avg_score_us, "");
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

        csv_lines.push(format!(
            "{},{:.6},{},{},{},{:.2},{:.2}",
            kp, recall, avg, p50, p95, avg_selected, avg_unique
        ));
    }

    // Write CSV
    std::fs::write(&args.output_csv, csv_lines.join("\n")).unwrap();
    eprintln!("\nResults saved to: {}", args.output_csv);
    eprintln!("Result files in: {}", args.output_dir);
}
