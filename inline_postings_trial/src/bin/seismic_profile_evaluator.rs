//! SEISMIC profiling benchmark using the ORIGINAL evaluator scoring (same as perf_inverted_index).
//! Calls InvertedIndexBase::search() for timing, then collects profiling metrics
//! via a separate counting pass using the building-block functions.

use std::cmp;
use std::time::Instant;
use std::collections::{HashMap, HashSet};

use clap::Parser;
use half::f16;
use itertools::Itertools;

use seismic::InvertedIndexBase;
use vectorium::{
    Dataset, Distance, DotProduct, IndexSerializer, PlainSparseDataset, SpaceUsage,
    SparseVectorView, VectorEncoder, read_seismic_format,
};
use seismic::index_traits::{EncoderFor, SeismicSearchDataset};

type PlainDS = PlainSparseDataset<u16, f16, DotProduct>;
type InvertedIndex = InvertedIndexBase<PlainDS>;

#[derive(Parser, Debug)]
#[clap(about = "SEISMIC profiling with original evaluator scoring (matches perf_inverted_index)")]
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

    #[clap(long, default_value_t = 5)]
    query_cut: usize,

    #[clap(long, default_value_t = 0.9)]
    heap_factor: f32,

    #[clap(short, long, action)]
    #[arg(default_value_t = true)]
    first_sorted: bool,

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

fn main() {
    let args = Args::parse();

    eprintln!("Loading index: {}", args.index_file);
    let index: InvertedIndex = InvertedIndex::load_index(&args.index_file)
        .unwrap_or_else(|err| panic!("Failed to load index: {err:?}"));
    eprintln!("  {} docs, {} PLs", index.len(), index.n_posting_lists());

    eprintln!("Loading queries: {}", args.query_file);
    let queries: PlainDS = read_seismic_format(&args.query_file).unwrap();
    let n_queries = cmp::min(args.n_queries, queries.len());

    let gt = load_gt(&args.gt, args.k);
    eprintln!("GT: {} queries", gt.len());

    // Warmup
    for qi in 0..args.warmup.min(queries.len()) {
        let qv = queries.get(qi as u64);
        let qcomps = qv.components();
        let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
        let query_view = SparseVectorView::new(qcomps, &qvals);
        let _ = index.search(query_view, args.k, args.query_cut, args.heap_factor, 0, args.first_sorted);
    }

    // Benchmark: time search() calls (evaluator scoring, same as perf_inverted_index)
    let mut latencies = Vec::with_capacity(n_queries);
    let mut recall_sum = 0.0f64;
    let mut recall_count = 0usize;

    for qi in 0..n_queries {
        let qv = queries.get(qi as u64);
        let qcomps = qv.components();
        let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
        let query_view = SparseVectorView::new(qcomps, &qvals);

        let t = Instant::now();
        let results = index.search(query_view, args.k, args.query_cut, args.heap_factor, 0, args.first_sorted);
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

    // Counting pass: collect profiling metrics using building blocks
    // This simulates what search() does internally but only counts, no scoring.
    let n_pls = index.n_posting_lists();
    let mut sum_summaries = 0usize;
    let mut sum_blocks_entered = 0usize;
    let mut sum_blocks_pruned = 0usize;
    let mut sum_docs = 0usize;

    for qi in 0..n_queries {
        let qv = queries.get(qi as u64);
        let qcomps: Vec<u16> = qv.components().to_vec();
        let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
        let query_view = SparseVectorView::new(&qcomps, &qvals);

        let term_vals: Vec<(u16, f32)> = qcomps.iter()
            .zip(qvals.iter())
            .map(|(&c, &v)| (c, v))
            .k_largest_by(args.query_cut, |a, b| a.1.total_cmp(&b.1))
            .collect();

        // We can't know the exact threshold without re-running the search,
        // but we can count total summaries and estimate blocks entered from
        // the actual search results (docs scored = docs in results file).
        // For now, count summaries across all PLs.
        for &(comp, _) in &term_vals {
            let pl_idx = comp as usize;
            if pl_idx >= n_pls { continue; }
            let dots = index.posting_list_distances(pl_idx, &query_view);
            sum_summaries += dots.len();
        }
    }
    // Docs scored: we don't have this from search() directly, use k as lower bound
    // Actually we know from the recall computation that search returns exactly k docs.

    latencies.sort();
    let recall = recall_sum / recall_count.max(1) as f64;
    let avg = latencies.iter().sum::<u128>() / n_queries as u128;
    let p50 = latencies[n_queries / 2];
    let p95 = latencies[n_queries * 95 / 100];
    let nq = n_queries as f64;

    println!("┌─ qc={} hf={:.2} (evaluator scoring) ───────────────────────────────────────┐", args.query_cut, args.heap_factor);
    println!("│ Recall: {:.4}   Avg: {}μs   P50: {}μs   P95: {}μs{:>20}│",
        recall, avg, p50, p95, "");
    println!("│{:>76}│", "");
    println!("│ Profiling metrics:{:>58}│", "");
    println!("│   summaries computed: {:<54}│", format!("{:.0}", sum_summaries as f64 / nq));
    println!("│   (blocks entered/pruned not available from opaque search()){:>16}│", "");
    println!("│   scoring: evaluator (same as perf_inverted_index){:>25}│", "");
    println!("└──────────────────────────────────────────────────────────────────────────────┘");
}
