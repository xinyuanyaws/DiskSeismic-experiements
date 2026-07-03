//! Profile SEISMIC docs-scored-per-query across the exp1 config grid.
//! Uses search_ee_stats with M=usize::MAX, alpha=0.0, first_sorted=false
//! (no early exit, natural block order) — identical scoring + traversal
//! to vanilla search() as used in exp1, but tracks docs_scored.

use clap::Parser;
use std::collections::{HashMap, HashSet};

use half::f16;
use seismic::InvertedIndexBase;
use vectorium::{
    Dataset, DotProduct, PlainSparseDataset, SparseVectorView,
    IndexSerializer, read_seismic_format,
};

type PlainDS = PlainSparseDataset<u16, f16, DotProduct>;
type InvertedIndex = InvertedIndexBase<PlainDS>;

#[derive(Parser)]
#[clap(about = "Profile SEISMIC docs/query across qc x hf grid")]
struct Args {
    #[clap(short, long)]
    index_file: String,

    #[clap(short, long)]
    query_file: String,

    #[clap(long)]
    gt: String,

    #[clap(short, long, default_value_t = 10)]
    k: usize,

    #[clap(long, default_value = "3,4,5,6,7,8,9,10")]
    query_cuts: String,

    #[clap(long, default_value = "0.70,0.75,0.80,0.85,0.90,0.95,1.00,1.05,1.10")]
    heap_factors: String,

    #[clap(long, default_value_t = 6980)]
    n_queries: usize,

    /// Sort the first posting list's blocks best-first. exp1's RAM run
    /// (bench_ram_baseline.sh) passed --first-sorted, so this defaults true
    /// to match it. Set false for natural-order traversal.
    #[clap(long, action = clap::ArgAction::Set, default_value_t = true)]
    first_sorted: bool,

    #[clap(long, default_value = "/tmp/seismic_docs_profile.csv")]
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

fn main() {
    let args = Args::parse();
    let query_cuts: Vec<usize> = args.query_cuts.split(',').map(|s| s.trim().parse().unwrap()).collect();
    let heap_factors: Vec<f32> = args.heap_factors.split(',').map(|s| s.trim().parse().unwrap()).collect();

    eprintln!("Loading index: {}", args.index_file);
    let index: InvertedIndex = InvertedIndex::load_index(&args.index_file).unwrap();
    eprintln!("  {} docs, {} PLs", index.len(), index.n_posting_lists());

    eprintln!("Loading queries: {}", args.query_file);
    let queries: PlainDS = read_seismic_format(&args.query_file).unwrap();
    let n_queries = args.n_queries.min(queries.len());

    let gt = load_gt(&args.gt, args.k);
    eprintln!("GT: {} queries\n", gt.len());

    let mut csv_lines: Vec<String> =
        vec!["method,query_cut,heap_factor,recall,docs_scored_per_query,blocks_visited_per_query,first_sorted".to_string()];

    println!("{:<8} {:<4} {:<6} {:<10} {:<14} {:<14}",
        "method", "qc", "hf", "recall", "docs/query", "blocks/query");

    for &qc in &query_cuts {
        for &hf in &heap_factors {
            let mut recall_sum = 0.0f64;
            let mut recall_count = 0usize;
            let mut total_docs = 0u64;
            let mut total_blocks = 0u64;

            for qi in 0..n_queries {
                let qv = queries.get(qi as u64);
                let qcomps: Vec<u16> = qv.components().to_vec();
                let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
                let query_view = SparseVectorView::new(&qcomps, &qvals);

                // M=usize::MAX, alpha=0.0, adaptive=false → no early exit.
                // first_sorted honored (sort_and_search_ee_stats for term 0),
                // so this is traversal-identical to search(first_sorted).
                let (results, stats) = index.search_ee_stats(
                    query_view, args.k, qc, hf, 0, args.first_sorted,
                    usize::MAX, 0.0, false,
                );

                total_docs += stats.docs_scored as u64;
                total_blocks += stats.visited_blocks as u64;

                if let Some(gt_set) = gt.get(&qi) {
                    let res_set: HashSet<u64> =
                        results.iter().map(|s| s.vector as u64).collect();
                    let hits = gt_set.iter().filter(|d| res_set.contains(d)).count();
                    let denom = args.k.min(gt_set.len());
                    if denom > 0 {
                        recall_sum += hits as f64 / denom as f64;
                        recall_count += 1;
                    }
                }
            }

            let recall = recall_sum / recall_count.max(1) as f64;
            let docs_per_q = total_docs as f64 / n_queries as f64;
            let blocks_per_q = total_blocks as f64 / n_queries as f64;

            println!("{:<8} {:<4} {:<6.2} {:<10.4} {:<14.0} {:<14.0}",
                "seismic", qc, hf, recall, docs_per_q, blocks_per_q);
            csv_lines.push(format!("seismic,{},{:.2},{:.6},{:.1},{:.1},{}",
                qc, hf, recall, docs_per_q, blocks_per_q, args.first_sorted));
        }
    }

    std::fs::write(&args.output_csv, csv_lines.join("\n")).unwrap();
    eprintln!("\nResults saved to: {}", args.output_csv);
}
