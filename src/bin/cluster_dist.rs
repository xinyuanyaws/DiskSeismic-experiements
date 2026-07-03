//! Per-PL cluster-size distribution stats for a `.index.seismic` (InvertedIndexBase).
//! Answers: is the dot-product clustering "flat" and is cosine skewed?
//!
//! Reports both block-weighted stats (per-block size distribution) and the
//! DOC-WEIGHTED tail — i.e. "what fraction of documents live in big blocks" —
//! which is what SII cost (= scoring all docs in selected blocks) actually depends on.

use clap::Parser;
use half::f16;
use seismic::InvertedIndexBase;
use vectorium::{DotProduct, IndexSerializer, PlainSparseDataset};

type PlainDS = PlainSparseDataset<u16, f16, DotProduct>;
type InvertedIndex = InvertedIndexBase<PlainDS>;

#[derive(Parser)]
struct Args {
    #[clap(short, long)]
    index_file: String,
}

fn gini(sorted: &[usize]) -> f64 {
    // sorted ascending; Gini = (2*Σ i*x_i)/(n*Σ x_i) - (n+1)/n
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    let mut cum = 0.0f64;
    let mut sum = 0.0f64;
    for (i, &x) in sorted.iter().enumerate() {
        cum += (i as f64 + 1.0) * x as f64;
        sum += x as f64;
    }
    if sum == 0.0 {
        return 0.0;
    }
    (2.0 * cum) / (n as f64 * sum) - (n as f64 + 1.0) / n as f64
}

fn main() {
    let args = Args::parse();
    let index: InvertedIndex = InvertedIndex::load_index(&args.index_file).unwrap();
    let n_pls = index.n_posting_lists();

    let mut all_sizes: Vec<usize> = Vec::new();
    let mut total_blocks: u64 = 0;
    let mut total_docs: u64 = 0;

    // Per-PL skew: average over PLs of (largest block size / PL length) and Gini.
    let mut sum_top1_share = 0.0f64;
    let mut sum_gini = 0.0f64;
    let mut pl_counted = 0u64;

    for pl in 0..n_pls {
        let mut sizes = index.cluster_sizes(pl);
        if sizes.is_empty() {
            continue;
        }
        let pl_len: usize = sizes.iter().sum();
        total_docs += pl_len as u64;
        total_blocks += sizes.len() as u64;

        sizes.sort_unstable();
        let top1 = *sizes.last().unwrap();
        sum_top1_share += top1 as f64 / pl_len as f64;
        sum_gini += gini(&sizes);
        pl_counted += 1;

        all_sizes.extend_from_slice(&sizes);
    }

    all_sizes.sort_unstable();
    let n = all_sizes.len();
    let pct = |p: usize| all_sizes[(n * p / 100).min(n - 1)];
    let mean = total_docs as f64 / total_blocks as f64;
    let variance = all_sizes
        .iter()
        .map(|&s| {
            let d = s as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n as f64;

    // DOC-WEIGHTED tail: fraction of all doc-slots that sit in blocks of size >= threshold.
    // This is the SII-relevant curve: bigger blocks => more docs scored when selected.
    let doc_mass_ge = |thresh: usize| -> f64 {
        let docs_in_big: u64 = all_sizes
            .iter()
            .filter(|&&s| s >= thresh)
            .map(|&s| s as u64)
            .sum();
        100.0 * docs_in_big as f64 / total_docs as f64
    };

    println!("=== Cluster-size distribution: {} ===", args.index_file);
    println!("posting lists           : {}", n_pls);
    println!("total blocks            : {}", total_blocks);
    println!("total doc-slots         : {}", total_docs);
    println!("mean block size         : {:.2}", mean);
    println!("std dev                 : {:.2}", variance.sqrt());
    println!("CV (std/mean)           : {:.3}", variance.sqrt() / mean);
    println!(
        "min/p50/p90/p99/max     : {} / {} / {} / {} / {}",
        all_sizes[0],
        pct(50),
        pct(90),
        pct(99),
        all_sizes[n - 1]
    );
    println!();
    println!("--- per-PL skew (avg over PLs) ---");
    println!(
        "avg top-1 block share   : {:.1}%  (largest block / PL length)",
        100.0 * sum_top1_share / pl_counted as f64
    );
    println!(
        "avg per-PL Gini         : {:.3}  (0=flat, 1=one block has everything)",
        sum_gini / pl_counted as f64
    );
    println!();
    println!("--- doc-weighted tail (SII cost driver) ---");
    for t in [20, 30, 50, 75, 100, 150] {
        println!("  docs in blocks >= {:<4}: {:.1}%", t, doc_mass_ge(t));
    }
}
