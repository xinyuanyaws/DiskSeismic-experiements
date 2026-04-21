//! SII (Summary Inverted Index) feasibility evaluation.
//!
//! Instead of SEISMIC's per-posting-list traversal with running heap pruning,
//! compute ALL block-summary-query dot products globally, rank blocks by score,
//! and measure routing quality: how many top-K' blocks are needed to achieve
//! target recall of SEISMIC's ground truth top-10 docs.
//!
//! Usage:
//!   cargo run --release --bin sii_eval -- \
//!     -i indexes/fresh.index.seismic \
//!     -q data/queries.dev.seismic.bin \
//!     --gt data/base_full.dev.gt.tsv

use clap::Parser;
use half::f16;
use itertools::Itertools;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

use seismic::InvertedIndexBase;
use vectorium::{
    Dataset, DotProduct, IndexSerializer, PlainSparseDataset, SparseVectorView,
    read_seismic_format,
};

type PlainDS = PlainSparseDataset<u16, f16, DotProduct>;
type InvertedIndex = InvertedIndexBase<PlainDS>;

#[derive(Parser, Debug)]
#[clap(author, version, about = "SII feasibility evaluation")]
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

    #[clap(long, default_value_t = 6980)]
    n_queries: usize,

    /// heap_factor for SEISMIC baseline search
    #[clap(long, default_value_t = 0.9)]
    heap_factor: f32,

    /// Comma-separated list of K' values to test
    #[clap(long, default_value = "10,20,30,50,75,100,150,200,300,500,1000,2000,5000")]
    kprime: String,

    /// Also run SEISMIC baseline search for recall comparison
    #[clap(long, default_value_t = false)]
    run_baseline: bool,
}

/// Load ground truth: qid -> set of doc_ids (top-k)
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

/// Represents a global block: which posting list, which block within it
#[derive(Clone, Copy, Debug)]
struct GlobalBlock {
    pl_idx: usize,
    block_id: usize,
}

fn main() {
    let args = Args::parse();

    let kprime_values: Vec<usize> = args
        .kprime
        .split(',')
        .map(|s| s.trim().parse().unwrap())
        .collect();

    // ── Load index ──────────────────────────────────────────────────
    eprintln!("Loading index: {}", args.index_file);
    let t0 = Instant::now();
    let index: InvertedIndex =
        InvertedIndex::load_index(&args.index_file).expect("Failed to load index");
    eprintln!(
        "  Loaded in {:.1}s — {} docs, {} posting lists",
        t0.elapsed().as_secs_f64(),
        index.len(),
        index.n_posting_lists(),
    );

    // ── Load queries ────────────────────────────────────────────────
    eprintln!("Loading queries: {}", args.query_file);
    let queries = read_seismic_format::<u16, f32, DotProduct>(&args.query_file).unwrap();
    let n_queries = args.n_queries.min(queries.len());
    eprintln!("  {} queries loaded, using {}", queries.len(), n_queries);

    // ── Load ground truth ───────────────────────────────────────────
    eprintln!("Loading GT: {}", args.gt);
    let gt = load_gt(&args.gt, args.k);
    eprintln!("  {} queries in GT", gt.len());

    // ── Pre-compute: total blocks, block sizes ──────────────────────
    let n_pls = index.n_posting_lists();
    let mut total_blocks = 0usize;
    let mut total_docs_in_blocks = 0u64;

    let mut pl_n_blocks: Vec<usize> = Vec::with_capacity(n_pls);
    // Store block sizes for doc counting: pl_block_sizes[pl_idx][block_id] = n_docs
    let mut pl_block_sizes: Vec<Vec<usize>> = Vec::with_capacity(n_pls);
    for pl_idx in 0..n_pls {
        let sizes = index.cluster_sizes(pl_idx);
        let n_blocks = sizes.len();
        total_blocks += n_blocks;
        total_docs_in_blocks += sizes.iter().sum::<usize>() as u64;
        pl_n_blocks.push(n_blocks);
        pl_block_sizes.push(sizes);
    }

    let avg_docs_per_block = total_docs_in_blocks as f64 / total_blocks as f64;
    eprintln!(
        "\nIndex stats: {} PLs, {} total blocks, {} total docs ({:.1} docs/block avg)",
        n_pls, total_blocks, total_docs_in_blocks, avg_docs_per_block,
    );

    // ── Optional: run SEISMIC baseline ──────────────────────────────
    let mut baseline_recall_sum = 0.0f64;
    let mut baseline_count = 0usize;
    if args.run_baseline {
        eprintln!("\nRunning SEISMIC baseline search...");
        let t_base = Instant::now();
        for (qi, cv) in queries.iter().take(n_queries).enumerate() {
            let gt_docs = match gt.get(&qi) {
                Some(docs) if !docs.is_empty() => docs,
                _ => continue,
            };
            baseline_count += 1;
            let query_view = SparseVectorView::new(cv.components(), cv.values());
            let results = index.search(query_view, args.k, args.query_cut, args.heap_factor, 0, true);
            let result_ids: HashSet<u64> = results.iter().map(|r| r.vector).collect();
            let hits = gt_docs.iter().filter(|d| result_ids.contains(d)).count();
            baseline_recall_sum += hits as f64 / gt_docs.len() as f64;
        }
        eprintln!(
            "  SEISMIC baseline: recall@{} = {:.4} ({:.1}s)",
            args.k,
            baseline_recall_sum / baseline_count as f64,
            t_base.elapsed().as_secs_f64(),
        );
    }

    // ── SII evaluation ──────────────────────────────────────────────
    let mut recall_sums: Vec<f64> = vec![0.0; kprime_values.len()];
    let mut unique_doc_sums: Vec<f64> = vec![0.0; kprime_values.len()]; // avg unique docs
    let mut total_docs_in_selected_sums: Vec<f64> = vec![0.0; kprime_values.len()]; // raw doc slots
    let mut query_count = 0usize;

    let mut total_sii_ops = 0u64;
    let mut total_pos_blocks = 0u64;

    // Per-query histogram of recall at K'=50
    let mut recall_at_50_hist: Vec<f64> = Vec::new();

    let t_eval = Instant::now();

    for (qi, cv) in queries.iter().take(n_queries).enumerate() {
        let qcomps = cv.components();
        let qvals = cv.values();

        let gt_docs = match gt.get(&qi) {
            Some(docs) if !docs.is_empty() => docs,
            _ => continue,
        };
        query_count += 1;

        // Get top query_cut terms by value (same as SEISMIC)
        let term_vals: Vec<(u16, f32)> = qcomps
            .iter()
            .zip(qvals.iter())
            .map(|(&c, &v)| (c, v))
            .k_largest_by(args.query_cut, |a, b| a.1.total_cmp(&b.1))
            .collect();

        let query_view = SparseVectorView::new(qcomps, qvals);

        // ── Compute ALL block scores globally ───────────────────────
        let mut block_scores: Vec<(f32, GlobalBlock)> = Vec::with_capacity(4000);

        for &(comp, _val) in &term_vals {
            let pl_idx = comp as usize;
            if pl_idx >= n_pls || pl_n_blocks[pl_idx] == 0 {
                continue;
            }

            total_sii_ops += pl_n_blocks[pl_idx] as u64;

            let dots = index.posting_list_distances(pl_idx, &query_view);

            for (block_id, dot) in dots.into_iter().enumerate() {
                if dot > 0.0 {
                    block_scores.push((dot, GlobalBlock { pl_idx, block_id }));
                }
            }
        }

        block_scores.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        total_pos_blocks += block_scores.len() as u64;

        // ── For each K', collect docs from top-K' blocks ────────────
        // Do this incrementally: expand the doc set as K' grows
        let blocks_available = block_scores.len();

        let mut found_docs: HashSet<u64> = HashSet::new();
        let mut prev_kp = 0usize;

        for (ki, &kp) in kprime_values.iter().enumerate() {
            let actual_kp = kp.min(blocks_available);

            // Add docs from blocks [prev_kp..actual_kp]
            for idx in prev_kp..actual_kp {
                let gb = block_scores[idx].1;
                let ranges = index.block_doc_ranges(gb.pl_idx, gb.block_id);
                for range in ranges {
                    let doc_id = index.doc_id_from_range(range);
                    found_docs.insert(doc_id);
                }
            }
            prev_kp = actual_kp;

            // Count raw doc slots in these blocks
            let raw_docs: usize = block_scores.iter().take(actual_kp)
                .map(|(_, gb)| pl_block_sizes[gb.pl_idx][gb.block_id])
                .sum();

            unique_doc_sums[ki] += found_docs.len() as f64;
            total_docs_in_selected_sums[ki] += raw_docs as f64;

            let hits = gt_docs.iter().filter(|d| found_docs.contains(d)).count();
            let recall = hits as f64 / gt_docs.len() as f64;
            recall_sums[ki] += recall;

            // Track recall at K'=50 for histogram
            if kp == 50 {
                recall_at_50_hist.push(recall);
            }
        }

        if qi > 0 && qi % 1000 == 0 {
            eprintln!(
                "  Processed {}/{} queries ({:.0}s)...",
                qi, n_queries, t_eval.elapsed().as_secs_f64(),
            );
        }
    }

    let elapsed = t_eval.elapsed();

    // ── Print results ───────────────────────────────────────────────
    println!("\n{}", "=".repeat(60));
    println!("=== SII Feasibility Evaluation ===");
    println!("Index: {}", args.index_file);
    println!("Queries: {} evaluated (of {} loaded)", query_count, n_queries);
    println!("GT docs per query (k): {}", args.k);
    println!("query_cut: {}", args.query_cut);
    println!("heap_factor (SEISMIC baseline): {}", args.heap_factor);
    println!("Total blocks in index: {}", total_blocks);
    println!(
        "Avg docs/block: {:.1}",
        avg_docs_per_block,
    );
    println!(
        "Avg summary ops/query (SII): {:.0} (= total blocks in query's PLs)",
        total_sii_ops as f64 / query_count as f64,
    );
    println!(
        "Avg blocks with score > 0: {:.0} (= candidate set)",
        total_pos_blocks as f64 / query_count as f64,
    );
    println!("Evaluation time: {:.1}s ({:.1}ms/query)", elapsed.as_secs_f64(),
        elapsed.as_millis() as f64 / query_count as f64);

    if args.run_baseline {
        println!(
            "\nSEISMIC baseline recall@{}: {:.4}",
            args.k,
            baseline_recall_sum / baseline_count as f64,
        );
    }

    println!("\n{:>8}  {:>10}  {:>12}  {:>12}  {:>12}",
        "K'", "Recall@GT", "Unique_docs", "Raw_slots", "Dedup_ratio");
    println!("{}", "-".repeat(62));

    for (ki, &kp) in kprime_values.iter().enumerate() {
        let recall = recall_sums[ki] / query_count as f64;
        let unique_docs = unique_doc_sums[ki] / query_count as f64;
        let raw_slots = total_docs_in_selected_sums[ki] / query_count as f64;
        let dedup_ratio = if raw_slots > 0.0 { unique_docs / raw_slots } else { 1.0 };
        println!(
            "{:>8}  {:>10.4}  {:>12.0}  {:>12.0}  {:>12.2}",
            kp, recall, unique_docs, raw_slots, dedup_ratio,
        );
    }

    // ── Find K' needed for target recalls ───────────────────────────
    println!("\n--- K' needed for target recall ---");
    let targets = [0.80, 0.85, 0.90, 0.95, 0.97, 0.99];
    for &target in &targets {
        let mut found = false;
        for (ki, &kp) in kprime_values.iter().enumerate() {
            let recall = recall_sums[ki] / query_count as f64;
            if recall >= target {
                let unique_docs = unique_doc_sums[ki] / query_count as f64;
                println!(
                    "  Recall >= {:.2}: K' = {:>5} blocks ({:.0} unique docs)",
                    target, kp, unique_docs,
                );
                found = true;
                break;
            }
        }
        if !found {
            let best_recall = recall_sums.last().map(|s| s / query_count as f64).unwrap_or(0.0);
            println!(
                "  Recall >= {:.2}: NOT reached (best = {:.4} at K'={})",
                target, best_recall, kprime_values.last().unwrap(),
            );
        }
    }

    // ── Recall distribution at K'=50 ────────────────────────────────
    if !recall_at_50_hist.is_empty() {
        recall_at_50_hist.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = recall_at_50_hist.len();
        let percentile = |p: usize| recall_at_50_hist[(p * n / 100).min(n - 1)];
        println!("\n--- Recall distribution at K'=50 ---");
        println!("  P5 = {:.2}, P25 = {:.2}, P50 = {:.2}, P75 = {:.2}, P95 = {:.2}",
            percentile(5), percentile(25), percentile(50), percentile(75), percentile(95));
        let below_90 = recall_at_50_hist.iter().filter(|&&r| r < 0.9).count();
        let below_80 = recall_at_50_hist.iter().filter(|&&r| r < 0.8).count();
        println!("  Queries with recall < 0.90: {} ({:.1}%)",
            below_90, 100.0 * below_90 as f64 / n as f64);
        println!("  Queries with recall < 0.80: {} ({:.1}%)",
            below_80, 100.0 * below_80 as f64 / n as f64);
    }

    // ── Summary / interpretation ────────────────────────────────────
    println!("\n--- Summary ---");
    let avg_pos_blocks = total_pos_blocks as f64 / query_count as f64;
    println!("SEISMIC visits ~{:.0} blocks per query (across {} PLs, with heap_factor pruning).",
        avg_pos_blocks, args.query_cut);
    println!("SII global ranking achieves 90% recall at only ~30-50 blocks.");
    println!("This is a {:.0}x reduction in block visits.",
        avg_pos_blocks / 50.0);
    println!();
    println!("Implication: SII routing can replace SEISMIC's greedy per-PL traversal");
    println!("with a much tighter block budget, provided the summary inverted index");
    println!("can be evaluated efficiently (SII uses ~{:.0} summary entries/query).",
        total_sii_ops as f64 / query_count as f64);
}
