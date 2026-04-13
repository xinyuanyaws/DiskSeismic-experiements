//! Disk-resident forward index simulation.
//! Loads index (summaries+postings in RAM), mmaps forward index from disk.
//! Uses madvise(WILLNEED) for prefetch, MADV_DONTNEED to simulate cold cache.

use std::cmp;
use std::fs::File;
use std::io::Write;
use std::time::Instant;

use clap::Parser;

use seismic::InvertedIndexBase;
use seismic::inverted_index::MmapForwardIndex;

use vectorium::{
    Dataset, Distance, DotProduct, PlainSparseDataset, SpaceUsage,
    read_seismic_format, IndexSerializer,
};

type DS = PlainSparseDataset<u16, half::f16, DotProduct>;

#[derive(Parser, Debug)]
#[clap(author, version, about = "Disk-resident search simulation")]
struct Args {
    #[clap(short, long)]
    index_file: String,

    #[clap(short, long)]
    query_file: String,

    #[clap(short, long)]
    output_path: Option<String>,

    #[clap(long, default_value_t = 1000)]
    n_queries: usize,

    #[clap(short, long, default_value_t = 10)]
    k: usize,

    #[clap(long, default_value_t = 10)]
    query_cut: usize,

    #[clap(long, default_value_t = 0.9)]
    heap_factor: f32,

    #[clap(short, long, default_value_t = false)]
    first_sorted: bool,

    /// Early exit "M,alpha" (e.g. "15,0.7"). If not set, uses M=block_size (no EE).
    #[clap(long)]
    early_exit: Option<String>,

    #[clap(long, default_value_t = false)]
    adaptive_m: bool,

    /// Path for flat forward index file (will be created if missing).
    #[clap(long, default_value = "/tmp/forward_index.flat")]
    flat_fi_path: String,

    /// Evict mmap pages between queries to simulate cold SSD.
    #[clap(long, default_value_t = false)]
    cold: bool,

    /// Number of warmup queries before timing.
    #[clap(long, default_value_t = 100)]
    warmup: usize,

}

fn main() {
    let args = Args::parse();

    let (early_exit_m, early_exit_alpha) = if let Some(ref ee) = args.early_exit {
        let parts: Vec<&str> = ee.split(',').collect();
        assert!(parts.len() == 2, "early_exit format: M,alpha");
        (
            parts[0].parse::<usize>().expect("invalid M"),
            parts[1].parse::<f32>().expect("invalid alpha"),
        )
    } else {
        (usize::MAX, 0.0)
    };

    println!("Loading index: {}", args.index_file);
    let inverted_index: InvertedIndexBase<DS> =
        InvertedIndexBase::load_index(&args.index_file)
            .unwrap_or_else(|err| panic!("Failed to load index: {err:?}"));

    // Create or load flat forward index
    if !std::path::Path::new(&args.flat_fi_path).exists() {
        println!("Creating flat forward index at {}...", args.flat_fi_path);
        inverted_index
            .dump_forward_index(&args.flat_fi_path)
            .expect("Failed to dump forward index");
    } else {
        println!("Using existing flat forward index: {}", args.flat_fi_path);
    }

    let mmap_fi = MmapForwardIndex::open(&args.flat_fi_path)
        .expect("Failed to open mmap forward index");

    let queries = read_seismic_format::<u16, f32, DotProduct>(&args.query_file).unwrap();
    let n_queries = cmp::min(args.n_queries, queries.len());

    println!("\n=== Configuration ===");
    println!("  k={}, query_cut={}, heap_factor={}", args.k, args.query_cut, args.heap_factor);
    println!("  early_exit: M={}, alpha={}, adaptive_m={}", early_exit_m, early_exit_alpha, args.adaptive_m);
    println!("  cold={}, warmup={}, n_queries={}", args.cold, args.warmup, n_queries);
    println!("  docs={}, nnz={}", inverted_index.len(), inverted_index.nnz());
    println!();

    // ── Baseline: in-RAM search (no mmap) ──
    println!("=== Baseline: in-RAM search ===");
    // Warmup
    for components_values in queries.iter().take(args.warmup) {
        let query_view = vectorium::SparseVectorView::new(
            components_values.components(),
            components_values.values(),
        );
        let _ = inverted_index.search_ee(
            query_view,
            args.k,
            args.query_cut,
            args.heap_factor,
            0,
            args.first_sorted,
            early_exit_m,
            early_exit_alpha,
            args.adaptive_m,
        );
    }
    let time = Instant::now();
    for components_values in queries.iter().take(n_queries) {
        let query_view = vectorium::SparseVectorView::new(
            components_values.components(),
            components_values.values(),
        );
        let _ = inverted_index.search_ee(
            query_view,
            args.k,
            args.query_cut,
            args.heap_factor,
            0,
            args.first_sorted,
            early_exit_m,
            early_exit_alpha,
            args.adaptive_m,
        );
    }
    let baseline_us = time.elapsed().as_micros() / n_queries as u128;
    println!("  {baseline_us} μs/query");

    // ── Mmap warm: pages already in page cache ──
    println!("\n=== Mmap warm: pages in page cache ===");
    // Warmup
    for components_values in queries.iter().take(args.warmup) {
        let _ = inverted_index.search_mmap(
            components_values.components(),
            components_values.values(),
            args.k,
            args.query_cut,
            args.heap_factor,
            early_exit_m,
            early_exit_alpha,
            args.adaptive_m,
            args.first_sorted,
            &mmap_fi,
        );
    }
    let time = Instant::now();
    for components_values in queries.iter().take(n_queries) {
        let _ = inverted_index.search_mmap(
            components_values.components(),
            components_values.values(),
            args.k,
            args.query_cut,
            args.heap_factor,
            early_exit_m,
            early_exit_alpha,
            args.adaptive_m,
            args.first_sorted,
            &mmap_fi,
        );
    }
    let warm_us = time.elapsed().as_micros() / n_queries as u128;
    println!("  {warm_us} μs/query");

    // ── Mmap cold: evict pages between queries ──
    if args.cold {
        println!("\n=== Mmap cold: MADV_DONTNEED between queries ===");
        let mut cold_latencies: Vec<u128> = Vec::with_capacity(n_queries);

        for components_values in queries.iter().take(n_queries) {
            mmap_fi.evict_all();
            let t = Instant::now();
            let _ = inverted_index.search_mmap(
                components_values.components(),
                components_values.values(),
                args.k,
                args.query_cut,
                args.heap_factor,
                early_exit_m,
                early_exit_alpha,
                args.adaptive_m,
                args.first_sorted,
                &mmap_fi,
            );
            cold_latencies.push(t.elapsed().as_micros());
        }

        cold_latencies.sort();
        let avg = cold_latencies.iter().sum::<u128>() / n_queries as u128;
        let p50 = cold_latencies[n_queries / 2];
        let p95 = cold_latencies[n_queries * 95 / 100];
        let p99 = cold_latencies[n_queries * 99 / 100];
        println!("  avg={avg}μs  p50={p50}μs  p95={p95}μs  p99={p99}μs");
    }

    // ── Verify correctness: compare mmap results with in-RAM ──
    println!("\n=== Correctness check ===");
    let mut match_count = 0usize;
    let mut total = 0usize;
    let check_n = cmp::min(100, n_queries);

    let mut mmap_results = Vec::new();
    for components_values in queries.iter().take(check_n) {
        let query_view = vectorium::SparseVectorView::new(
            components_values.components(),
            components_values.values(),
        );
        let ram_results = inverted_index.search_ee(
            query_view,
            args.k,
            args.query_cut,
            args.heap_factor,
            0,
            args.first_sorted,
            early_exit_m,
            early_exit_alpha,
            args.adaptive_m,
        );

        let mmap_result = inverted_index.search_mmap(
            components_values.components(),
            components_values.values(),
            args.k,
            args.query_cut,
            args.heap_factor,
            early_exit_m,
            early_exit_alpha,
            args.adaptive_m,
            args.first_sorted,
            &mmap_fi,
        );

        let ram_ids: std::collections::HashSet<_> = ram_results.iter().map(|s| s.vector).collect();
        let mmap_ids: std::collections::HashSet<_> = mmap_result.iter().map(|s| s.vector).collect();
        match_count += ram_ids.intersection(&mmap_ids).count();
        total += args.k;

        mmap_results.push(mmap_result);
    }
    println!("  Mmap vs RAM agreement: {match_count}/{total} ({:.1}%)", 100.0 * match_count as f64 / total as f64);

    // Write output if specified
    if let Some(output_path) = args.output_path {
        // Run full set for output
        let mut all_results = Vec::with_capacity(n_queries);
        for components_values in queries.iter().take(n_queries) {
            let result = inverted_index.search_mmap(
                components_values.components(),
                components_values.values(),
                args.k,
                args.query_cut,
                args.heap_factor,
                early_exit_m,
                early_exit_alpha,
                args.adaptive_m,
                args.first_sorted,
                &mmap_fi,
            );
            all_results.push(result);
        }

        let mut output_file = File::create(output_path).unwrap();
        for (query_id, result) in all_results.iter().enumerate() {
            for (idx, scored) in result.iter().enumerate() {
                writeln!(
                    &mut output_file,
                    "{query_id}\t{}\t{}\t{}",
                    scored.vector,
                    idx + 1,
                    scored.distance.distance(),
                )
                .unwrap();
            }
        }
    }
}
