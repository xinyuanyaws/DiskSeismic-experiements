//! Page-cache residency sweep: measure latency as a function of
//! what percentage of the forward index is in RAM (page cache).
//!
//! For each target residency X% and each query:
//! 1. Drop all page caches (requires sudo)
//! 2. Touch X% of randomly-selected FI pages with MADV_RANDOM (no readahead)
//! 3. Run ONE query (with MADV_NORMAL for realistic readahead during the query)
//! 4. Record the query latency
//!
//! This per-query eviction gives clean, uncontaminated measurements at each
//! residency level. Slow (~6s per query for cache drop+warm) but accurate.

use clap::Parser;
use half::f16;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::time::Instant;

use vectorium::{Dataset, DotProduct, IndexSerializer, read_seismic_format};

use seismic::InvertedIndexBase;
use seismic::inverted_index::{DocIdLookup, MmapForwardIndex};

type PlainDS = vectorium::PlainSparseDataset<u16, f16, DotProduct>;
type InvertedIndex = InvertedIndexBase<PlainDS>;

#[derive(Parser)]
struct Args {
    #[clap(short, long)]
    index_file: String,

    #[clap(short, long)]
    query_file: String,

    /// Path for flat forward index file (created if missing)
    #[clap(long, default_value = "/tmp/forward_index.flat")]
    flat_fi_path: String,

    #[clap(short, long, default_value_t = 10)]
    k: usize,

    #[clap(long, default_value_t = 10)]
    query_cut: usize,

    #[clap(long, default_value_t = 0.9)]
    heap_factor: f32,

    #[clap(long, default_value_t = 15)]
    ee_m: usize,

    #[clap(long, default_value_t = 0.7)]
    ee_alpha: f32,

    /// CDC T (top components per doc). 0 to skip CDC benchmark.
    #[clap(long, default_value_t = 48)]
    cdc_t: usize,

    /// CDC reject ratio
    #[clap(long, default_value_t = 0.7)]
    cdc_ratio: f32,

    /// Number of queries per residency point (each gets fresh cache state)
    #[clap(long, default_value_t = 30)]
    n_queries: usize,

    /// Residency sweep points (comma-separated percentages)
    #[clap(long, default_value = "0,5,10,20,30,40,50,60,70,80,90,95,100")]
    sweep: String,

    /// Random seed for page shuffling
    #[clap(long, default_value_t = 42)]
    seed: u64,
}

fn percentile(sorted: &[u128], p: usize) -> u128 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (sorted.len() * p / 100).min(sorted.len() - 1);
    sorted[idx]
}

fn main() {
    let args = Args::parse();

    let sweep_points: Vec<f64> = args
        .sweep
        .split(',')
        .map(|s| s.trim().parse::<f64>().expect("invalid sweep point"))
        .collect();

    eprintln!("Loading index: {}", args.index_file);
    let index: InvertedIndex = InvertedIndex::load_index(&args.index_file).unwrap();
    eprintln!("Index: {} PLs, {} docs", index.n_posting_lists(), index.len());

    // Create flat FI if missing
    if !std::path::Path::new(&args.flat_fi_path).exists() {
        eprintln!("Creating flat forward index at {}...", args.flat_fi_path);
        index.dump_forward_index(&args.flat_fi_path).unwrap();
    }
    let mmap_fi = MmapForwardIndex::open(&args.flat_fi_path).unwrap();
    let n_pages = mmap_fi.page_count();
    eprintln!(
        "Mmap FI: {:.1} GB, {} pages",
        mmap_fi.mmap_len() as f64 / 1e9,
        n_pages,
    );

    let queries: PlainDS = read_seismic_format(&args.query_file).unwrap();
    let n_queries = args.n_queries.min(queries.len());
    eprintln!("Queries: {} available, {} per sweep point", queries.len(), n_queries);

    // Build CDC codes + DocIdLookup
    let (cdc, doc_id_lookup) = if args.cdc_t > 0 {
        eprintln!("Building CDC codes (T={})...", args.cdc_t);
        let cdc = index.build_cdc_codes(args.cdc_t);
        eprintln!("Building DocIdLookup...");
        let lookup = index.build_doc_id_lookup(7);
        (Some(cdc), Some(lookup))
    } else {
        (None, None)
    };

    // Pre-shuffle page indices (deterministic with seed)
    let mut rng = ChaCha8Rng::seed_from_u64(args.seed);
    let mut page_order: Vec<usize> = (0..n_pages).collect();
    page_order.shuffle(&mut rng);

    let total_points = sweep_points.len();
    let total_queries = total_points * n_queries * 2; // ×2 for baseline+CDC
    eprintln!(
        "Will run {} sweep points × {} queries × 2 modes = {} total queries",
        total_points, n_queries, total_queries
    );
    eprintln!("Estimated time: ~{:.0} minutes (drop_caches ~6s per query)\n",
        total_queries as f64 * 6.5 / 60.0);

    // Print header
    println!(
        "{:>6} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "pct", "bl_avg", "bl_p50", "bl_p95", "cdc_avg", "cdc_p50", "cdc_p95"
    );

    for (pi, &target_pct) in sweep_points.iter().enumerate() {
        // --- Baseline (mmap, no CDC) ---
        let mut bl_latencies = Vec::with_capacity(n_queries);
        for qi in 0..n_queries {
            // Fresh cache state for EACH query
            mmap_fi.set_residency(target_pct, &page_order);

            let qv = queries.get(qi as u64);
            let qcomps = qv.components();
            let qvals_f32: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
            let t = Instant::now();
            let _ = index.search_mmap(
                qcomps,
                &qvals_f32,
                args.k,
                args.query_cut,
                args.heap_factor,
                args.ee_m,
                args.ee_alpha,
                false,
                true,
                &mmap_fi,
            );
            bl_latencies.push(t.elapsed().as_micros());
        }
        bl_latencies.sort();

        // --- CDC (mmap + CDC pre-filter) ---
        let mut cdc_latencies = Vec::with_capacity(n_queries);
        if let (Some(cdc_codes), Some(lookup)) = (&cdc, &doc_id_lookup) {
            for qi in 0..n_queries {
                // Fresh cache state for EACH query
                mmap_fi.set_residency(target_pct, &page_order);

                let qv = queries.get(qi as u64);
                let qcomps = qv.components();
                let qvals_f32: Vec<f32> =
                    qv.values().iter().map(|v| f16::to_f32(*v)).collect();
                let t = Instant::now();
                let _ = index.search_mmap_cdc(
                    qcomps,
                    &qvals_f32,
                    args.k,
                    args.query_cut,
                    args.heap_factor,
                    args.ee_m,
                    args.ee_alpha,
                    true,
                    &mmap_fi,
                    cdc_codes,
                    lookup,
                    args.cdc_ratio,
                );
                cdc_latencies.push(t.elapsed().as_micros());
            }
            cdc_latencies.sort();
        }

        let bl_avg = bl_latencies.iter().sum::<u128>() / n_queries as u128;
        let bl_p50 = percentile(&bl_latencies, 50);
        let bl_p95 = percentile(&bl_latencies, 95);

        let (cdc_avg, cdc_p50, cdc_p95) = if !cdc_latencies.is_empty() {
            (
                cdc_latencies.iter().sum::<u128>() / n_queries as u128,
                percentile(&cdc_latencies, 50),
                percentile(&cdc_latencies, 95),
            )
        } else {
            (0, 0, 0)
        };

        println!(
            "{:>5.0}% {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
            target_pct, bl_avg, bl_p50, bl_p95, cdc_avg, cdc_p50, cdc_p95
        );

        eprintln!(
            "  [{}/{}] {:.0}% done",
            pi + 1,
            total_points,
            100.0 * (pi + 1) as f64 / total_points as f64
        );
    }
}
