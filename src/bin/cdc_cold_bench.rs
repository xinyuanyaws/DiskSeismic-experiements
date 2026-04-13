//! CDC benchmark: cold-cache (mmap) and warm-RAM (in-RAM) with production-quality library paths.
//!
//! Compares 4 configurations:
//! 1. Cold baseline (search_mmap, no CDC)
//! 2. Cold CDC (search_mmap_cdc)
//! 3. Warm baseline (search_ee_lookup, no CDC)
//! 4. Warm CDC (search_ee_lookup_cdc)

use clap::Parser;
use half::f16;
use std::collections::HashSet;
use std::time::Instant;

use vectorium::{Dataset, DotProduct, IndexSerializer, SparseVectorView, read_seismic_format};

use seismic::InvertedIndexBase;
use seismic::inverted_index::{DocIdLookup, MmapForwardIndex, QueryLookup};

type PlainDS = vectorium::PlainSparseDataset<u16, f16, DotProduct>;
type InvertedIndex = InvertedIndexBase<PlainDS>;

#[derive(Parser)]
struct Args {
    #[clap(short, long)]
    index_file: String,

    #[clap(short, long)]
    query_file: String,

    #[clap(long)]
    gt_file: String,

    /// Path for flat forward index file (created if missing)
    #[clap(long, default_value = "/tmp/forward_index.flat")]
    flat_fi_path: String,

    #[clap(long, default_value_t = 6980)]
    n_queries: usize,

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

    /// CDC T (top components per doc)
    #[clap(long, default_value_t = 48)]
    cdc_t: usize,

    /// CDC reject ratio
    #[clap(long, default_value_t = 0.7)]
    cdc_ratio: f32,

    /// Number of queries to run per benchmark
    #[clap(long, default_value_t = 500)]
    n_bench: usize,
}

fn load_gt(path: &str, k: usize) -> std::collections::HashMap<usize, HashSet<u64>> {
    use std::io::BufRead;
    let mut gt: std::collections::HashMap<usize, Vec<(u64, usize)>> =
        std::collections::HashMap::new();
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

fn compute_recall(
    results: &[(usize, Vec<u64>)],
    gt: &std::collections::HashMap<usize, HashSet<u64>>,
    k: usize,
) -> f64 {
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for (qi, docs) in results {
        if let Some(gt_set) = gt.get(qi) {
            let res_set: HashSet<u64> = docs.iter().cloned().collect();
            let overlap = gt_set.intersection(&res_set).count();
            let denom = k.min(gt_set.len());
            if denom > 0 {
                sum += overlap as f64 / denom as f64;
                count += 1;
            }
        }
    }
    if count > 0 {
        sum / count as f64
    } else {
        0.0
    }
}

fn percentile(sorted: &[u128], p: usize) -> u128 {
    sorted[sorted.len() * p / 100]
}

fn main() {
    let args = Args::parse();

    eprintln!("Loading index: {}", args.index_file);
    let index: InvertedIndex = InvertedIndex::load_index(&args.index_file).unwrap();
    let n_pls = index.n_posting_lists();
    eprintln!("Index: {} PLs, {} docs", n_pls, index.len());

    // Create flat FI if missing
    if !std::path::Path::new(&args.flat_fi_path).exists() {
        eprintln!("Creating flat forward index at {}...", args.flat_fi_path);
        index.dump_forward_index(&args.flat_fi_path).unwrap();
    }
    let mmap_fi = MmapForwardIndex::open(&args.flat_fi_path).unwrap();
    eprintln!("Mmap FI ready");

    let queries: PlainDS = read_seismic_format(&args.query_file).unwrap();
    let n_bench = args.n_bench.min(queries.len());
    eprintln!("Queries: {} (bench: {})", queries.len(), n_bench);

    let gt = load_gt(&args.gt_file, args.k);
    eprintln!("GT: {} queries", gt.len());

    // Build CDC codes using library method
    eprintln!("Building CDC codes (T={})...", args.cdc_t);
    let t0 = Instant::now();
    let cdc = index.build_cdc_codes(args.cdc_t);
    eprintln!("CDC built in {:?}, {:.0} MB", t0.elapsed(), cdc.ram_bytes() as f64 / 1e6);

    // Build range→doc_id HashMap using library method
    eprintln!("Building range→doc_id HashMap...");
    let t0 = Instant::now();
    let range_to_id = index.build_range_to_id();
    eprintln!("HashMap built in {:?}, {} entries, ~{:.0} MB",
        t0.elapsed(), range_to_id.len(),
        range_to_id.capacity() as f64 * 20.0 / 1e6);

    // Build DocIdLookup (coarse bucket index)
    eprintln!("Building DocIdLookup (bucket_shift=7)...");
    let t0 = Instant::now();
    let doc_id_lookup = index.build_doc_id_lookup(7);
    eprintln!("DocIdLookup built in {:?}, {:.0} MB", t0.elapsed(), doc_id_lookup.ram_bytes() as f64 / 1e6);

    // ============================================================
    // 1. WARM BASELINE: search_ee_lookup (all in RAM, no CDC)
    // ============================================================
    println!("\n=== WARM BASELINE (search_ee_lookup) ===");
    let mut qlookup = QueryLookup::new();

    // Warmup
    for qi in 0..10.min(n_bench) {
        let qv = queries.get(qi as u64);
        let qcomps = qv.components();
        let qvals_f32: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
        let qview = SparseVectorView::new(qcomps, &qvals_f32);
        let _ = index.search_ee_lookup(
            qview,
            args.k,
            args.query_cut,
            args.heap_factor,
            0,
            true,
            args.ee_m,
            args.ee_alpha,
            &mut qlookup,
        );
    }

    let mut warm_bl_latencies = Vec::with_capacity(n_bench);
    let mut warm_bl_results = Vec::with_capacity(n_bench);
    for qi in 0..n_bench {
        let qv = queries.get(qi as u64);
        let qcomps = qv.components();
        let qvals_f32: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
        let qview = SparseVectorView::new(qcomps, &qvals_f32);
        let t = Instant::now();
        let results = index.search_ee_lookup(
            qview,
            args.k,
            args.query_cut,
            args.heap_factor,
            0,
            true,
            args.ee_m,
            args.ee_alpha,
            &mut qlookup,
        );
        warm_bl_latencies.push(t.elapsed().as_micros());
        let doc_ids: Vec<u64> = results.iter().map(|r| r.vector).collect();
        warm_bl_results.push((qi, doc_ids));
    }
    warm_bl_latencies.sort();
    let warm_bl_recall = compute_recall(&warm_bl_results, &gt, args.k);
    println!(
        "  avg={} us  p50={} us  p95={} us  recall={:.4}",
        warm_bl_latencies.iter().sum::<u128>() / n_bench as u128,
        percentile(&warm_bl_latencies, 50),
        percentile(&warm_bl_latencies, 95),
        warm_bl_recall,
    );

    // ============================================================
    // 2. WARM CDC: search_ee_lookup_cdc (all in RAM, with CDC pre-filter)
    // ============================================================
    println!("\n=== WARM CDC (search_ee_lookup_cdc, T={}, r={}) ===", args.cdc_t, args.cdc_ratio);

    // Warmup
    for qi in 0..10.min(n_bench) {
        let qv = queries.get(qi as u64);
        let qcomps = qv.components();
        let qvals_f32: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
        let qview = SparseVectorView::new(qcomps, &qvals_f32);
        let _ = index.search_ee_lookup_cdc(
            qview,
            args.k,
            args.query_cut,
            args.heap_factor,
            true,
            args.ee_m,
            args.ee_alpha,
            &mut qlookup,
            &cdc,
            &range_to_id,
            args.cdc_ratio,
        );
    }

    let mut warm_cdc_latencies = Vec::with_capacity(n_bench);
    let mut warm_cdc_results = Vec::with_capacity(n_bench);
    for qi in 0..n_bench {
        let qv = queries.get(qi as u64);
        let qcomps = qv.components();
        let qvals_f32: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
        let qview = SparseVectorView::new(qcomps, &qvals_f32);
        let t = Instant::now();
        let results = index.search_ee_lookup_cdc(
            qview,
            args.k,
            args.query_cut,
            args.heap_factor,
            true,
            args.ee_m,
            args.ee_alpha,
            &mut qlookup,
            &cdc,
            &range_to_id,
            args.cdc_ratio,
        );
        warm_cdc_latencies.push(t.elapsed().as_micros());
        let doc_ids: Vec<u64> = results.iter().map(|r| r.vector).collect();
        warm_cdc_results.push((qi, doc_ids));
    }
    warm_cdc_latencies.sort();
    let warm_cdc_recall = compute_recall(&warm_cdc_results, &gt, args.k);
    println!(
        "  avg={} us  p50={} us  p95={} us  recall={:.4}",
        warm_cdc_latencies.iter().sum::<u128>() / n_bench as u128,
        percentile(&warm_cdc_latencies, 50),
        percentile(&warm_cdc_latencies, 95),
        warm_cdc_recall,
    );

    // ============================================================
    // 2b. WARM CDC + DocIdLookup (bucket index instead of HashMap)
    // ============================================================
    println!("\n=== WARM CDC+DocIdLookup (T={}, r={}) ===", args.cdc_t, args.cdc_ratio);

    // Warmup
    for qi in 0..10.min(n_bench) {
        let qv = queries.get(qi as u64);
        let qcomps = qv.components();
        let qvals_f32: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
        let qview = SparseVectorView::new(qcomps, &qvals_f32);
        let _ = index.search_ee_lookup_cdc(
            qview,
            args.k,
            args.query_cut,
            args.heap_factor,
            true,
            args.ee_m,
            args.ee_alpha,
            &mut qlookup,
            &cdc,
            &doc_id_lookup,
            args.cdc_ratio,
        );
    }

    let mut warm_bucket_latencies = Vec::with_capacity(n_bench);
    let mut warm_bucket_results = Vec::with_capacity(n_bench);
    for qi in 0..n_bench {
        let qv = queries.get(qi as u64);
        let qcomps = qv.components();
        let qvals_f32: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
        let qview = SparseVectorView::new(qcomps, &qvals_f32);
        let t = Instant::now();
        let results = index.search_ee_lookup_cdc(
            qview,
            args.k,
            args.query_cut,
            args.heap_factor,
            true,
            args.ee_m,
            args.ee_alpha,
            &mut qlookup,
            &cdc,
            &doc_id_lookup,
            args.cdc_ratio,
        );
        warm_bucket_latencies.push(t.elapsed().as_micros());
        let doc_ids: Vec<u64> = results.iter().map(|r| r.vector).collect();
        warm_bucket_results.push((qi, doc_ids));
    }
    warm_bucket_latencies.sort();
    let warm_bucket_recall = compute_recall(&warm_bucket_results, &gt, args.k);
    println!(
        "  avg={} us  p50={} us  p95={} us  recall={:.4}",
        warm_bucket_latencies.iter().sum::<u128>() / n_bench as u128,
        percentile(&warm_bucket_latencies, 50),
        percentile(&warm_bucket_latencies, 95),
        warm_bucket_recall,
    );

    // ============================================================
    // 3. COLD BASELINE: search_mmap (mmap FI, evict between queries)
    // ============================================================
    println!("\n=== COLD BASELINE (search_mmap, evict each query) ===");

    let mut cold_bl_latencies = Vec::with_capacity(n_bench);
    let mut cold_bl_results = Vec::with_capacity(n_bench);
    for qi in 0..n_bench {
        let qv = queries.get(qi as u64);
        let qcomps = qv.components();
        let qvals_f32: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();

        mmap_fi.evict_all();
        let t = Instant::now();
        let results = index.search_mmap(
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
        cold_bl_latencies.push(t.elapsed().as_micros());
        let doc_ids: Vec<u64> = results.iter().map(|r| r.vector).collect();
        cold_bl_results.push((qi, doc_ids));
    }
    cold_bl_latencies.sort();
    let cold_bl_recall = compute_recall(&cold_bl_results, &gt, args.k);
    println!(
        "  avg={} us  p50={} us  p95={} us  recall={:.4}",
        cold_bl_latencies.iter().sum::<u128>() / n_bench as u128,
        percentile(&cold_bl_latencies, 50),
        percentile(&cold_bl_latencies, 95),
        cold_bl_recall,
    );

    // ============================================================
    // 4. COLD CDC: search_mmap_cdc (mmap FI + CDC, evict between queries)
    // ============================================================
    println!(
        "\n=== COLD CDC (search_mmap_cdc, T={}, r={}) ===",
        args.cdc_t, args.cdc_ratio
    );

    let mut cold_cdc_latencies = Vec::with_capacity(n_bench);
    let mut cold_cdc_results = Vec::with_capacity(n_bench);
    for qi in 0..n_bench {
        let qv = queries.get(qi as u64);
        let qcomps = qv.components();
        let qvals_f32: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();

        mmap_fi.evict_all();
        let t = Instant::now();
        let results = index.search_mmap_cdc(
            qcomps,
            &qvals_f32,
            args.k,
            args.query_cut,
            args.heap_factor,
            args.ee_m,
            args.ee_alpha,
            true,
            &mmap_fi,
            &cdc,
            &range_to_id,
            args.cdc_ratio,
        );
        cold_cdc_latencies.push(t.elapsed().as_micros());
        let doc_ids: Vec<u64> = results.iter().map(|r| r.vector).collect();
        cold_cdc_results.push((qi, doc_ids));
    }
    cold_cdc_latencies.sort();
    let cold_cdc_recall = compute_recall(&cold_cdc_results, &gt, args.k);
    println!(
        "  avg={} us  p50={} us  p95={} us  recall={:.4}",
        cold_cdc_latencies.iter().sum::<u128>() / n_bench as u128,
        percentile(&cold_cdc_latencies, 50),
        percentile(&cold_cdc_latencies, 95),
        cold_cdc_recall,
    );

    // ============================================================
    // Summary
    // ============================================================
    let warm_bl_p50 = percentile(&warm_bl_latencies, 50);
    let warm_cdc_p50 = percentile(&warm_cdc_latencies, 50);
    let warm_bucket_p50 = percentile(&warm_bucket_latencies, 50);
    let cold_bl_p50 = percentile(&cold_bl_latencies, 50);
    let cold_cdc_p50 = percentile(&cold_cdc_latencies, 50);

    println!("\n=== SUMMARY ({} queries) ===", n_bench);
    println!(
        "                        {:>10} {:>10} {:>10} {:>10}",
        "avg(us)", "p50(us)", "p95(us)", "recall"
    );
    println!(
        "Warm baseline           {:>10} {:>10} {:>10} {:>10.4}",
        warm_bl_latencies.iter().sum::<u128>() / n_bench as u128,
        warm_bl_p50,
        percentile(&warm_bl_latencies, 95),
        warm_bl_recall,
    );
    println!(
        "Warm CDC+HashMap        {:>10} {:>10} {:>10} {:>10.4}",
        warm_cdc_latencies.iter().sum::<u128>() / n_bench as u128,
        warm_cdc_p50,
        percentile(&warm_cdc_latencies, 95),
        warm_cdc_recall,
    );
    println!(
        "Warm CDC+BucketLookup   {:>10} {:>10} {:>10} {:>10.4}",
        warm_bucket_latencies.iter().sum::<u128>() / n_bench as u128,
        warm_bucket_p50,
        percentile(&warm_bucket_latencies, 95),
        warm_bucket_recall,
    );
    println!(
        "Cold baseline           {:>10} {:>10} {:>10} {:>10.4}",
        cold_bl_latencies.iter().sum::<u128>() / n_bench as u128,
        cold_bl_p50,
        percentile(&cold_bl_latencies, 95),
        cold_bl_recall,
    );
    println!(
        "Cold CDC+HashMap        {:>10} {:>10} {:>10} {:>10.4}",
        cold_cdc_latencies.iter().sum::<u128>() / n_bench as u128,
        cold_cdc_p50,
        percentile(&cold_cdc_latencies, 95),
        cold_cdc_recall,
    );

    println!("\nWarm: CDC+HashMap/baseline   = {:.2}x", warm_bl_p50 as f64 / warm_cdc_p50.max(1) as f64);
    println!("Warm: CDC+Bucket/baseline    = {:.2}x", warm_bl_p50 as f64 / warm_bucket_p50.max(1) as f64);
    println!("Warm: Bucket vs HashMap      = {:.2}x", warm_cdc_p50 as f64 / warm_bucket_p50.max(1) as f64);
    println!("Cold: CDC+HashMap/baseline   = {:.2}x", cold_bl_p50 as f64 / cold_cdc_p50.max(1) as f64);
    println!(
        "\nRAM: CDC {:.0} MB, HashMap ~{:.0} MB, BucketLookup {:.0} MB",
        cdc.ram_bytes() as f64 / 1e6,
        range_to_id.capacity() as f64 * 20.0 / 1e6,
        doc_id_lookup.ram_bytes() as f64 / 1e6,
    );
}
