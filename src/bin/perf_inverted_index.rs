use std::cmp;
use std::fs::File;
use std::hash::Hash;
use std::io::Write;
use std::time::Instant;

use clap::Parser;
use num_traits::FromPrimitive;

use seismic::InvertedIndexBase;
use seismic::index_traits::{ComponentFor, EncoderFor};
use seismic::inverted_index::{DiskKnn, Knn};
use vectorium::IndexSerializer;

use vectorium::encoders::dotvbyte_fixedu8::DotVByteFixedU8Encoder;
use vectorium::{
    ComponentType, Dataset, Distance, DotProduct, PackedSparseDataset, SpaceUsage,
    SparseVectorView, VectorEncoder, read_seismic_format,
};

#[derive(Parser, Debug)]
#[clap(author, version, about, long_about = None)]
pub struct Args {
    /// Path to the serialized index file (see docs/RustUsage.md#using-the-rust-code).
    #[clap(short, long, value_parser)]
    index_file: Option<String>,

    /// Query file containing ground-truth vectors (docs/RustUsage.md#using-the-rust-code).
    #[clap(short, long, value_parser)]
    query_file: Option<String>,

    /// Output file with the ranked results (see docs/RustUsage.md#using-the-rust-code).
    #[clap(short, long, value_parser)]
    output_path: Option<String>,

    /// Number of queries to evaluate; see docs/RustUsage.md#using-the-rust-code for recommended scaling.
    #[clap(long, value_parser)]
    #[arg(default_value_t = 10000)]
    n_queries: usize,

    /// Number of top-k results to retrieve; tuning hints appear in docs/RustUsage.md#using-the-rust-code.
    #[clap(short, long, value_parser)]
    #[arg(default_value_t = 10)]
    k: usize,

    /// Number of runs to average; see docs/RustUsage.md#using-the-rust-code.
    #[clap(short, long, value_parser)]
    #[arg(default_value_t = 1)]
    n_runs: usize,

    /// This parameter introduces an efficiency/accuracy trade-off: only the top `query_cut` components are considered (see docs/RustUsage.md#using-the-rust-code).
    #[clap(long, value_parser)]
    #[arg(default_value_t = 10)]
    query_cut: usize,

    /// Controls block skipping based on estimated dot products (see docs/RustUsage.md#using-the-rust-code for the accuracy impact).
    #[clap(long, value_parser)]
    #[arg(default_value_t = 0.7)]
    heap_factor: f32,

    /// Number of neighbors of top results to rescore; see docs/RustUsage.md#using-the-rust-code for the intended accuracy trade-off.
    #[clap(long, value_parser)]
    #[arg(default_value_t = 0)]
    n_knn: usize,

    /// Path to a precomputed k-NN graph (`*.knn.seismic`) to attach to the index.
    /// Loaded via `Knn::new_from_serialized` + `add_knn` (same as the Python `load_knn`),
    /// so the index is reused as-is and the search/refine algorithm is unchanged.
    /// Required for `--n-knn > 0` unless the index already embeds a graph.
    #[clap(long, value_parser)]
    knn_path: Option<String>,

    /// Path to a FLAT k-NN graph (from `export_knn_flat`) to drive refine from DISK
    /// instead of RAM. When set, the index + forward index stay in RAM and only the
    /// neighbour adjacency rows are fetched from disk (one batched fetch per query).
    /// Mutually exclusive with `--knn-path`. Results are byte-identical to the
    /// in-RAM `--knn-path` run with the same parameters.
    #[clap(long, value_parser)]
    knn_disk_path: Option<String>,

    /// Disk fetch mode for `--knn-disk-path`: `warm` (mmap, page-cache-served after
    /// first touch) or `cold` (O_DIRECT, every row a true device read).
    #[clap(long, value_parser)]
    #[arg(default_value = "warm")]
    disk_mode: String,

    /// Whether to sort the first component by estimated dot products before search (see docs/RustUsage.md#using-the-rust-code).
    #[clap(short, long, action)]
    #[arg(default_value_t = false)]
    first_sorted: bool,

    /// Optional query energy filter (see docs/RustUsage.md#using-the-rust-code).
    #[clap(long, value_parser)]
    query_energy: Option<f32>,

    /// Component type (`u16` or `u32`); see docs/RustUsage.md#using-the-rust-code for guidance.
    #[clap(long, value_parser)]
    #[arg(default_value = "u16")]
    component_type: String,

    /// Value type (`f16`, `bf16`, `f32`, `fixedu8`, or `fixedu16`); see docs/RustUsage.md#using-the-rust-code for recommendations.
    #[clap(short, long, value_parser)]
    #[arg(default_value = "f16")]
    value_type: String,

    /// SWEEP MODE: comma-separated query_cut values to sweep (e.g. "3,4,5,6,7,8,9,10").
    /// When set together with --hf-sweep and --sweep-csv, the index is loaded ONCE and
    /// every (query_cut, heap_factor) pair is evaluated in-process; a summary row
    /// (query_cut,heap_factor,n_knn,recall_at_10,avg_latency_us,docs_per_query) is
    /// appended to --sweep-csv. Recall is computed in-binary from --gt-path.
    #[clap(long, value_parser)]
    qc_sweep: Option<String>,

    /// SWEEP MODE: comma-separated heap_factor values (e.g. "0.70,0.75,0.80").
    #[clap(long, value_parser)]
    hf_sweep: Option<String>,

    /// SWEEP MODE: path to groundtruth.tsv (query_idx \t doc_id \t rank \t rel) for in-binary recall@k.
    #[clap(long, value_parser)]
    gt_path: Option<String>,

    /// SWEEP MODE: output summary CSV path (rows appended; header written if new).
    #[clap(long, value_parser)]
    sweep_csv: Option<String>,
}

impl Args {
    pub fn component_type(&self) -> &str {
        &self.component_type
    }

    pub fn value_type(&self) -> &str {
        &self.value_type
    }
}

macro_rules! match_component_value {
    ($component:expr, $value:expr, $macro_name:ident) => {
        use half::{bf16, f16};
        use seismic::{FixedU16Q, FixedU8Q};

        match ($component, $value) {
            ("u16", "f16") => {
                $macro_name!(u16, f16);
            }
            ("u16", "bf16") => {
                $macro_name!(u16, bf16);
            }
            ("u16", "f32") => {
                $macro_name!(u16, f32);
            }
            ("u16", "fixedu8") => {
                $macro_name!(u16, FixedU8Q);
            }
            ("u16", "fixedu16") => {
                $macro_name!(u16, FixedU16Q);
            }
            ("u32", "f16") => {
                $macro_name!(u32, f16);
            }
            ("u32", "bf16") => {
                $macro_name!(u32, bf16);
            }
            ("u32", "f32") => {
                $macro_name!(u32, f32);
            }
            ("u32", "fixedu8") => {
                $macro_name!(u32, FixedU8Q);
            }
            ("u32", "fixedu16") => {
                $macro_name!(u32, FixedU16Q);
            }
        _ => {
            eprintln!(
                "Error: component-type must be either 'u16' or 'u32', value-type must be 'f16', 'bf16', 'f32', 'fixedu16', or 'fixedu8'"
            );
            std::process::exit(1);
        }
        }
    };
}

pub fn run_performance_test_generic<S>(args: Args)
where
    S: seismic::SeismicSearchDataset + SpaceUsage + serde::Serialize + serde::de::DeserializeOwned,
    for<'a> <EncoderFor<S> as VectorEncoder>::QueryVector<'a>:
        From<SparseVectorView<'a, ComponentFor<S>, f32>>,
    ComponentFor<S>: ComponentType
        + FromPrimitive
        + SpaceUsage
        + Hash
        + serde::Serialize
        + serde::de::DeserializeOwned,
{
    let index_path = args.index_file;
    let query_cut = args.query_cut;
    let heap_factor = args.heap_factor;
    let n_runs = args.n_runs;

    let nknn = args.n_knn;

    let mut inverted_index: InvertedIndexBase<S> =
        InvertedIndexBase::load_index(index_path.unwrap().as_str())
            .unwrap_or_else(|err| panic!("Failed to load index: {err:?}"));

    // Optionally attach a precomputed k-NN graph from disk. Mirrors the Python
    // `load_knn` path (`Knn::new_from_serialized` + `add_knn`): the existing index
    // is reused unchanged, only the graph is added. `refine` then runs whenever
    // `search` is called with `n_knn > 0`.
    // Disk-resident graph (refine fetches adjacency rows from disk) takes
    // precedence; otherwise the in-RAM graph path (unchanged) is used.
    let disk_knn: Option<DiskKnn> = if let Some(disk_path) = args.knn_disk_path.as_ref() {
        assert!(
            args.knn_path.is_none(),
            "--knn-disk-path and --knn-path are mutually exclusive"
        );
        let dk = DiskKnn::open(disk_path, &args.disk_mode)
            .unwrap_or_else(|e| panic!("Failed to open disk k-NN graph {disk_path}: {e:?}"));
        println!(
            "Disk k-NN graph from {disk_path} (mode={}, n_vecs={}, dim={})",
            args.disk_mode,
            dk.n_vecs(),
            dk.dim()
        );
        Some(dk)
    } else {
        None
    };

    if disk_knn.is_none() {
        if let Some(knn_path) = args.knn_path.as_ref() {
            let knn = Knn::new_from_serialized(knn_path, None);
            inverted_index.add_knn(knn);
            println!("Attached k-NN graph from {knn_path}");
        } else if nknn > 0 {
            eprintln!(
                "WARNING: --n-knn {nknn} requested but no --knn-path given and index has no embedded graph; refine will be skipped (n_knn no-op)."
            );
        }
    }

    let queries =
        read_seismic_format::<ComponentFor<S>, f32, DotProduct>(&args.query_file.unwrap()).unwrap();

    let n_queries = cmp::min(args.n_queries, queries.len());

    println!("Searching for top-{} results", args.k);
    println!("Number of evaluated queries: {n_queries}");
    println!(
        "Avg number of non-zero components: {}",
        queries.nnz() / queries.len()
    );

    println!("Number of documents: {}", inverted_index.len());
    println!(
        "Avg number of non-zero components: {}",
        inverted_index.nnz() / inverted_index.len()
    );

    // ---- SWEEP MODE: load index once, sweep (query_cut, heap_factor) in-process ----
    if let (Some(qc_s), Some(hf_s), Some(gt_p), Some(csv_p)) = (
        args.qc_sweep.as_ref(),
        args.hf_sweep.as_ref(),
        args.gt_path.as_ref(),
        args.sweep_csv.as_ref(),
    ) {
        let qcs: Vec<usize> = qc_s.split(',').map(|x| x.trim().parse().unwrap()).collect();
        let hfs: Vec<f32> = hf_s.split(',').map(|x| x.trim().parse().unwrap()).collect();

        // Ground truth: query_idx -> top-k doc_ids (rank<=k).
        use std::collections::{HashMap, HashSet};
        let mut gt: HashMap<usize, HashSet<u64>> = HashMap::new();
        for line in std::fs::read_to_string(gt_p).unwrap().lines() {
            let p: Vec<&str> = line.split('\t').collect();
            if p.len() < 3 {
                continue;
            }
            let (q, d, rank) = (
                p[0].parse::<usize>().unwrap(),
                p[1].parse::<u64>().unwrap(),
                p[2].parse::<usize>().unwrap(),
            );
            if rank <= args.k {
                gt.entry(q).or_default().insert(d);
            }
        }

        let new_file = !std::path::Path::new(csv_p).exists();
        let mut csv = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(csv_p)
            .unwrap();
        if new_file {
            writeln!(csv, "query_cut,heap_factor,n_knn,recall_at_10,avg_latency_us,docs_per_query").unwrap();
        }

        for &qc in &qcs {
            for &hf in &hfs {
                let mut total_docs: u64 = 0;
                let mut hits: f64 = 0.0;
                let mut n_eval: usize = 0;
                let time = Instant::now();
                for (query_id, cv) in queries.iter().take(n_queries).enumerate() {
                    let qv = SparseVectorView::new(cv.components(), cv.values());
                    let (res, docs) =
                        inverted_index.search_counted(qv, args.k, qc, hf, nknn, args.first_sorted);
                    total_docs += docs as u64;
                    if let Some(g) = gt.get(&query_id) {
                        if !g.is_empty() {
                            let h = res.iter().filter(|r| g.contains(&r.vector)).count();
                            hits += h as f64 / g.len() as f64;
                            n_eval += 1;
                        }
                    }
                }
                let lat_us = time.elapsed().as_micros() as f64 / n_queries as f64;
                let recall = if n_eval > 0 { hits / n_eval as f64 } else { 0.0 };
                let docs_pq = total_docs as f64 / n_queries as f64;
                println!(
                    "[sweep] qc={qc} hf={hf:.2} nknn={nknn}: recall={recall:.4} lat={lat_us:.0}us docs/q={docs_pq:.1}"
                );
                writeln!(
                    csv,
                    "{qc},{hf:.2},{nknn},{recall:.4},{lat_us:.0},{docs_pq:.1}"
                )
                .unwrap();
            }
        }
        return;
    }

    let mut results = Vec::with_capacity(n_queries);
    let mut per_query_latencies_ns: Vec<u64> = Vec::with_capacity(n_queries);

    let time = Instant::now();
    for _ in 0..n_runs {
        results.clear();
        per_query_latencies_ns.clear();

        for (query_id, components_values) in queries.iter().take(n_queries).enumerate() {
            let query_view =
                SparseVectorView::new(components_values.components(), components_values.values());
            let query = query_view;

            let q_start = Instant::now();
            let cur_results = if let Some(dk) = disk_knn.as_ref() {
                inverted_index.search_disk_knn(
                    query,
                    args.k,
                    query_cut,
                    heap_factor,
                    nknn,
                    args.first_sorted,
                    dk,
                )
            } else {
                inverted_index.search(
                    query,
                    args.k,
                    query_cut,
                    heap_factor,
                    nknn,
                    args.first_sorted,
                )
            };
            let q_elapsed = q_start.elapsed().as_nanos() as u64;
            per_query_latencies_ns.push(q_elapsed);

            if cur_results.len() < args.k {
                println!(
                    "FAIL! The query {query_id} has only {} results.",
                    cur_results.len()
                );
            }

            results.push(cur_results);
        }
    }
    let elapsed = time.elapsed();
    println!(
        "Time {} microsecs per query",
        elapsed.as_micros() / (n_runs * n_queries) as u128
    );
    eprintln!("{}", elapsed.as_micros() / (n_runs * n_queries) as u128);

    // UNTIMED docs/query measurement pass (does not affect the latency above).
    // Only for the in-RAM search path (disk_knn has its own stats above).
    if disk_knn.is_none() {
        let mut total_docs: u64 = 0;
        for components_values in queries.iter().take(n_queries) {
            let query_view =
                SparseVectorView::new(components_values.components(), components_values.values());
            let (_r, docs) = inverted_index.search_counted(
                query_view,
                args.k,
                query_cut,
                heap_factor,
                nknn,
                args.first_sorted,
            );
            total_docs += docs as u64;
        }
        let avg_docs = total_docs as f64 / n_queries as f64;
        println!("Avg docs scored per query: {avg_docs:.2}");
        eprintln!("DOCS_PER_QUERY {avg_docs:.4}");
    }

    inverted_index.print_space_usage_byte();

    // Report disk-graph fetch statistics (portable read-count metric).
    if let Some(dk) = disk_knn.as_ref() {
        use std::sync::atomic::Ordering;
        let refines = dk.total_refines.load(Ordering::Relaxed).max(1);
        let rows = dk.total_rows.load(Ordering::Relaxed);
        let pages = dk.total_pages.load(Ordering::Relaxed);
        println!(
            "DiskKnn[{}]: {} refines, {:.2} seed-rows/refine, {:.2} 4KiB-pages/refine",
            args.disk_mode,
            refines,
            rows as f64 / refines as f64,
            pages as f64 / refines as f64,
        );
        eprintln!("PAGES_PER_REFINE {:.4}", pages as f64 / refines as f64);
    }

    // Writes results to a file in a parsable format
    let output_path = args.output_path.unwrap();
    let mut output_file = File::create(&output_path).unwrap();

    for (query_id, result) in results.iter().enumerate() {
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

    // Write per-query latencies (nanoseconds) to a companion file
    let latency_path = format!("{}.latencies", &output_path);
    let mut latency_file = File::create(&latency_path).unwrap();
    for lat_ns in &per_query_latencies_ns {
        writeln!(&mut latency_file, "{}", lat_ns).unwrap();
    }
}

pub fn main() {
    let args = Args::parse();

    if args.value_type() == "dotvbyte" {
        if args.component_type() != "u16" {
            eprintln!("Error: dotvbyte is only supported with component-type 'u16'.");
            std::process::exit(1);
        }

        run_performance_test_generic::<PackedSparseDataset<DotVByteFixedU8Encoder>>(args);
        return;
    }

    macro_rules! run_performance_test_macro {
        ($C:ty, $V:ty) => {
            println!(
                "Using {} component type with {} value type",
                stringify!($C),
                stringify!($V)
            );
            run_performance_test_generic::<
                vectorium::PlainSparseDataset<$C, $V, vectorium::DotProduct>,
            >(args);
        };
    }

    match_component_value!(
        args.component_type(),
        args.value_type(),
        run_performance_test_macro
    );
}
