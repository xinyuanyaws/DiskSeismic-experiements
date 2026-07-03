//! One-time utility: split a .seismic index into two files:
//!   1. Fixed overhead (posting lists + config + knn) — loaded into RAM
//!   2. Forward index v2 (interleaved per-doc layout) — mmap'd from disk

use clap::Parser;
use half::f16;
use vectorium::{DotProduct, IndexSerializer, PlainSparseDataset};

use seismic::InvertedIndexBase;

type PlainDS = PlainSparseDataset<u16, f16, DotProduct>;
type InvertedIndex = InvertedIndexBase<PlainDS>;

#[derive(Parser)]
#[clap(about = "Split a .seismic index into fixed overhead + interleaved forward index")]
struct Args {
    /// Path to the full .seismic index file
    #[clap(short, long)]
    input: String,

    /// Output path for fixed overhead (posting lists + config)
    #[clap(long, default_value = "fixed_overhead.index")]
    fixed_output: String,

    /// Output path for interleaved forward index (v2)
    #[clap(long, default_value = "forward_index_v2.flat")]
    fi_output: String,
}

fn main() {
    use std::time::Instant;

    let args = Args::parse();

    eprintln!("Loading full index: {}", args.input);
    let t_load = Instant::now();
    let index: InvertedIndex = InvertedIndex::load_index(&args.input).unwrap();
    let load_secs = t_load.elapsed().as_secs_f64();
    eprintln!(
        "  {} docs, {} PLs, {:.2} GB on disk (loaded in {:.1}s)",
        index.len(),
        index.n_posting_lists(),
        std::fs::metadata(&args.input).unwrap().len() as f64 / 1e9,
        load_secs,
    );

    eprintln!("Dumping fixed overhead: {}", args.fixed_output);
    let t_fixed = Instant::now();
    index.dump_fixed_overhead(&args.fixed_output).unwrap();
    let fixed_secs = t_fixed.elapsed().as_secs_f64();
    let fixed_size = std::fs::metadata(&args.fixed_output).unwrap().len();
    eprintln!("  Fixed overhead: {:.2} GB ({:.1}s)", fixed_size as f64 / 1e9, fixed_secs);

    eprintln!("Dumping forward index v2 (interleaved): {}", args.fi_output);
    let t_fi = Instant::now();
    index.dump_forward_index_v2(&args.fi_output).unwrap();
    let fi_secs = t_fi.elapsed().as_secs_f64();
    let fi_size = std::fs::metadata(&args.fi_output).unwrap().len();
    eprintln!("  FI v2: {:.2} GB ({:.1}s)", fi_size as f64 / 1e9, fi_secs);

    eprintln!(
        "\nDone. Split: {:.2} GB → {:.2} GB (fixed) + {:.2} GB (FI)",
        (fixed_size + fi_size) as f64 / 1e9,
        fixed_size as f64 / 1e9,
        fi_size as f64 / 1e9,
    );
    eprintln!(
        "Timing: load={:.1}s, dump_fixed={:.1}s, dump_fi={:.1}s, total={:.1}s",
        load_secs, fixed_secs, fi_secs, t_load.elapsed().as_secs_f64(),
    );
}
