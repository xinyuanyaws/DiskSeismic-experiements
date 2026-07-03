//! Standalone k-NN graph builder for an existing Seismic index.
//!
//! Loads a prebuilt `.index.seismic` (as the same concrete type the SII
//! benches use: `PlainSparseDataset<u16, f16, DotProduct>`), computes the
//! approximate k-NN graph via `Knn::new` (one self-query per document against
//! the index, at the hardcoded KNN_QUERY_CUT=10 / KNN_HEAP_FACTOR=0.7), and
//! serializes it to `<output>.knn.seismic`.
//!
//! This avoids rebuilding the whole index from `documents.bin` just to attach
//! a graph, and guarantees doc-id alignment with the benches (same index file,
//! same dataset type => neighbour ids resolve identically at query time).
//!
//! Usage:
//!   build_knn -i indexes/seismic_bench.index.seismic --nknn 10 -o indexes/seismic_bench

use clap::Parser;
use half::f16;
use std::time::Instant;

use seismic::InvertedIndexBase;
use seismic::inverted_index::Knn;
use vectorium::{DotProduct, IndexSerializer, PlainSparseDataset};

type PlainDS = PlainSparseDataset<u16, f16, DotProduct>;
type InvertedIndex = InvertedIndexBase<PlainDS>;

#[derive(Parser, Debug)]
#[clap(author, version, about = "Build a k-NN graph for an existing Seismic index", long_about = None)]
struct Args {
    /// Path to the existing `.index.seismic` file.
    #[clap(short, long, value_parser)]
    index_file: String,

    /// Number of neighbours to store per document.
    #[clap(long, value_parser, default_value_t = 10)]
    nknn: usize,

    /// Per-document self-query `query_cut`. Default 10 = the SeismicWave approximate
    /// graph. Set >= max doc nnz (corpus max is 324) to use ALL query terms.
    #[clap(long, value_parser, default_value_t = 10)]
    knn_query_cut: usize,

    /// Per-document self-query `heap_factor`. Default 0.7 = SeismicWave approximate
    /// graph. Set 0.0 to disable block-skipping (SPLADE dots are >= 0), giving the
    /// best graph the truncated index can yield (still NOT the exact O(n^2) graph).
    #[clap(long, value_parser, default_value_t = 0.7)]
    knn_heap_factor: f32,

    /// Output base path; `.knn.seismic` is appended by the serializer.
    #[clap(short, long, value_parser)]
    output_file: String,
}

fn main() {
    let args = Args::parse();

    eprintln!("Loading index: {}", args.index_file);
    let t = Instant::now();
    let index: InvertedIndex = InvertedIndex::load_index(&args.index_file)
        .unwrap_or_else(|e| panic!("Failed to load index {}: {e:?}", args.index_file));
    eprintln!(
        "  {} docs, {} posting lists ({} secs)",
        index.len(),
        index.n_posting_lists(),
        t.elapsed().as_secs()
    );

    eprintln!(
        "Building k-NN graph (nknn={}, query_cut={}, heap_factor={})...",
        args.nknn, args.knn_query_cut, args.knn_heap_factor
    );
    let t = Instant::now();
    let knn = Knn::new_with_params(&index, args.nknn, args.knn_query_cut, args.knn_heap_factor);
    eprintln!("  built in {} secs", t.elapsed().as_secs());

    // `serialize` appends `.knn.seismic` to the given base path.
    knn.serialize(&args.output_file)
        .unwrap_or_else(|e| panic!("Failed to serialize knn to {}: {e:?}", args.output_file));
    eprintln!("Done: {}.knn.seismic", args.output_file);
}
