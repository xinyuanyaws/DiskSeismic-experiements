//! Export a serialized SEISMIC k-NN graph (`*.knn.seismic`, bit-packed `BitField`)
//! into a FLAT, row-addressable binary file for out-of-core (disk) refinement.
//!
//! Layout (little-endian):
//!   [magic: u64 = 0x4b4e_4e46_4c41_5430 ("KNNFLAT0")]
//!   [n_vecs: u64]
//!   [dim:    u64]          // neighbours stored per document
//!   then n_vecs rows, each `dim` × u32 neighbour doc-ids.
//!
//! Row `id` begins at byte `24 + id*dim*4`, length `dim*4`. This fixed stride is
//! what lets `DiskKnn` fetch a single document's adjacency row from disk by offset
//! (one batched fetch per query) without parsing the whole graph.
//!
//! The export is LOSSLESS for this corpus: MS MARCO doc-ids are < 8.84M < 2^24,
//! so they fit in u32. The neighbour ids written here equal exactly the values the
//! in-RAM `Knn::refine` reads via `get_unchecked`, so a disk refine driven by this
//! file produces byte-identical results to the in-RAM refine.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

use clap::Parser;
use seismic::inverted_index::Knn;

const DISK_KNN_MAGIC: u64 = 0x4b4e_4e46_4c41_5430;

#[derive(Parser, Debug)]
#[command(about = "Export a *.knn.seismic graph to a flat row-addressable u32 file for disk refine")]
struct Args {
    /// Input serialized k-NN graph (the *.knn.seismic file).
    #[arg(short = 'i', long)]
    input: String,

    /// Output flat graph file.
    #[arg(short = 'o', long)]
    output: String,
}

fn main() {
    let args = Args::parse();

    let t = Instant::now();
    // Standalone load — does not need the index, only the graph file.
    let knn = Knn::new_from_serialized(&args.input, None);
    let n_vecs = knn.n_vecs();
    let dim = knn.dim();
    println!("Loaded graph: n_vecs={n_vecs}, dim={dim} ({:?})", t.elapsed());

    let f = File::create(&args.output).unwrap_or_else(|e| panic!("create {}: {e:?}", args.output));
    let mut w = BufWriter::with_capacity(1 << 22, f);

    // Header.
    w.write_all(&DISK_KNN_MAGIC.to_le_bytes()).unwrap();
    w.write_all(&(n_vecs as u64).to_le_bytes()).unwrap();
    w.write_all(&(dim as u64).to_le_bytes()).unwrap();

    // Rows. Each doc has EXACTLY `dim` neighbours (the in-RAM `id*dim` indexing in
    // `Knn::refine` relies on this); we assert it so a malformed graph fails loudly
    // rather than silently misaligning every subsequent row.
    let mut row: Vec<u64> = Vec::with_capacity(dim);
    let t2 = Instant::now();
    for id in 0..n_vecs {
        row.clear();
        knn.neighbours_into(id, dim, &mut row);
        assert_eq!(
            row.len(),
            dim,
            "doc {id} has {} neighbours, expected dim={dim}; graph layout is not uniform",
            row.len()
        );
        for &nbr in &row {
            debug_assert!(nbr < u32::MAX as u64, "neighbour id {nbr} exceeds u32");
            w.write_all(&(nbr as u32).to_le_bytes()).unwrap();
        }
        if id % 1_000_000 == 0 && id > 0 {
            println!("  ... {id}/{n_vecs} rows");
        }
    }
    // Pad the file up to a 4096-byte boundary. The O_DIRECT (cold) refine reads
    // page-aligned superset ranges; without padding, a row near EOF would require
    // a read whose length/offset run past the file end, which O_DIRECT rejects.
    let bytes = 24 + n_vecs * dim * 4;
    let padded = bytes.div_ceil(4096) * 4096;
    if padded > bytes {
        let pad = vec![0u8; padded - bytes];
        w.write_all(&pad).unwrap();
    }
    w.flush().unwrap();

    println!(
        "Wrote {} ({:.1} MB, {} rows × {} u32, padded to {} B) in {:?}",
        args.output,
        padded as f64 / 1e6,
        n_vecs,
        dim,
        padded,
        t2.elapsed()
    );
}
