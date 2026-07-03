//! Import a FLAT row-addressable k-NN graph (`export_knn_flat` format) BACK into a
//! serialized `*.knn.seismic` (bit-packed `BitField`) that the engine loads via
//! `--knn-path` / `Knn::new_from_serialized`.
//!
//! This is the inverse of `export_knn_flat`. It exists so an externally-refined
//! graph (e.g. the NN-Descent-refined neighbour ids produced offline in Python)
//! can be turned into the native artifact the RAM refine path consumes, WITHOUT
//! recomputing neighbours inside Rust.
//!
//! Flat layout (little-endian):
//!   [magic: u64 = 0x4b4e_4e46_4c41_5430 ("KNNFLAT0")]
//!   [n_vecs: u64][dim: u64]  then n_vecs rows × dim × u32 neighbour ids.
//!
//! The written `.knn.seismic` is byte-for-byte what `build_knn` would have produced
//! for the same neighbour ids (same `Knn{n_vecs,dim,BitField::from(ids)}`), so a
//! round-trip export_knn_flat of the output reproduces this input exactly.
//!
//! Usage:
//!   import_knn_flat -i graph.knn.flat -o out_base   # writes out_base.knn.seismic

use std::fs::File;
use std::io::{BufReader, Read};

use clap::Parser;
use seismic::inverted_index::Knn;

const DISK_KNN_MAGIC: u64 = 0x4b4e_4e46_4c41_5430;

#[derive(Parser, Debug)]
#[command(about = "Import a flat k-NN graph into a native .knn.seismic")]
struct Args {
    /// Input flat graph (the *.knn.flat file).
    #[arg(short = 'i', long)]
    input: String,

    /// Output base path; `.knn.seismic` is appended by the serializer.
    #[arg(short = 'o', long)]
    output: String,
}

fn read_u64_le(r: &mut impl Read) -> u64 {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).expect("short read (u64)");
    u64::from_le_bytes(b)
}

fn main() {
    let args = Args::parse();

    let f = File::open(&args.input).unwrap_or_else(|e| panic!("open {}: {e:?}", args.input));
    let mut r = BufReader::with_capacity(1 << 22, f);

    let magic = read_u64_le(&mut r);
    assert_eq!(
        magic, DISK_KNN_MAGIC,
        "{} is not a flat k-NN graph (bad magic)",
        args.input
    );
    let n_vecs = read_u64_le(&mut r) as usize;
    let dim = read_u64_le(&mut r) as usize;
    println!("Flat graph: n_vecs={n_vecs}, dim={dim}");

    // Read exactly n_vecs*dim u32 neighbour ids (ignore any trailing 4KiB padding).
    let count = n_vecs * dim;
    let mut ids: Vec<u64> = Vec::with_capacity(count);
    let mut buf = [0u8; 4];
    for _ in 0..count {
        r.read_exact(&mut buf).expect("short read (neighbour id)");
        ids.push(u32::from_le_bytes(buf) as u64);
    }
    println!("Read {} neighbour ids", ids.len());

    // Build the native Knn exactly as build_knn does, and serialize.
    let knn = Knn::from_flat_ids(n_vecs, dim, ids);
    knn.serialize(&args.output)
        .unwrap_or_else(|e| panic!("serialize to {}: {e:?}", args.output));
    println!("Wrote {}.knn.seismic", args.output);
}
