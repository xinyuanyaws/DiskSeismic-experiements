//! Per-document fetch-multiplicity instrument: how many times is a single document
//! reached by a single query, across the posting lists that query opens?
//!
//! A doc lives in ~120 PLs (one per nonzero component) and in exactly one block per PL.
//! For a query it can be reached once per opened PL whose block containing it is selected.
//! multiplicity(d) is bounded by query_cut. Current SII dedups before fetching, so this
//! is LATENT duplication — the I/O that an independent-posting-read disk design would pay.
//!
//! Compares two selection strategies on the SAME index/queries:
//!   SII     : global top-K' over all opened PLs' blocks (ranked by summary dot).
//!   SEISMIC : sequential per-PL traversal with evolving heap_factor * threshold pruning
//!             (threshold = live k-th best REAL score, scored against the forward index).
//!
//! Reports, per query_cut: multiplicity histogram {1,2,3,4,5+}, mean/max multiplicity,
//! and total redundant fetches Sum(raw_slots - unique). raw_slots = fetches WITH repetition.

use clap::Parser;
use half::f16;
use itertools::Itertools;
use rustc_hash::FxHashMap;
use seismic::InvertedIndexBase;
use vectorium::{
    Dataset, DotProduct, IndexSerializer, PlainSparseDataset, SparseVectorView,
};

type PlainDS = PlainSparseDataset<u16, f16, DotProduct>;
type InvertedIndex = InvertedIndexBase<PlainDS>;

const VOCAB_SIZE: usize = 32768;

#[derive(Parser)]
struct Args {
    #[clap(short, long)]
    index_file: String,
    #[clap(short, long)]
    query_file: String,
    #[clap(short, long, default_value_t = 10)]
    k: usize,
    /// SII K' (blocks selected globally).
    #[clap(long, default_value_t = 50)]
    kprime: usize,
    /// SEISMIC heap factor.
    #[clap(long, default_value_t = 0.9)]
    heap_factor: f32,
    /// Comma-separated query_cut values to sweep.
    #[clap(long, default_value = "3,5,7,10")]
    query_cuts: String,
    #[clap(long, default_value_t = 6980)]
    n_queries: usize,
}

/// Accumulate one query's per-doc multiplicity into the global histogram.
struct DupAccum {
    hist: [u64; 6],        // index 1..=5 used; 0 unused; bucket 5 = ">=5"
    sum_raw: u64,          // total fetches WITH repetition
    sum_unique: u64,       // distinct docs
    sum_redundant: u64,    // raw - unique
    max_mult: u32,         // max multiplicity seen on any (query, doc)
    n_queries: u64,
    n_docs: usize,         // corpus size, for % coverage
    // Cross-query visit count keyed by FORWARD-INDEX OFFSET (the `r.start` value).
    // NOTE: r.start is a flat-FI offset in 0..total_nnz (~1.06e9), NOT a doc_id in 0..n_docs.
    // Each doc has a unique start offset, so the offset is a valid doc-identity key. We use a
    // HashMap (not a Vec sized n_docs) precisely to avoid silently dropping offsets >= n_docs.
    gvisits: FxHashMap<usize, u32>, // offset -> # queries that touched this doc (dedup within query)
    n_distinct: u64,       // # distinct docs (= gvisits.len())
}

impl DupAccum {
    fn new(n_docs: usize) -> Self {
        Self {
            hist: [0; 6], sum_raw: 0, sum_unique: 0, sum_redundant: 0, max_mult: 0,
            n_queries: 0, n_docs, gvisits: FxHashMap::default(), n_distinct: 0,
        }
    }
    fn record(&mut self, counts: &FxHashMap<usize, u32>) {
        let mut raw = 0u64;
        for (&doc, &c) in counts.iter() {
            raw += c as u64;
            let bucket = (c as usize).min(5);
            self.hist[bucket] += 1;
            if c > self.max_mult { self.max_mult = c; }
            // Cross-query visit count: +1 per query touching this doc (counts dedups within query).
            let e = self.gvisits.entry(doc).or_insert(0);
            if *e == 0 { self.n_distinct += 1; }
            *e += 1;
        }
        let unique = counts.len() as u64;
        self.sum_raw += raw;
        self.sum_unique += unique;
        self.sum_redundant += raw - unique;
        self.n_queries += 1;
    }
    fn report(&self, label: &str) {
        let total_docs: u64 = self.hist.iter().sum();
        let nq = self.n_queries.max(1) as f64;
        println!("  {label}:");
        println!("    avg raw fetches/query    : {:.1}", self.sum_raw as f64 / nq);
        println!("    avg unique docs/query    : {:.1}", self.sum_unique as f64 / nq);
        println!("    avg redundant/query      : {:.1}  ({:.1}% of raw)",
            self.sum_redundant as f64 / nq,
            100.0 * self.sum_redundant as f64 / self.sum_raw.max(1) as f64);
        println!("    max multiplicity (any doc): {}", self.max_mult);
        // Workload-wide DISTINCT-doc coverage — the apples-to-apples analog of DiskANN's
        // "distinct docs visited / % corpus" (union of docs touched over ALL queries).
        println!("    DISTINCT docs (whole workload): {} / {}  ({:.2}% of corpus)",
            self.n_distinct, self.n_docs,
            100.0 * self.n_distinct as f64 / self.n_docs.max(1) as f64);
        print!("    multiplicity histogram   : ");
        for m in 1..=5 {
            let pct = 100.0 * self.hist[m] as f64 / total_docs.max(1) as f64;
            let label = if m == 5 { "5+".to_string() } else { m.to_string() };
            print!("{}:{:.1}%  ", label, pct);
        }
        println!();
    }
    /// Dump the cross-query visit histogram to `path` as `doc_id,visits` (nonzero only,
    /// sorted by visits descending) — same format as DiskANN's visit_freq dumps.
    fn dump_visits(&self, path: &str) {
        use std::io::Write;
        // Key is FI offset (doc identity), not doc_id; fine for a frequency histogram.
        let mut rows: Vec<(usize, u32)> = self.gvisits.iter().map(|(&k, &v)| (k, v)).collect();
        rows.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        match std::fs::File::create(path) {
            Ok(f) => {
                let mut w = std::io::BufWriter::new(f);
                let _ = writeln!(w, "fi_offset,visits");
                for (id, v) in &rows { let _ = writeln!(w, "{id},{v}"); }
                eprintln!("  wrote {} ({} nonzero docs)", path, rows.len());
            }
            Err(e) => eprintln!("  failed to write {path}: {e}"),
        }
    }
}

fn dot(lookup: &[f32; VOCAB_SIZE], comps: &[u16], vals: &[f16]) -> f32 {
    let mut s = 0.0f32;
    for (&c, &v) in comps.iter().zip(vals.iter()) {
        let qv = unsafe { *lookup.get_unchecked(c as usize) };
        if qv != 0.0 { s += f16::to_f32(v) * qv; }
    }
    s
}

fn main() {
    let args = Args::parse();
    let query_cuts: Vec<usize> = args.query_cuts.split(',').map(|s| s.trim().parse().unwrap()).collect();

    eprintln!("Loading index: {}", args.index_file);
    let index: InvertedIndex = InvertedIndex::load_index(&args.index_file).unwrap();
    let fi = index.forward_index_ref();
    let n_pls = index.n_posting_lists();
    eprintln!("  {} docs, {} PLs", index.len(), n_pls);

    let queries: PlainDS = read_queries(&args.query_file);
    let n_queries = args.n_queries.min(queries.len());
    eprintln!("Queries: {}", n_queries);

    println!("=== Duplicate-fetch instrument: {} ===", args.index_file);
    println!("k={}  kprime(SII)={}  heap_factor(SEISMIC)={}\n", args.k, args.kprime, args.heap_factor);

    let mut lookup = [0.0f32; VOCAB_SIZE];

    for &qc in &query_cuts {
        let mut sii = DupAccum::new(index.len());
        let mut seismic = DupAccum::new(index.len());

        for qi in 0..n_queries {
            let qv = queries.get(qi as u64);
            let qcomps: Vec<u16> = qv.components().to_vec();
            let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
            for (&c, &v) in qcomps.iter().zip(qvals.iter()) { lookup[c as usize] = v; }
            let query_view = SparseVectorView::new(qcomps.as_slice(), qvals.as_slice());

            // Top-qc query terms by weight -> opened posting lists.
            let term_vals: Vec<(u16, f32)> = qcomps.iter().zip(qvals.iter())
                .map(|(&c, &v)| (c, v))
                .k_largest_by(qc, |a, b| a.1.total_cmp(&b.1))
                .collect();

            // ---- SII: global top-K' over all opened PLs' blocks ----
            {
                let mut block_scores: Vec<(f32, usize, usize)> = Vec::with_capacity(4096);
                for &(comp, _) in &term_vals {
                    let pl_idx = comp as usize;
                    if pl_idx >= n_pls { continue; }
                    let dots = index.posting_list_distances(pl_idx, &query_view);
                    for (block_id, d) in dots.into_iter().enumerate() {
                        if d > 0.0 { block_scores.push((d, pl_idx, block_id)); }
                    }
                }
                let limit = args.kprime.min(block_scores.len());
                if limit < block_scores.len() {
                    block_scores.select_nth_unstable_by(limit, |a, b| b.0.total_cmp(&a.0));
                    block_scores.truncate(limit);
                }
                let mut counts: FxHashMap<usize, u32> = FxHashMap::default();
                for i in 0..limit {
                    let (_s, pl_idx, block_id) = block_scores[i];
                    for r in index.block_doc_ranges(pl_idx, block_id) {
                        *counts.entry(r.start).or_insert(0) += 1;
                    }
                }
                sii.record(&counts);
            }

            // ---- SEISMIC: sequential PL traversal, evolving heap_factor*threshold ----
            // threshold = live k-th best REAL score. Score docs to keep pruning faithful.
            {
                let mut counts: FxHashMap<usize, u32> = FxHashMap::default();
                let mut topk: Vec<f32> = Vec::with_capacity(args.k + 1); // ascending, [0]=k-th best
                let mut threshold = f32::NEG_INFINITY;
                let mut scored: FxHashMap<usize, ()> = FxHashMap::default(); // doc scored already

                for &(comp, _) in &term_vals {
                    let pl_idx = comp as usize;
                    if pl_idx >= n_pls { continue; }
                    let dots = index.posting_list_distances(pl_idx, &query_view);
                    for (block_id, d) in dots.into_iter().enumerate() {
                        // Block pruning identical to PostingList::search.
                        if topk.len() == args.k && d < args.heap_factor * threshold { continue; }
                        for r in index.block_doc_ranges(pl_idx, block_id) {
                            // Every reach counts as a fetch (multiplicity), even if visited.
                            *counts.entry(r.start).or_insert(0) += 1;
                            if scored.contains_key(&r.start) { continue; }
                            scored.insert(r.start, ());
                            let dv = fi.get_with_range(r.clone());
                            let sc = dot(&lookup, dv.components(), dv.values());
                            // maintain top-k min-at-front
                            if topk.len() < args.k {
                                topk.push(sc);
                                if topk.len() == args.k {
                                    topk.sort_unstable_by(|a, b| a.total_cmp(b));
                                    threshold = topk[0];
                                }
                            } else if sc > threshold {
                                topk[0] = sc;
                                topk.sort_unstable_by(|a, b| a.total_cmp(b));
                                threshold = topk[0];
                            }
                        }
                    }
                }
                seismic.record(&counts);
            }

            for &c in &qcomps { lookup[c as usize] = 0.0; }
        }

        println!("query_cut = {}  (multiplicity bounded by {})", qc, qc);
        sii.report("SII (global top-K')");
        seismic.report("SEISMIC (sequential, heap_factor)");
        sii.dump_visits(&format!("dup_visits_sii_qc{qc}.csv"));
        seismic.dump_visits(&format!("dup_visits_seismic_qc{qc}.csv"));
        println!();
    }
}

fn read_queries(path: &str) -> PlainDS {
    vectorium::read_seismic_format(path).unwrap()
}
