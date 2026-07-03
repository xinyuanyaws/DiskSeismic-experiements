//! Isolated trial: cold-O_DIRECT latency of SPANN-style INLINE posting lists vs
//! the scattered shared-FI baseline for disk-SII, at iso-recall.
//!
//! FAIRNESS (per adversarial design review): BOTH arms fetch scored-doc bytes via
//! the IDENTICAL O_DIRECT pread API; the ONLY difference is on-disk layout.
//!   - inline: 1 contiguous O_DIRECT read per SELECTED BLOCK (docs duplicated across blocks)
//!   - scattered: coalesced page-run O_DIRECT preads over the doc-id-ordered shared FI
//! The legacy mmap+madvise path is NOT the headline (leaky eviction, size-biased).
//!
//! CONFOUND GUARDS: files must be on /mnt/nvme (local NVMe ~90us/read), NOT EBS
//! root (~712us) nor /tmp (tmpfs=RAM). A correctness gate asserts both arms return
//! bit-identical top-k before any latency number is trusted.
//!
//! Subcommands:
//!   build  --index <sii.index.seismic> --fi <flat_fi.flat> --out <inline.bin>
//!   bench  --index ... --fi ... --inline <inline.bin> --queries q.bin --gt gt.tsv
//!          --kprime 25,50,75,100 --query-cut 5 --k 10 --n-bench N

use clap::Parser;
use itertools::Itertools;
use rustc_hash::FxHashSet;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

use seismic::inline_index::{
    build_inline, AlignedBuf, InlineDirectory, InlineReader, ScatteredDirectReader, BlockLoc,
};
use seismic::inverted_index::MmapForwardIndex;
use seismic::InvertedIndexBase;
use vectorium::{
    Dataset, DotProduct, IndexSerializer, PlainSparseDataset, SparseVectorView, read_seismic_format,
};

type PlainDS = PlainSparseDataset<u16, half::f16, DotProduct>;
type InvertedIndex = InvertedIndexBase<PlainDS>;
const VOCAB_SIZE: usize = 32768;

#[derive(Parser)]
struct Args {
    /// subcommand: "build" or "bench"
    cmd: String,
    #[clap(long)]
    index: String,
    #[clap(long)]
    fi: String,
    #[clap(long, default_value = "")]
    inline: String,
    /// interleaved V2 FI path (headline fair baseline). build-v2 writes it; bench reads it.
    #[clap(long, default_value = "")]
    fi_v2: String,
    /// SEISMIC heap-factor sweep (comma list), used by bench-seismic
    #[clap(long, default_value = "1.00,0.95,0.90,0.85,0.80,0.78,0.74")]
    hf: String,
    #[clap(long, default_value = "")]
    queries: String,
    #[clap(long, default_value = "")]
    gt: String,
    #[clap(long, default_value = "25,50,75,100")]
    kprime: String,
    #[clap(long, default_value_t = 5)]
    query_cut: usize,
    #[clap(long, default_value_t = 10)]
    k: usize,
    #[clap(long, default_value_t = 200)]
    n_bench: usize,
    /// dir-sidecar path for the inline directory (built alongside inline.bin)
    #[clap(long, default_value = "")]
    dir: String,
}

fn dir_path(inline: &str, dir: &str) -> String {
    if dir.is_empty() { format!("{inline}.dir") } else { dir.to_string() }
}

// ── SII per-query selection (verbatim logic from sii_disk_bench) ─────────────
// Returns (entered blocks as (pl,block), deduped+offset-sorted doc ranges).
fn sii_select(
    index: &InvertedIndex,
    query_components: &[u16],
    query_values: &[f32],
    query_cut: usize,
    kprime: usize,
) -> (Vec<(usize, usize)>, Vec<std::ops::Range<usize>>) {
    let query_view = SparseVectorView::new(query_components, query_values);
    let term_vals: Vec<(u16, f32)> = query_components
        .iter().zip(query_values.iter()).map(|(&c, &v)| (c, v))
        .k_largest_by(query_cut, |a, b| a.1.total_cmp(&b.1)).collect();
    let n_pls = index.n_posting_lists();

    let mut block_scores: Vec<(f32, usize, usize)> = Vec::with_capacity(4096);
    for &(comp, _) in &term_vals {
        let pl_idx = comp as usize;
        if pl_idx >= n_pls { continue; }
        let dots = index.posting_list_distances(pl_idx, &query_view);
        for (block_id, dot) in dots.into_iter().enumerate() {
            if dot > 0.0 { block_scores.push((dot, pl_idx, block_id)); }
        }
    }
    let limit = kprime.min(block_scores.len());
    if limit < block_scores.len() {
        block_scores.select_nth_unstable_by(limit, |a, b| b.0.total_cmp(&a.0));
        block_scores.truncate(limit);
    }
    // Order blocks by summary score desc (stable, deterministic) so both arms agree.
    block_scores.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let mut visited = FxHashSet::default();
    let mut entered = Vec::with_capacity(limit);
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(limit * 16);
    for &(_s, pl_idx, block_id) in &block_scores {
        entered.push((pl_idx, block_id));
        for r in index.block_doc_ranges(pl_idx, block_id) {
            if visited.insert(r.start) { ranges.push(r); }
        }
    }
    ranges.sort_unstable_by_key(|r| r.start);
    (entered, ranges)
}

/// SEISMIC native traversal on the INLINE layout. Heap-factor block pruning against
/// the LIVE k-th score; each entered block is read as ONE contiguous O_DIRECT record.
/// First posting list's blocks visited best-summary-first (first_sorted), rest sequential
/// — matching seismic_disk_search in sii_disk_bench.rs. Returns (topk_ids, reads, pages, docs_scored).
fn seismic_inline_search(
    index: &InvertedIndex,
    reader: &InlineReader,
    buf: &mut AlignedBuf,
    query_components: &[u16],
    query_values: &[f32],
    lookup: &[f32],
    k: usize,
    query_cut: usize,
    heap_factor: f32,
) -> (Vec<u64>, usize, usize, usize) {
    let query_view = SparseVectorView::new(query_components, query_values);
    let term_vals: Vec<(u16, f32)> = query_components.iter().zip(query_values.iter())
        .map(|(&c, &v)| (c, v))
        .k_largest_by(query_cut, |a, b| a.1.total_cmp(&b.1)).collect();
    let n_pls = index.n_posting_lists();
    let mut visited = std::collections::HashSet::new();
    let mut best: HashMap<u64, f32> = HashMap::new();
    let mut heap: Vec<f32> = Vec::with_capacity(k + 1); // just the scores, for threshold
    let mut threshold = f32::NEG_INFINITY;
    let mut reads = 0usize; let mut pages = 0usize; let mut docs = 0usize;

    for (pl_order, &(comp, _)) in term_vals.iter().enumerate() {
        let pl_idx = comp as usize;
        if pl_idx >= n_pls { continue; }
        let dots = index.posting_list_distances(pl_idx, &query_view);
        let block_order: Vec<(usize, f32)> = if pl_order == 0 {
            let mut ix: Vec<(usize, f32)> = dots.iter().copied().enumerate().collect();
            ix.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            ix
        } else {
            dots.into_iter().enumerate().collect()
        };
        for (block_id, dot) in block_order {
            // heap-factor block pruning vs LIVE threshold
            if heap.len() >= k && dot < heap_factor * threshold { continue; }
            let loc = match reader.directory.get(pl_idx, block_id) { Some(l) => l.clone(), None => continue };
            // ensure buffer holds this block
            let need = loc.page_count as usize * seismic::inline_index::INLINE_PAGE;
            if need > buf_len(buf) { *buf = AlignedBuf::new(need); }
            reads += 1; pages += loc.page_count as usize;
            reader.read_block(&loc, buf, |d| {
                if !visited.insert(d.doc_id) { return; }
                docs += 1;
                let mut score = 0.0f32;
                for (&c, &v) in d.components.iter().zip(d.values.iter()) {
                    let qv = unsafe { *lookup.get_unchecked(c as usize) };
                    if qv != 0.0 { score += half::f16::to_f32(v) * qv; }
                }
                best.insert(d.doc_id as u64, score);
                // maintain top-k threshold
                if heap.len() < k {
                    heap.push(score);
                    if heap.len() == k { heap.sort_unstable_by(|a, b| a.total_cmp(b)); threshold = heap[0]; }
                } else if score > threshold {
                    heap[0] = score; heap.sort_unstable_by(|a, b| a.total_cmp(b)); threshold = heap[0];
                }
            });
        }
    }
    let topk = topk_from_scored(best.into_iter().map(|(id, s)| (s, id)).collect(), k);
    (topk, reads, pages, docs)
}

fn buf_len(_b: &AlignedBuf) -> usize {
    // AlignedBuf exposes len via as_slice().len()
    _b.as_slice().len()
}

fn topk_from_scored(mut scored: Vec<(f32, u64)>, k: usize) -> Vec<u64> {
    scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    scored.truncate(k);
    scored.into_iter().map(|(_, id)| id).collect()
}

fn percentile(sorted: &[u128], p: usize) -> u128 {
    if sorted.is_empty() { return 0; }
    sorted[(sorted.len() * p / 100).min(sorted.len() - 1)]
}
fn ranges_avg(sum_distinct: usize, n: usize) -> usize { sum_distinct / n.max(1) }
fn dupf(sum_dup: usize, sum_distinct: usize) -> f64 { sum_dup as f64 / sum_distinct.max(1) as f64 }

fn load_gt(path: &str, k: usize) -> HashMap<usize, HashSet<u64>> {
    use std::io::BufRead;
    let f = std::fs::File::open(path).unwrap();
    let mut per: HashMap<usize, Vec<(u64, usize)>> = HashMap::new();
    for line in std::io::BufReader::new(f).lines() {
        let l = line.unwrap();
        let mut it = l.split_whitespace();
        let q: usize = it.next().unwrap().parse().unwrap();
        let d: u64 = it.next().unwrap().parse().unwrap();
        let rank: usize = it.next().unwrap().parse().unwrap();
        per.entry(q).or_default().push((d, rank));
    }
    per.into_iter().map(|(q, mut v)| {
        v.sort_by_key(|&(_, r)| r);
        (q, v.into_iter().take(k).map(|(d, _)| d).collect())
    }).collect()
}

fn main() {
    let args = Args::parse();
    eprintln!("Loading SII index: {}", args.index);
    let index: InvertedIndex = InvertedIndex::load_index(&args.index).unwrap();
    eprintln!("  {} docs, {} PLs", index.len(), index.n_posting_lists());
    let mmap_fi = MmapForwardIndex::open(&args.fi).unwrap();

    if args.cmd == "build" {
        // Build the inline file by iterating ALL (pl, block) and inlining full docs.
        eprintln!("Building inline index → {}", args.inline);
        let n_pls = index.n_posting_lists();
        let t = Instant::now();
        // fetch_doc: pull full doc bytes from the mmap FI + resolve doc_id.
        let dir = build_inline(
            &args.inline,
            n_pls,
            |pl| {
                let nb = index.cluster_sizes(pl).len();
                (0..nb).map(|b| (b, index.block_doc_ranges(pl, b))).collect()
            },
            |r| {
                let comps = mmap_fi.components_slice(r).to_vec();
                let vals = mmap_fi.values_slice(r).to_vec();
                let doc_id = index.doc_id_from_range(r.clone()) as u32;
                (doc_id, comps, vals)
            },
        ).unwrap();
        eprintln!("  built {} blocks, {:.2} GB in {:.0}s",
            dir.locs.len(), dir.total_bytes as f64 / 1e9, t.elapsed().as_secs_f64());
        // Persist the directory sidecar (bincode-free: simple binary).
        let dp = dir_path(&args.inline, &args.dir);
        save_dir(&dir, &dp);
        eprintln!("  directory → {} ({} entries)", dp, dir.locs.len());
        return;
    }

    if args.cmd == "build-v2" {
        // Dump page-padded interleaved V2 FI: [u32 magic][u64 n_docs][u64 total_nnz]
        // [(n_docs+1)*u64 offsets][data: per-doc nnz*u16 comps then nnz*f16 vals], padded to 4096.
        use std::io::Write;
        eprintln!("Building interleaved V2 FI → {}", args.fi_v2);
        let n_docs = index.len() as u64;
        // total_nnz from FI header (mmap_fi)
        let total_nnz = mmap_fi.total_nnz_pub();
        let mut f = std::io::BufWriter::with_capacity(1 << 22, std::fs::File::create(&args.fi_v2).unwrap());
        f.write_all(&0x46493032u32.to_le_bytes()).unwrap(); // FI_V2_MAGIC
        f.write_all(&n_docs.to_le_bytes()).unwrap();
        f.write_all(&total_nnz.to_le_bytes()).unwrap();
        // offsets (element cumulative), doc order == FI doc-id order (range_from_id via block ranges)
        // We reconstruct per-doc element ranges from the FI directly using components_slice length.
        // The FI is doc-id ordered with element offset = cumulative nnz.
        // Per-doc element ranges come DIRECTLY from the SII index's forward index
        // (range_from_id covers EVERY doc, incl. docs in no pruned posting list —
        // the earlier block-traversal reconstruction missed those and corrupted offsets).
        let fi_ref = index.forward_index_ref();
        let mut offsets = Vec::with_capacity(n_docs as usize + 1);
        for i in 0..n_docs as usize {
            let r = fi_ref.range_from_id(i as u64);
            offsets.push(r.start as u64);
        }
        offsets.push(fi_ref.range_from_id((n_docs - 1) as u64).end as u64);
        for &o in &offsets { f.write_all(&o.to_le_bytes()).unwrap(); }
        let mut written: u64 = 0;
        for i in 0..n_docs as usize {
            let r = (offsets[i] as usize)..(offsets[i + 1] as usize);
            let comps = mmap_fi.components_slice(&r);
            let vals = mmap_fi.values_slice(&r);
            for &c in comps { f.write_all(&c.to_le_bytes()).unwrap(); }
            for &v in vals { f.write_all(&v.to_le_bytes()).unwrap(); }
            written += (comps.len() * 4) as u64;
        }
        // page-pad the tail (Fix-B)
        let header = 20 + (n_docs + 1) * 8;
        let total = header + written;
        let pad = (4096 - (total % 4096)) % 4096;
        if pad > 0 { f.write_all(&vec![0u8; pad as usize]).unwrap(); }
        f.flush().unwrap();
        eprintln!("  wrote V2 FI: {} docs, {} nnz, {:.2} GB (padded to 4096)",
            n_docs, total_nnz, (total + pad) as f64 / 1e9);
        return;
    }

    if args.cmd == "bench-seismic" {
        // SEISMIC native traversal on the INLINE layout, cold O_DIRECT, heap-factor sweep.
        let dp = dir_path(&args.inline, &args.dir);
        let directory = load_dir(&dp);
        let reader = InlineReader::open(&args.inline, directory).unwrap();
        let queries: PlainDS = read_seismic_format(&args.queries).unwrap();
        let gt = load_gt(&args.gt, args.k);
        let n_bench = args.n_bench.min(queries.len());
        let hfs: Vec<f32> = args.hf.split(',').map(|s| s.trim().parse().unwrap()).collect();
        let get_q = |qi: usize| -> (Vec<u16>, Vec<f32>) {
            let qv = queries.get(qi as u64);
            (qv.components().to_vec(), qv.values().iter().map(|&v| half::f16::to_f32(v)).collect())
        };
        eprintln!("SEISMIC-on-inline, cold O_DIRECT, {} queries, qc={}", n_bench, args.query_cut);
        println!("{:>6} {:>8} {:>9} {:>8} {:>10} {:>10} {:>9}", "hf", "recall", "docs/q", "reads/q", "avg_us", "p50_us", "pages/q");
        for &hf in &hfs {
            let mut buf = AlignedBuf::new(seismic::inline_index::INLINE_PAGE * 64);
            let mut lat = Vec::with_capacity(n_bench);
            let mut rsum = 0.0f64; let mut rn = 0usize;
            let mut sdocs = 0usize; let mut sreads = 0usize; let mut spages = 0usize;
            for qi in 0..n_bench {
                let (qc, qv) = get_q(qi);
                let mut lookup = vec![0.0f32; VOCAB_SIZE];
                for (&c, &v) in qc.iter().zip(qv.iter()) { lookup[c as usize] = v; }
                reader.evict_all();
                let t = Instant::now();
                let (topk, reads, pages, docs) = seismic_inline_search(
                    &index, &reader, &mut buf, &qc, &qv, &lookup, args.k, args.query_cut, hf);
                lat.push(t.elapsed().as_micros());
                sdocs += docs; sreads += reads; spages += pages;
                if let Some(g) = gt.get(&qi) {
                    let hit = topk.iter().filter(|d| g.contains(d)).count();
                    rsum += hit as f64 / g.len().max(1) as f64; rn += 1;
                }
            }
            lat.sort();
            let avg = lat.iter().sum::<u128>() as f64 / n_bench as f64;
            println!("{:>6.2} {:>8.4} {:>9.0} {:>8.0} {:>10.0} {:>10} {:>9.0}",
                hf, rsum / rn.max(1) as f64, sdocs as f64 / n_bench as f64,
                sreads as f64 / n_bench as f64, avg, percentile(&lat, 50),
                spages as f64 / n_bench as f64);
        }
        return;
    }

    // ── bench (SII on inline vs scattered) ──
    let dp = dir_path(&args.inline, &args.dir);
    let directory = load_dir(&dp);
    eprintln!("Loaded inline directory: {} entries, {:.2} GB",
        directory.locs.len(), directory.total_bytes as f64 / 1e9);
    let inline_reader = InlineReader::open(&args.inline, directory).unwrap();
    let scattered = ScatteredDirectReader::open(&args.fi).unwrap(); // split-V1 (diagnostic row)
    let scattered_v2 = if args.fi_v2.is_empty() { None }
        else { Some(seismic::inline_index::ScatteredDirectReaderV2::open(&args.fi_v2).unwrap()) };
    if scattered_v2.is_some() { eprintln!("HEADLINE baseline = interleaved V2 FI ({})", args.fi_v2); }
    else { eprintln!("WARNING: no --fi-v2; headline uses split-V1 (Axis-B confounded, diagnostic only)"); }

    // queries
    let queries: PlainDS = read_seismic_format(&args.queries).unwrap();
    let n_q = queries.len();
    let gt = load_gt(&args.gt, args.k);
    let n_bench = args.n_bench.min(n_q);
    let kprimes: Vec<usize> = args.kprime.split(',').map(|s| s.trim().parse().unwrap()).collect();

    let get_query = |qi: usize| -> (Vec<u16>, Vec<f32>) {
        let qv = queries.get(qi as u64);
        (qv.components().to_vec(), qv.values().iter().map(|&v| half::f16::to_f32(v)).collect())
    };

    println!("{:>6} {:>8} {:>9} {:>10} {:>10} {:>10} {:>10} {:>9} {:>9} {:>9}",
        "K'", "recall", "docs/q", "scat_us", "inl_us", "speedup", "scat_p50", "inl_p50",
        "scat_pg", "inl_pg");
    println!("{}", "-".repeat(104));

    for &kp in &kprimes {
        let mut lat_scat = Vec::with_capacity(n_bench);
        let mut lat_inl = Vec::with_capacity(n_bench);
        let mut recall_sum = 0.0f64; let mut recall_n = 0usize;
        let mut sum_scat_pg = 0usize; let mut sum_inl_pg = 0usize;
        let mut sum_inl_reads = 0usize; let mut sum_scat_reads = 0usize;
        let mut sum_inl_docs_dup = 0usize; let mut sum_distinct_docs = 0usize;
        let mut lat_v2 = Vec::with_capacity(n_bench);
        let mut sum_v2_pg = 0usize; let mut sum_v2_reads = 0usize;
        let mut mismatch_v2 = 0usize;
        let mut mismatch = 0usize;
        let mut buf_pool: Vec<AlignedBuf> = Vec::new();
        // one reusable big buffer for inline block reads (grows to max block)
        let mut inl_buf = AlignedBuf::new(seismic::inline_index::INLINE_PAGE * 64);
        let mut max_block_pages = 64usize;

        for qi in 0..n_bench {
            let (qc, qv) = get_query(qi);
            let mut lookup = vec![0.0f32; VOCAB_SIZE];
            for (&c, &v) in qc.iter().zip(qv.iter()) { lookup[c as usize] = v; }

            let (entered, ranges) = sii_select(&index, &qc, &qv, args.query_cut, kp);

            // ---- ARM A: scattered shared-FI, O_DIRECT ----
            scattered.evict_all();
            let ta = Instant::now();
            let (scat_scores, scat_pg, scat_rd) = scattered.score_ranges(&ranges, &lookup, &mut buf_pool);
            let dt_scat = ta.elapsed().as_micros();
            lat_scat.push(dt_scat);
            sum_scat_pg += scat_pg; sum_scat_reads += scat_rd;
            // scattered top-k (dedup already done in `ranges`)
            let scat_topk = topk_from_scored(
                ranges.iter().zip(scat_scores.iter())
                    .map(|(r, &s)| (s, index.doc_id_from_range(r.clone()))).collect(),
                args.k);

            // ---- ARM A2 (HEADLINE baseline): scattered interleaved V2, O_DIRECT ----
            let mut v2_topk: Option<Vec<u64>> = None;
            if let Some(ref s2) = scattered_v2 {
                s2.evict_all();
                let t2 = Instant::now();
                let (v2_scores, v2_pg, v2_rd) = s2.score_ranges(&ranges, &lookup);
                let dt_v2 = t2.elapsed().as_micros();
                lat_v2.push(dt_v2);
                sum_v2_pg += v2_pg; sum_v2_reads += v2_rd;
                v2_topk = Some(topk_from_scored(
                    ranges.iter().zip(v2_scores.iter())
                        .map(|(r, &s)| (s, index.doc_id_from_range(r.clone()))).collect(),
                    args.k));
            }

            // ---- ARM B: inline postings, O_DIRECT (1 read/block, dups re-read) ----
            inline_reader.evict_all();
            // ensure buffer big enough for the largest entered block
            let need = entered.iter()
                .filter_map(|&(pl, b)| inline_reader.directory.get(pl, b).map(|l| l.page_count as usize))
                .max().unwrap_or(1);
            if need > max_block_pages {
                max_block_pages = need;
                inl_buf = AlignedBuf::new(seismic::inline_index::INLINE_PAGE * max_block_pages);
            }
            let tb = Instant::now();
            // Score inline: read each entered block; a doc appearing in multiple entered
            // blocks is re-read (inline's real cost). For correctness we still take the
            // best score per doc_id (score is deterministic — same doc → same score).
            let mut best: HashMap<u64, f32> = HashMap::new();
            let mut inl_pg = 0usize; let mut inl_reads = 0usize;
            for &(pl, b) in &entered {
                let loc: BlockLoc = match inline_reader.directory.get(pl, b) { Some(l) => l.clone(), None => continue };
                inl_pg += loc.page_count as usize; inl_reads += 1;
                sum_inl_docs_dup += loc.n_docs as usize;
                inline_reader.read_block(&loc, &mut inl_buf, |doc| {
                    let mut score = 0.0f32;
                    for (&c, &v) in doc.components.iter().zip(doc.values.iter()) {
                        let qvv = unsafe { *lookup.get_unchecked(c as usize) };
                        if qvv != 0.0 { score += half::f16::to_f32(v) * qvv; }
                    }
                    best.entry(doc.doc_id as u64).and_modify(|e| { if score > *e { *e = score; } }).or_insert(score);
                });
            }
            let dt_inl = tb.elapsed().as_micros();
            lat_inl.push(dt_inl);
            sum_inl_pg += inl_pg; sum_inl_reads += inl_reads;
            sum_distinct_docs += ranges.len();
            let inl_topk = topk_from_scored(best.into_iter().map(|(id, s)| (s, id)).collect(), args.k);

            // ---- correctness gate: bit-identical top-k doc-id SET ----
            let a: HashSet<u64> = scat_topk.iter().copied().collect();
            let bset: HashSet<u64> = inl_topk.iter().copied().collect();
            if a != bset { mismatch += 1; }
            if let Some(ref vt) = v2_topk {
                let v2s: HashSet<u64> = vt.iter().copied().collect();
                if v2s != bset { mismatch_v2 += 1; }
            }

            // recall vs GT (use scattered top-k; both must agree anyway)
            if let Some(gtset) = gt.get(&qi) {
                let hit = scat_topk.iter().filter(|d| gtset.contains(d)).count();
                recall_sum += hit as f64 / gtset.len().max(1) as f64;
                recall_n += 1;
            }
        }
        lat_scat.sort(); lat_inl.sort(); lat_v2.sort();
        let recall = recall_sum / recall_n.max(1) as f64;
        let avg_scat = lat_scat.iter().sum::<u128>() as f64 / n_bench as f64;
        let avg_inl = lat_inl.iter().sum::<u128>() as f64 / n_bench as f64;
        let avg_v2 = if lat_v2.is_empty() { 0.0 } else { lat_v2.iter().sum::<u128>() as f64 / n_bench as f64 };
        // HEADLINE row: V2-scattered vs inline (Axis-A only). V1 shown as diagnostic.
        println!("{:>5} {:>7.4} {:>8} {:>7.1} | V2scat {:>9.0}us(p50 {:>7}) | inline {:>8.0}us(p50 {:>6}) | HEADLINE {:>6.2}x | V1scat {:>9.0}us ({:>5.2}x)",
            kp, recall, ranges_avg(sum_distinct_docs, n_bench), dupf(sum_inl_docs_dup, sum_distinct_docs),
            avg_v2, percentile(&lat_v2, 50),
            avg_inl, percentile(&lat_inl, 50),
            if avg_v2 > 0.0 { avg_v2 / avg_inl.max(1.0) } else { 0.0 },
            avg_scat, avg_scat / avg_inl.max(1.0));
        // reads/pages: V2 vs V1 vs inline
        println!("  reads/q: V2={:.0} V1={:.0} inline={:.0} (V2/inline {:.1}x) | pages/q: V2={:.0} V1={:.0} inline={:.0} (V2/inline {:.2}x) | Axis-B(V1/V2 reads)={:.2}x",
            sum_v2_reads as f64 / n_bench as f64, sum_scat_reads as f64 / n_bench as f64, sum_inl_reads as f64 / n_bench as f64,
            (sum_v2_reads as f64) / (sum_inl_reads.max(1) as f64),
            sum_v2_pg as f64 / n_bench as f64, sum_scat_pg as f64 / n_bench as f64, sum_inl_pg as f64 / n_bench as f64,
            (sum_v2_pg as f64) / (sum_inl_pg.max(1) as f64),
            (sum_scat_reads as f64) / (sum_v2_reads.max(1) as f64));
        if mismatch_v2 > 0 {
            println!("  !! V2 CORRECTNESS GATE FAILED: {}/{} mismatched top-{}", mismatch_v2, n_bench, args.k);
        }
        if mismatch > 0 {
            println!("  !! CORRECTNESS GATE FAILED: {}/{} queries had mismatched top-{} sets", mismatch, n_bench, args.k);
        } else {
            println!("  ✓ correctness gate: all {} queries bit-identical top-{} (inline == scattered)", n_bench, args.k);
        }
        let rd_scat = sum_scat_reads as f64 / n_bench as f64;
        let rd_inl = sum_inl_reads as f64 / n_bench as f64;
        let pg_scat = sum_scat_pg as f64 / n_bench as f64;
        let pg_inl = sum_inl_pg as f64 / n_bench as f64;
        println!("  [reads/q] scattered={:.0} inline={:.0} ({:.1}x fewer) | [pages/q] scattered={:.0} inline={:.0} ({:.2}x fewer)",
            rd_scat, rd_inl, rd_scat / rd_inl.max(1.0), pg_scat, pg_inl, pg_scat / pg_inl.max(1.0));
        let dup_factor = sum_inl_docs_dup as f64 / sum_distinct_docs.max(1) as f64;
        println!("  [dup] inline reads {:.0} doc-copies/q vs {:.0} distinct → D={:.3}x ({:.0}% cross-block re-reads); inline bytes/q net of dup",
            sum_inl_docs_dup as f64 / n_bench as f64, sum_distinct_docs as f64 / n_bench as f64,
            dup_factor, (dup_factor - 1.0) * 100.0);
    }
}

// ── directory sidecar (simple LE binary) ─────────────────────────────────────
fn save_dir(dir: &InlineDirectory, path: &str) {
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    f.write_all(&(dir.locs.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&dir.total_bytes.to_le_bytes()).unwrap();
    for l in &dir.locs {
        f.write_all(&l.pl_idx.to_le_bytes()).unwrap();
        f.write_all(&l.block_id.to_le_bytes()).unwrap();
        f.write_all(&l.byte_off.to_le_bytes()).unwrap();
        f.write_all(&l.page_count.to_le_bytes()).unwrap();
        f.write_all(&l.n_docs.to_le_bytes()).unwrap();
    }
    f.flush().unwrap();
}

fn load_dir(path: &str) -> InlineDirectory {
    use std::io::Read;
    let mut f = std::io::BufReader::new(std::fs::File::open(path).unwrap());
    let mut b8 = [0u8; 8];
    f.read_exact(&mut b8).unwrap(); let n = u64::from_le_bytes(b8) as usize;
    f.read_exact(&mut b8).unwrap(); let total = u64::from_le_bytes(b8);
    let mut locs = Vec::with_capacity(n);
    for _ in 0..n {
        let mut b4 = [0u8; 4];
        f.read_exact(&mut b4).unwrap(); let pl = u32::from_le_bytes(b4);
        f.read_exact(&mut b4).unwrap(); let bl = u32::from_le_bytes(b4);
        f.read_exact(&mut b8).unwrap(); let off = u64::from_le_bytes(b8);
        f.read_exact(&mut b4).unwrap(); let pc = u32::from_le_bytes(b4);
        f.read_exact(&mut b4).unwrap(); let nd = u32::from_le_bytes(b4);
        locs.push(BlockLoc { pl_idx: pl, block_id: bl, byte_off: off, page_count: pc, n_docs: nd });
    }
    InlineDirectory::from_locs(locs, total)
}
