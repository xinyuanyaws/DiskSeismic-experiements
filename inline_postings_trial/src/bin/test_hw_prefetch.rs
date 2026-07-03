use std::hint::black_box;
use std::time::Instant;
use half::f16;
use seismic::inverted_index::MmapForwardIndexV2;
use vectorium::{Dataset, DotProduct, PlainSparseDataset, PlainSparseQuantizer, SparseVectorView, QueryEvaluator, VectorEncoder, Distance, read_seismic_format};

type PlainDS = PlainSparseDataset<u16, f16, DotProduct>;

fn main() {
    let fi = MmapForwardIndexV2::open("indexes/forward_index_v2.flat").unwrap();
    let queries: PlainDS = read_seismic_format("data/queries.bin").unwrap();

    let qv = queries.get(0);
    let qcomps: Vec<u16> = qv.components().to_vec();
    let qvals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();

    // Collect 1138 doc ranges evenly spaced
    let offsets = unsafe {
        let count = fi.n_docs() as usize + 1;
        std::slice::from_raw_parts(fi.mmap_ptr().add(20) as *const u64, count)
    };
    let step = fi.n_docs() as usize / 1138;
    let ranges: Vec<std::ops::Range<usize>> = (0..1138)
        .map(|i| {
            let idx = i * step;
            offsets[idx] as usize..offsets[idx + 1] as usize
        })
        .collect();

    let encoder = PlainSparseQuantizer::<u16, f16, DotProduct>::new(32768, 32768);

    // Warm all pages
    for r in &ranges { let _ = black_box(fi.get_view(r)); }

    let n_iters = 200;

    // === A: per-doc madvise ===
    let mut sum_a = 0.0f64;
    let t = Instant::now();
    for _ in 0..n_iters {
        let query_view = SparseVectorView::new(&qcomps, &qvals);
        let evaluator = encoder.query_evaluator(query_view);
        for i in 0..ranges.len() {
            if i + 16 < ranges.len() { fi.prefetch(&ranges[i + 16]); }
            let vec = fi.get_view(&ranges[i]);
            sum_a += evaluator.compute_distance(vec).distance() as f64;
        }
    }
    let time_a = t.elapsed().as_micros();
    black_box(sum_a);

    // === B: hw prefetch only ===
    let mut sum_b = 0.0f64;
    let t = Instant::now();
    for _ in 0..n_iters {
        let query_view = SparseVectorView::new(&qcomps, &qvals);
        let evaluator = encoder.query_evaluator(query_view);
        for i in 0..ranges.len() {
            if i + 16 < ranges.len() {
                let ahead = &ranges[i + 16];
                let nnz = ahead.end - ahead.start;
                let byte_base = fi.data_byte_offset() + ahead.start * 4;
                let ptr = unsafe { fi.mmap_ptr().add(byte_base) };
                let len = (nnz * 4).min(256);
                let mut off = 0;
                while off < len {
                    unsafe { std::arch::x86_64::_mm_prefetch::<1>(ptr.add(off) as *const i8); }
                    off += 64;
                }
            }
            let vec = fi.get_view(&ranges[i]);
            sum_b += evaluator.compute_distance(vec).distance() as f64;
        }
    }
    let time_b = t.elapsed().as_micros();
    black_box(sum_b);

    // === C: no prefetch ===
    let mut sum_c = 0.0f64;
    let t = Instant::now();
    for _ in 0..n_iters {
        let query_view = SparseVectorView::new(&qcomps, &qvals);
        let evaluator = encoder.query_evaluator(query_view);
        for i in 0..ranges.len() {
            let vec = fi.get_view(&ranges[i]);
            sum_c += evaluator.compute_distance(vec).distance() as f64;
        }
    }
    let time_c = t.elapsed().as_micros();
    black_box(sum_c);

    let avg_a = time_a / n_iters as u128;
    let avg_b = time_b / n_iters as u128;
    let avg_c = time_c / n_iters as u128;

    println!("Scoring 1138 docs × {} iters (pages warm, evaluator):", n_iters);
    println!("  A) per-doc madvise:   {} μs/iter ({:.2} μs/doc)", avg_a, avg_a as f64 / 1138.0);
    println!("  B) hw prefetch only:  {} μs/iter ({:.2} μs/doc)", avg_b, avg_b as f64 / 1138.0);
    println!("  C) no prefetch:       {} μs/iter ({:.2} μs/doc)", avg_c, avg_c as f64 / 1138.0);
    println!("  Speedup A→B: {:.2}×", time_a as f64 / time_b as f64);
}
