// EE recall + docs/read sweep for SEISMIC (RAM).
// Compares, at fixed query_cut + heap_factor:
//   (1) original          : first_sorted=false, ee_alpha=0  (EE disabled)
//   (2) first_sorted       : first_sorted=true,  ee_alpha=0
//   (3) EE+first_sorted    : first_sorted=true,  ee_alpha sweep
//   (4) EE only            : first_sorted=false, ee_alpha sweep
// Reports recall@10 and docs_scored/query (docs actually read from the forward index).
use std::cmp;
use clap::Parser;
use half::f16;
use seismic::InvertedIndexBase;
use vectorium::{
    Dataset, DotProduct, PlainSparseDataset, SparseVectorView, read_seismic_format, IndexSerializer,
};

#[derive(Parser, Debug)]
struct Args {
    #[clap(short, long)]
    index_file: String,
    #[clap(short, long)]
    query_file: String,
    #[clap(long)]
    gt: String,
    #[clap(short, long, default_value_t = 10)]
    k: usize,
    #[clap(long, default_value_t = 5)]
    query_cut: usize,
    #[clap(long, default_value_t = 0.8)]
    heap_factor: f32,
    #[clap(long, default_value_t = 15)]
    ee_m: usize,
    /// Comma-separated alpha values to sweep (0.0 = EE disabled baseline)
    #[clap(long, default_value = "0.0,0.5,0.6,0.7,0.8,0.9,1.0")]
    ee_alpha: String,
    #[clap(long, default_value_t = false)]
    adaptive_m: bool,
    #[clap(long, default_value_t = 6980)]
    n_queries: usize,
}

type DS = PlainSparseDataset<u16, f16, DotProduct>;

fn load_gt(path: &str, k: usize) -> Vec<Vec<u32>> {
    let txt = std::fs::read_to_string(path).unwrap();
    let mut per: std::collections::BTreeMap<u32, Vec<(u32, u32)>> = Default::default();
    for line in txt.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 3 { continue; }
        let q: u32 = f[0].parse().unwrap();
        let d: u32 = f[1].parse().unwrap();
        let rank: u32 = f[2].parse().unwrap_or(0);
        per.entry(q).or_default().push((rank, d));
    }
    let mut out = Vec::new();
    for (_q, mut v) in per {
        v.sort_by_key(|x| x.0);
        out.push(v.into_iter().map(|x| x.1).take(k).collect());
    }
    out
}

fn recall_at_k(got: &[u64], gt: &[u32], k: usize) -> f64 {
    if gt.is_empty() { return 0.0; }
    let g: std::collections::HashSet<u64> = got.iter().take(k).copied().collect();
    let hit = gt.iter().take(k).filter(|d| g.contains(&(**d as u64))).count();
    hit as f64 / gt.len().min(k) as f64
}

fn run(index: &InvertedIndexBase<DS>, queries: &PlainSparseDataset<u16, f16, DotProduct>, gt: &[Vec<u32>], k: usize, qc: usize,
       hf: f32, fs: bool, ee_m: usize, alpha: f32, adaptive: bool, nq: usize) -> (f64, f64) {
    let mut recall_sum = 0.0;
    let mut docs_sum = 0usize;
    let n = cmp::min(nq, queries.len());
    for qi in 0..n {
        let qv = queries.get(qi as u64);
        let comps: Vec<u16> = qv.components().to_vec();
        let vals: Vec<f32> = qv.values().iter().map(|v| f16::to_f32(*v)).collect();
        let view = SparseVectorView::new(&comps, &vals);
        let (results, stats) = index.search_ee_stats(view, k, qc, hf, 0, fs, ee_m, alpha, adaptive);
        let got: Vec<u64> = results.iter().map(|r| r.vector).collect();
        recall_sum += recall_at_k(&got, &gt[qi], k);
        docs_sum += stats.docs_scored;
    }
    (recall_sum / n as f64, docs_sum as f64 / n as f64)
}

fn main() {
    let args = Args::parse();
    let index: InvertedIndexBase<DS> =
        InvertedIndexBase::load_index(&args.index_file).expect("load index");
    let queries: PlainSparseDataset<u16, f16, DotProduct> = read_seismic_format(&args.query_file).unwrap();
    let gt = load_gt(&args.gt, args.k);
    let alphas: Vec<f32> = args.ee_alpha.split(',').map(|s| s.trim().parse().unwrap()).collect();

    println!("# EE recall/docs sweep | qc={} hf={} ee_m={} adaptive_m={} n={}",
        args.query_cut, args.heap_factor, args.ee_m, args.adaptive_m, args.n_queries);
    println!("config,first_sorted,ee_alpha,recall_at10,docs_per_query");

    // Baselines (alpha=0 => EE off)
    let (r, d) = run(&index, &queries, &gt, args.k, args.query_cut, args.heap_factor,
                     false, args.ee_m, 0.0, args.adaptive_m, args.n_queries);
    println!("original,false,0.0,{:.6},{:.1}", r, d);
    let (r, d) = run(&index, &queries, &gt, args.k, args.query_cut, args.heap_factor,
                     true, args.ee_m, 0.0, args.adaptive_m, args.n_queries);
    println!("first_sorted,true,0.0,{:.6},{:.1}", r, d);

    // EE sweeps
    for &a in &alphas {
        if a == 0.0 { continue; }
        let (r, d) = run(&index, &queries, &gt, args.k, args.query_cut, args.heap_factor,
                         true, args.ee_m, a, args.adaptive_m, args.n_queries);
        println!("ee+first_sorted,true,{:.2},{:.6},{:.1}", a, r, d);
    }
    for &a in &alphas {
        if a == 0.0 { continue; }
        let (r, d) = run(&index, &queries, &gt, args.k, args.query_cut, args.heap_factor,
                         false, args.ee_m, a, args.adaptive_m, args.n_queries);
        println!("ee_only,false,{:.2},{:.6},{:.1}", a, r, d);
    }
}
