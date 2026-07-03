// Compute cluster (block) size statistics from a FixedOverheadIndex.
use clap::Parser;
use seismic::inverted_index::FixedOverheadIndex;

#[derive(Parser)]
struct Args {
    #[clap(long)]
    fixed_overhead: String,
}

fn main() {
    let args = Args::parse();
    let index = FixedOverheadIndex::load(&args.fixed_overhead).unwrap();
    let n_pls = index.n_posting_lists();

    let mut total_blocks: u64 = 0;
    let mut total_docs: u64 = 0;
    let mut min_b = usize::MAX;
    let mut max_b = 0usize;
    let mut singletons: u64 = 0; // blocks of size 1
    let mut hist = [0u64; 5]; // [1, 2-9, 10-19, 20-49, 50+]
    let mut all_sizes: Vec<usize> = Vec::new();

    for pl in 0..n_pls {
        for sz in index.cluster_sizes(pl) {
            total_blocks += 1;
            total_docs += sz as u64;
            min_b = min_b.min(sz);
            max_b = max_b.max(sz);
            if sz == 1 { singletons += 1; }
            match sz {
                1 => hist[0] += 1,
                2..=9 => hist[1] += 1,
                10..=19 => hist[2] += 1,
                20..=49 => hist[3] += 1,
                _ => hist[4] += 1,
            }
            all_sizes.push(sz);
        }
    }

    all_sizes.sort_unstable();
    let median = all_sizes[all_sizes.len() / 2];
    let p90 = all_sizes[all_sizes.len() * 90 / 100];
    let p99 = all_sizes[all_sizes.len() * 99 / 100];

    println!("=== Block / cluster size stats: {} ===", args.fixed_overhead);
    println!("posting lists           : {}", n_pls);
    println!("total docs (slots)      : {}", total_docs);
    println!("total blocks (clusters) : {}", total_blocks);
    println!("AVG block size          : {:.3} docs/block", total_docs as f64 / total_blocks as f64);
    println!("avg blocks per PL       : {:.2}", total_blocks as f64 / n_pls as f64);
    println!("avg PL length           : {:.2} docs/PL", total_docs as f64 / n_pls as f64);
    println!("min / median / max      : {} / {} / {}", min_b, median, max_b);
    println!("p90 / p99               : {} / {}", p90, p99);
    println!("singletons (size 1)     : {} ({:.2}%)", singletons, 100.0 * singletons as f64 / total_blocks as f64);
    println!("histogram:");
    println!("  size 1     : {:>10} ({:.1}%)", hist[0], 100.0*hist[0] as f64/total_blocks as f64);
    println!("  size 2-9   : {:>10} ({:.1}%)", hist[1], 100.0*hist[1] as f64/total_blocks as f64);
    println!("  size 10-19 : {:>10} ({:.1}%)", hist[2], 100.0*hist[2] as f64/total_blocks as f64);
    println!("  size 20-49 : {:>10} ({:.1}%)", hist[3], 100.0*hist[3] as f64/total_blocks as f64);
    println!("  size 50+   : {:>10} ({:.1}%)", hist[4], 100.0*hist[4] as f64/total_blocks as f64);
}
