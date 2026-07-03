#!/usr/bin/env python3
"""
Offline coverage model for SEISMIC 1-hop k-NN graph refinement.

Identity exploited (exact, not approximate):
  GT[q] is the exact dot-product top-k over the whole corpus, and SEISMIC scores
  every *visited/candidate* document with its exact dot product. So if a GT doc d
  lands in the candidate union S~ (= seeds plus their expanded neighbours), d's true
  score is one of the k highest in the corpus and it necessarily survives into the
  output top-k. Hence  GT ∩ top-k(S~) = GT ∩ S~  and

      recall@k(q) = |GT[q] ∩ S~(q)| / |GT[q]|.

This needs only: the seed top-k (the n_knn=0 SII output), the flat k-NN graph
adjacency, and groundtruth.tsv. No index load, no rebuild, no dot products.

We use it for three things:
  (1) VALIDATE the model by reproducing the Rust sweep's recall at n_knn=0..10
      for the RAW graph (must match exp1_knn_rerun summary.csv).
  (2) DECOMPOSE every missed GT doc (d in GT, d not in seed set S) by how it could
      be recovered:
         out   : d in U_{s in S} G[s]              (current system, raw out-edges)
         rev   : G[d] ∩ S != {}                    (d points at a seed => reverse edge)
         hop2  : d in U_{s in S} U_{n in G[s]} G[n] (NN-Descent-style 2-hop)
         none  : unreachable by any of the above
      This tests whether in-degree is the bottleneck (rev big) or misses are simply
      unreachable (none big => graph refinement is the wrong lever; fix the seeds).

Read-only on all inputs. Writes only under knn_refine_analysis/.
"""
import os
import struct
import sys
import time
import numpy as np

ROOT = "/home/ec2-user/seismic"
FLAT = f"{ROOT}/indexes/seismic_bench.knn.flat"
GT_TSV = f"{ROOT}/data/groundtruth.tsv"
SEEDDIR = f"{ROOT}/exp1_knn_rerun_results"
SUMMARY = f"{ROOT}/exp1_knn_rerun_results/summary.csv"
OUTDIR = f"{ROOT}/knn_refine_analysis"
K = 10
MAGIC = 0x4B4E4E464C415430


def load_flat_graph(path):
    with open(path, "rb") as f:
        magic, n_vecs, dim = struct.unpack("<QQQ", f.read(24))
    assert magic == MAGIC, f"bad magic 0x{magic:x}"
    g = np.memmap(path, dtype=np.uint32, mode="r", offset=24, shape=(n_vecs, dim))
    return g, n_vecs, dim


def load_gt(path, k):
    """query_idx -> np.array of the top-k doc ids (rank<=k). Mirrors the Rust sweep."""
    gt = {}
    with open(path) as f:
        for line in f:
            p = line.split("\t")
            if len(p) < 3:
                continue
            q, d, rank = int(p[0]), int(p[1]), int(p[2])
            if rank <= k:
                gt.setdefault(q, []).append(d)
    return {q: np.array(v, dtype=np.uint64) for q, v in gt.items()}


def load_seeds(path):
    """query_idx -> np.array of seed doc ids (the n_knn=0 SII top-k output)."""
    seeds = {}
    with open(path) as f:
        for line in f:
            p = line.split("\t")
            if len(p) < 2:
                continue
            q, d = int(p[0]), int(p[1])
            seeds.setdefault(q, []).append(d)
    return {q: np.array(v, dtype=np.uint64) for q, v in seeds.items()}


def load_summary(path):
    """(qc, '%.2f'hf, nknn) -> recall_at_10 from the validated Rust run."""
    ref = {}
    with open(path) as f:
        next(f)
        for line in f:
            c = line.strip().split(",")
            if len(c) < 5:
                continue
            ref[(int(c[0]), f"{float(c[1]):.2f}", int(c[2]))] = float(c[4])
    return ref


def expand_rawout(S, g, n_knn):
    """S~ = S ∪ {first n_knn out-neighbours of each seed}."""
    if n_knn == 0:
        return set(int(x) for x in S)
    nbrs = g[S.astype(np.int64), :n_knn].reshape(-1)
    out = set(int(x) for x in S)
    out.update(int(x) for x in nbrs)
    return out


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    t0 = time.time()
    print("Loading flat graph ...", flush=True)
    g, n_vecs, dim = load_flat_graph(FLAT)
    print(f"  n_vecs={n_vecs} dim={dim}  ({time.time()-t0:.1f}s)", flush=True)

    gt = load_gt(GT_TSV, K)
    print(f"  GT queries={len(gt)}  (avg |GT|={np.mean([len(v) for v in gt.values()]):.2f})")
    ref = load_summary(SUMMARY)

    configs = [(3, "0.70"), (10, "0.70")]
    nknn_grid = [0, 2, 4, 6, 8, 10]

    for qc, hf in configs:
        sf = f"{SEEDDIR}/results_qc{qc}_hf{hf}_nk0.tsv"
        if not os.path.exists(sf):
            print(f"!! missing seed file {sf}; skipping")
            continue
        seeds = load_seeds(sf)
        qs = sorted(set(seeds) & set(gt))
        print("\n" + "=" * 78)
        print(f"CONFIG qc={qc} hf={hf}  ({len(qs)} eval queries)")
        print("=" * 78)

        # ---------- (1) VALIDATION: raw-graph coverage recall vs Rust ----------
        print("\n[1] Coverage-model recall vs Rust summary.csv (RAW graph):")
        print(f"    {'n_knn':>5} {'model':>8} {'rust':>8} {'Δ':>9}")
        for nk in nknn_grid:
            rec = 0.0
            for q in qs:
                S = seeds[q]
                stil = expand_rawout(S, g, nk)
                G = gt[q]
                hit = sum(1 for d in G.tolist() if d in stil)
                rec += hit / len(G)
            rec /= len(qs)
            rust = ref.get((qc, f"{float(hf):.2f}", nk), float("nan"))
            print(f"    {nk:>5} {rec:>8.4f} {rust:>8.4f} {rec-rust:>+9.4f}")

        # ---------- (2) REACHABILITY DECOMPOSITION of missed GT docs ----------
        # Buckets are evaluated at full out-degree n_knn=dim (the strongest the
        # current graph can do), so "none" is the true unreachable residual.
        print(f"\n[2] Missed-GT reachability (out-degree={dim}; cumulative recall):")
        tot_gt = 0
        tot_seed_hit = 0          # d already in seeds
        c_out = 0                 # recoverable by raw out-edges (current system)
        c_rev = 0                 # additionally by reverse edges (symmetrization)
        c_hop2 = 0                # additionally by 2-hop
        c_none = 0                # unreachable
        for q in qs:
            S = seeds[q]
            Sset = set(int(x) for x in S)
            # first hop neighbour pool of all seeds
            h1 = g[S.astype(np.int64), :].reshape(-1)
            h1set = set(int(x) for x in h1)
            # 2-hop pool (neighbours of first-hop neighbours)
            h1u = np.array(sorted(h1set), dtype=np.int64)
            h2 = g[h1u, :].reshape(-1)
            h2set = set(int(x) for x in h2)
            for d in gt[q].tolist():
                tot_gt += 1
                if d in Sset:
                    tot_seed_hit += 1
                    continue
                if d in h1set:                     # some seed -> d
                    c_out += 1
                elif Sset & set(int(x) for x in g[d]):  # d -> some seed (reverse)
                    c_rev += 1
                elif d in h2set:
                    c_hop2 += 1
                else:
                    c_none += 1
        base = tot_seed_hit / tot_gt
        r_out = (tot_seed_hit + c_out) / tot_gt
        r_rev = (tot_seed_hit + c_out + c_rev) / tot_gt
        r_hop2 = (tot_seed_hit + c_out + c_rev + c_hop2) / tot_gt
        gap = 1.0 - base
        print(f"    total GT docs           : {tot_gt}")
        print(f"    seed recall (n_knn=0)   : {base:.4f}   (gap to fix = {gap:.4f})")
        print(f"    + raw out-edge  -> recall {r_out:.4f}   (+{c_out/tot_gt:.4f}, ={c_out/ (gap*tot_gt) *100:5.1f}% of gap)  [CURRENT SYSTEM]")
        print(f"    + reverse edge  -> recall {r_rev:.4f}   (+{c_rev/tot_gt:.4f}, ={c_rev/ (gap*tot_gt) *100:5.1f}% of gap)  [EXP #2 symmetrize]")
        print(f"    + 2-hop         -> recall {r_hop2:.4f}   (+{c_hop2/tot_gt:.4f}, ={c_hop2/(gap*tot_gt)*100:5.1f}% of gap)  [NN-Descent reach]")
        print(f"    unreachable (none)      : {c_none} = {c_none/tot_gt:.4f} of all GT, {c_none/(gap*tot_gt)*100:.1f}% of gap  [graph CANNOT help]")

    print(f"\nDone ({time.time()-t0:.1f}s).")


if __name__ == "__main__":
    main()
