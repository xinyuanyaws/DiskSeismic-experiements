#!/usr/bin/env python3
"""
Compare three k-NN graphs on the validated coverage identity
    recall@10(q) = |GT[q] ∩ S~(q)| / |GT[q]|        (exact; see coverage_model.py)

Graphs:
  approx_k10  : shipped SeismicWave graph (query_cut=10, heap_factor=0.7)  -> seismic_bench.knn.flat (dim 10)
  unpruned_k10: this run, down-sliced to first 10 cols (query_cut=400, hf=0) -> unpruned_k20 flat[:, :10]
  unpruned_k20: this run, full 20 neighbours                                 -> unpruned_k20 flat

Questions:
  Q1 exact-vs-approx: does removing query-time pruning shrink the 36% unreachable wall?
  Q2 κ10-vs-κ20     : how much does doubling out-degree add (at its docs/query cost)?

For each graph: reachability decomposition of the seed gap (out / +reverse / +2hop /
unreachable) at qc3/hf0.70, plus recall@(n_knn) on the recall-vs-docs/query frontier.
Read-only. Prints a report.
"""
import struct, time
import numpy as np

ROOT = "/home/ec2-user/seismic"
GT_TSV = f"{ROOT}/data/groundtruth.tsv"
SEEDDIR = f"{ROOT}/exp1_knn_rerun_results"
APPROX = f"{ROOT}/indexes/seismic_bench.knn.flat"
UNPRUNED = f"{ROOT}/indexes/seismic_bench_unpruned_k20.knn.flat"
K = 10
MAGIC = 0x4B4E4E464C415430


def load_flat(path):
    with open(path, "rb") as f:
        magic, n, dim = struct.unpack("<QQQ", f.read(24))
    assert magic == MAGIC, f"bad magic {path}"
    return np.memmap(path, dtype=np.uint32, mode="r", offset=24, shape=(n, dim)), n, dim


def load_map(path, gtrank=False):
    m = {}
    with open(path) as f:
        for line in f:
            p = line.split("\t")
            if len(p) < 2:
                continue
            q = int(p[0])
            if gtrank:
                if int(p[2]) <= K:
                    m.setdefault(q, []).append(int(p[1]))
            else:
                m.setdefault(q, []).append(int(p[1]))
    return {q: np.array(v, dtype=np.int64) for q, v in m.items()}


def decompose(seeds, gt, g, dim, eqs):
    """Reachability buckets of the seed gap, using out-degree=dim."""
    tot = seed_hit = c_out = c_rev = c_hop2 = c_none = 0
    for q in eqs:
        S = seeds[q]
        Sset = set(int(x) for x in S)
        h1 = g[S, :].reshape(-1)
        h1set = set(int(x) for x in h1)
        h1u = np.array(sorted(h1set), dtype=np.int64)
        h2set = set(int(x) for x in g[h1u, :].reshape(-1))
        for d in gt[q].tolist():
            tot += 1
            if d in Sset:
                seed_hit += 1
            elif d in h1set:
                c_out += 1
            elif Sset & set(int(x) for x in g[d]):
                c_rev += 1
            elif d in h2set:
                c_hop2 += 1
            else:
                c_none += 1
    return tot, seed_hit, c_out, c_rev, c_hop2, c_none


def frontier(seeds, gt, g, eqs, ncols, ns):
    """(mean |S~|, recall) over n_knn in ns, raw out-edge expansion truncated to ncols."""
    out = []
    for n in ns:
        nn = min(n, ncols)
        cost = hit = 0.0
        for q in eqs:
            S = seeds[q]
            U = set(int(x) for x in S)
            if nn > 0:
                U |= set(int(x) for x in g[S, :nn].reshape(-1))
            cost += len(U)
            G = gt[q]
            hit += sum(1 for d in G.tolist() if d in U) / len(G)
        out.append((n, cost / len(eqs), hit / len(eqs)))
    return out


def main():
    t0 = time.time()
    gt = load_map(GT_TSV, gtrank=True)
    ga, na, da = load_flat(APPROX)
    gu, nu, du = load_flat(UNPRUNED)
    print(f"approx  flat: n={na} dim={da}")
    print(f"unpruned flat: n={nu} dim={du}  (build 15.34h, κ=20)")
    assert na == nu

    graphs = [
        ("approx_k10", ga, da),
        ("unpruned_k10", gu, 10),   # down-slice: first 10 cols of κ=20
        ("unpruned_k20", gu, 20),
    ]

    for qc, hf in [(3, "0.70"), (10, "0.70")]:
        seeds = load_map(f"{SEEDDIR}/results_qc{qc}_hf{hf}_nk0.tsv")
        eqs = sorted(set(seeds) & set(gt))
        print("\n" + "=" * 74)
        print(f"CONFIG qc={qc} hf={hf}  ({len(eqs)} queries)")
        print("=" * 74)

        print("\n[A] Reachability decomposition of the seed gap (out-degree = graph dim):")
        print(f"    {'graph':<14}{'seedR':>7}{'+out':>8}{'+rev':>8}{'+2hop':>8}{'unreach%gap':>13}")
        for name, g, dim in graphs:
            tot, sh, co, cr, ch, cn = decompose(seeds, gt, g, dim, eqs)
            gap = tot - sh
            base = sh / tot
            r_out = (sh + co) / tot
            r_rev = (sh + co + cr) / tot
            r_h2 = (sh + co + cr + ch) / tot
            print(f"    {name:<14}{base:>7.4f}{r_out:>8.4f}{r_rev:>8.4f}{r_h2:>8.4f}"
                  f"{cn/gap*100:>11.1f}%  ({cn} docs)")

        print("\n[B] recall-vs-docs/query frontier (raw out-edge expansion):")
        print(f"    {'graph':<14}{'n_knn':>6}{'mean|S~|':>10}{'recall':>9}")
        ns = [0, 2, 4, 6, 8, 10, 14, 20]
        for name, g, dim in graphs:
            for (n, cost, rec) in frontier(seeds, gt, g, eqs, dim, ns):
                if n <= dim:
                    print(f"    {name:<14}{n:>6}{cost:>10.2f}{rec:>9.4f}")

    print(f"\nDone ({time.time()-t0:.1f}s).")


if __name__ == "__main__":
    main()
