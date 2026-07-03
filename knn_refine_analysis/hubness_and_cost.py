#!/usr/bin/env python3
"""
(A) In-degree / hubness census of the raw flat k-NN graph.
(B) Cost-matched coverage: raw out-edges vs a symmetrized (reverse-augmented)
    graph at EQUAL docs/query (the project's true cost axis = |S~| rescored).

Why cost-matching matters: adding reverse edges raises recall but also enlarges
the candidate union S~ (more rescoring + more disk rows). Comparing raw-n_knn=10
to reverse-augmented is only fair on the recall-vs-(docs/query) frontier, exactly
how this project judges SII configs. We approximate per-query cost by the mean
union size |S~| across eval queries, and compare configs at matched |S~|.

Read-only inputs; prints a report (no files written).
"""
import struct
import time
import numpy as np

ROOT = "/home/ec2-user/seismic"
FLAT = f"{ROOT}/indexes/seismic_bench.knn.flat"
GT_TSV = f"{ROOT}/data/groundtruth.tsv"
SEEDDIR = f"{ROOT}/exp1_knn_rerun_results"
K = 10
MAGIC = 0x4B4E4E464C415430


def load_flat_graph(path):
    with open(path, "rb") as f:
        magic, n_vecs, dim = struct.unpack("<QQQ", f.read(24))
    assert magic == MAGIC
    g = np.memmap(path, dtype=np.uint32, mode="r", offset=24, shape=(n_vecs, dim))
    return g, n_vecs, dim


def load_map(path, col=1):
    m = {}
    with open(path) as f:
        for line in f:
            p = line.split("\t")
            if len(p) < 2:
                continue
            q = int(p[0])
            if col == "gtrank":
                if int(p[2]) <= K:
                    m.setdefault(q, []).append(int(p[1]))
            else:
                m.setdefault(q, []).append(int(p[1]))
    return {q: np.array(v, dtype=np.int64) for q, v in m.items()}


def main():
    t0 = time.time()
    g, n_vecs, dim = load_flat_graph(FLAT)
    flat = np.asarray(g).reshape(-1)

    # ---------------- (A) In-degree census ----------------
    print("=" * 70)
    print("(A) GLOBAL IN-DEGREE / HUBNESS CENSUS  (raw out-degree =", dim, ")")
    print("=" * 70)
    indeg = np.bincount(flat, minlength=n_vecs).astype(np.int64)
    total_edges = int(flat.shape[0])
    print(f"  nodes                : {n_vecs}")
    print(f"  directed edges       : {total_edges}  (= n_vecs*dim)")
    print(f"  mean in-degree       : {indeg.mean():.3f}  (== out-degree {dim}, as expected)")
    pct = [50, 90, 99, 99.9, 99.99, 100]
    qs = np.percentile(indeg, pct)
    for p, v in zip(pct, qs):
        print(f"    in-degree p{p:<6}: {v:.0f}")
    z = int((indeg == 0).sum())
    print(f"  in-degree==0 nodes   : {z}  ({z/n_vecs*100:.2f}%)  <- unreachable by ANY out-edge refine")
    print(f"                          (reverse edges are the ONLY way to ever reach these)")
    # hub mass: share of all incoming edges absorbed by the top-k hubs
    order = np.argsort(indeg)[::-1]
    for topfrac in (0.0001, 0.001, 0.01, 0.05):
        ntop = max(1, int(n_vecs * topfrac))
        mass = indeg[order[:ntop]].sum() / total_edges
        print(f"  top {topfrac*100:6.3f}% hubs absorb {mass*100:5.1f}% of all incoming edges")

    # ---------------- (B) Cost-matched coverage ----------------
    # Build a config-sweep on two graph variants and report (mean |S~|, recall).
    # raw[n]      : seeds + first n out-neighbours of each seed
    # revaug[n]   : seeds + first n out-neighbours, where the adjacency is the
    #               SYMMETRIZED graph (union of out + in edges), capped at n per seed.
    # We approximate revaug cheaply: a missed GT doc is reverse-recoverable iff it
    # points to a seed; but to price it we must count the union-size growth too.
    print("\n" + "=" * 70)
    print("(B) COST-MATCHED COVERAGE: raw vs reverse-augmented adjacency")
    print("    cost = mean |S~| (candidates rescored per query)")
    print("=" * 70)

    gt = load_map(GT_TSV, col="gtrank")
    for qc, hf in [(3, "0.70"), (10, "0.70")]:
        sf = f"{SEEDDIR}/results_qc{qc}_hf{hf}_nk0.tsv"
        seeds = load_map(sf)
        eqs = sorted(set(seeds) & set(gt))

        # Precompute, per seed-node, its reverse neighbours among the corpus is too
        # expensive globally; instead we price symmetrization the way the engine
        # would pay it: the reverse-augmented neighbour list of a seed s is
        #   out(s)  ∪  {d : s ∈ out(d)} .
        # The second set is exactly the in-neighbours of s. We compute per-query
        # union sizes and recall for both variants across n_knn.
        # For tractability we use full dim for the "max" rows and report the curve
        # by truncating the OUT part to n (reverse part is inherently variable).
        print(f"\n  --- qc={qc} hf={hf}  ({len(eqs)} queries) ---")
        print(f"    {'variant':<10} {'n':>3} {'mean|S~|':>9} {'recall':>8}")
        # in-neighbour lists for seed nodes only (cheap: gather over flat once via mask is costly;
        # do per-query local inversion using a dict over this query's first-hop edges is wrong.
        # Instead: for reverse, a doc d reverse-hits seed set S iff out(d) ∩ S != {}.
        # Pricing reverse union growth requires, per seed s, the set {d : s in out(d)}.
        # We build a global CSR of reverse adjacency ONCE (memory ~ total_edges*4*2).
        # Guard so we only build it the first time.
        if "rev_csr" not in dir():
            pass
        # Build reverse CSR once (outside loop ideally; build lazily here, cache on func attr)
        if not hasattr(main, "_revcsr"):
            tt = time.time()
            src = np.repeat(np.arange(n_vecs, dtype=np.int64), dim)  # edge u->flat[u]
            dst = flat.astype(np.int64)
            order2 = np.argsort(dst, kind="stable")
            dst_sorted = dst[order2]
            src_by_dst = src[order2]
            counts = np.bincount(dst_sorted, minlength=n_vecs)
            indptr = np.zeros(n_vecs + 1, dtype=np.int64)
            np.cumsum(counts, out=indptr[1:])
            main._revcsr = (indptr, src_by_dst)
            print(f"    (built reverse-CSR in {time.time()-tt:.1f}s)")
        indptr, rev = main._revcsr

        for n in [0, 2, 4, 6, 8, 10]:
            raw_cost = raw_hit = 0.0
            rev_cost = rev_hit = 0.0
            for q in eqs:
                S = seeds[q]
                Sset = set(S.tolist())
                G = gt[q]
                # raw out
                if n == 0:
                    Uraw = Sset
                else:
                    nb = g[S, :n].reshape(-1)
                    Uraw = Sset | set(int(x) for x in nb)
                raw_cost += len(Uraw)
                raw_hit += sum(1 for d in G.tolist() if d in Uraw) / len(G)
                # reverse-augmented: union of out(s)[:n] AND in-neighbours of s,
                # capped so each seed contributes at most n reverse ids (fair degree budget)
                Urev = set(Sset)
                if n > 0:
                    Urev |= set(int(x) for x in g[S, :n].reshape(-1))
                    for s in S.tolist():
                        rin = rev[indptr[s]:indptr[s + 1]]
                        if rin.size:
                            Urev.update(int(x) for x in rin[:n])
                rev_cost += len(Urev)
                rev_hit += sum(1 for d in G.tolist() if d in Urev) / len(G)
            nq = len(eqs)
            print(f"    {'raw':<10} {n:>3} {raw_cost/nq:>9.2f} {raw_hit/nq:>8.4f}")
            print(f"    {'rev-aug':<10} {n:>3} {rev_cost/nq:>9.2f} {rev_hit/nq:>8.4f}")

    print(f"\nDone ({time.time()-t0:.1f}s).")


if __name__ == "__main__":
    main()
