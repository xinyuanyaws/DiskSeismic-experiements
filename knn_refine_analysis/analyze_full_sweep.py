#!/usr/bin/env python3
"""
Analyze the full parameter sweep (full_sweep/combined.csv):
 (V) VALIDATE approx vs the existing exp1_knn_rerun baseline (correctness anchor).
 (1) Ordering nndescent >= unpruned > approx across the WHOLE grid — count exceptions.
 (2) Where is the nndescent-over-approx gap largest? (by hf, by qc)
 (3) Iso-cost frontier: recall vs docs/query, does nndescent dominate?
"""
import csv, os
from collections import defaultdict

ROOT = "/home/ec2-user/seismic"
COMB = f"{ROOT}/knn_refine_analysis/full_sweep/combined.csv"
BASE = f"{ROOT}/exp1_knn_rerun_results/summary.csv"  # approx baseline: qc,hf,nk,lat,recall,ndcg


def load_comb(path):
    d = {}  # (graph,qc,hf,nk) -> (recall, lat, docs)
    with open(path) as f:
        for r in csv.DictReader(f):
            k = (r["graph"], int(r["query_cut"]), f'{float(r["heap_factor"]):.2f}', int(r["n_knn"]))
            d[k] = (float(r["recall_at_10"]), float(r["avg_latency_us"]), float(r["docs_per_query"]))
    return d


def validate_baseline(comb):
    if not os.path.exists(BASE):
        print("  (no baseline file)"); return
    worst = 0.0; n = 0; shown = 0
    with open(BASE) as f:
        for r in csv.DictReader(f):
            qc = int(r["query_cut"]); hf = f'{float(r["heap_factor"]):.2f}'; nk = int(r["n_knn"])
            key = ("approx", qc, hf, nk)
            if key in comb:
                base_rec = float(r["recall_at_10"])
                meas = comb[key][0]
                d = abs(meas - base_rec); worst = max(worst, d); n += 1
                if d > 0.002 and shown < 8:
                    print(f"    DIFF qc{qc} hf{hf} nk{nk}: sweep {meas:.4f} vs baseline {base_rec:.4f} ({d:+.4f})")
                    shown += 1
    print(f"  compared {n} overlapping approx configs; max |sweep-baseline recall| = {worst:.4f}",
          "(MATCH)" if worst <= 0.002 else "(!! CHECK)")


def main():
    comb = load_comb(COMB)
    graphs = sorted({k[0] for k in comb})
    qcs = sorted({k[1] for k in comb})
    hfs = sorted({k[2] for k in comb})
    nks = sorted({k[3] for k in comb})
    print(f"loaded {len(comb)} cells: graphs={graphs} qc={qcs} hf={hfs} nk={nks}\n")

    print("=" * 60); print("(V) VALIDATE approx vs exp1_knn_rerun baseline"); print("=" * 60)
    validate_baseline(comb)

    print("\n" + "=" * 60); print("(1) ORDERING nndescent >= unpruned > approx across grid"); print("=" * 60)
    n_cmp = 0; nnd_ge_unp = 0; nnd_gt_apx = 0; unp_gt_apx = 0
    viol_nnd_unp = []; viol_nnd_apx = []
    for qc in qcs:
        for hf in hfs:
            for nk in nks:
                if nk == 0:
                    continue  # baseline identical by construction
                ka = ("approx", qc, hf, nk); kn = ("nndescent", qc, hf, nk); ku = ("unpruned", qc, hf, nk)
                if ka in comb and kn in comb and ku in comb:
                    ra, rn, ru = comb[ka][0], comb[kn][0], comb[ku][0]
                    n_cmp += 1
                    if rn >= ru: nnd_ge_unp += 1
                    else: viol_nnd_unp.append((qc, hf, nk, rn - ru))
                    if rn > ra: nnd_gt_apx += 1
                    else: viol_nnd_apx.append((qc, hf, nk, rn - ra))
                    if ru > ra: unp_gt_apx += 1
    print(f"  graph-active cells compared (nk>0, all 3 present): {n_cmp}")
    print(f"  nndescent >= unpruned : {nnd_ge_unp}/{n_cmp}  ({nnd_ge_unp/n_cmp*100:.1f}%)")
    print(f"  nndescent >  approx   : {nnd_gt_apx}/{n_cmp}  ({nnd_gt_apx/n_cmp*100:.1f}%)")
    print(f"  unpruned  >  approx   : {unp_gt_apx}/{n_cmp}  ({unp_gt_apx/n_cmp*100:.1f}%)")
    if viol_nnd_unp:
        print(f"  nndescent < unpruned exceptions ({len(viol_nnd_unp)}), worst 5 by margin:")
        for qc, hf, nk, d in sorted(viol_nnd_unp, key=lambda x: x[3])[:5]:
            print(f"    qc{qc} hf{hf} nk{nk}: {d:+.4f}")
    if viol_nnd_apx:
        print(f"  nndescent <= approx exceptions ({len(viol_nnd_apx)}), worst 5:")
        for qc, hf, nk, d in sorted(viol_nnd_apx, key=lambda x: x[3])[:5]:
            print(f"    qc{qc} hf{hf} nk{nk}: {d:+.4f}")

    print("\n" + "=" * 60); print("(2) nndescent-over-approx recall gap by heap_factor (nk=10, mean over qc)"); print("=" * 60)
    by_hf = defaultdict(list)
    for qc in qcs:
        for hf in hfs:
            ka = ("approx", qc, hf, 10); kn = ("nndescent", qc, hf, 10)
            if ka in comb and kn in comb:
                by_hf[hf].append(comb[kn][0] - comb[ka][0])
    print(f"    {'hf':>6}{'mean Δ(nnd-apx)':>18}{'max Δ':>10}")
    for hf in hfs:
        if by_hf[hf]:
            v = by_hf[hf]; print(f"    {hf:>6}{sum(v)/len(v):>18.4f}{max(v):>10.4f}")

    print("\n" + "=" * 60); print("(3) ISO-COST frontier: best recall at each docs/query budget"); print("=" * 60)
    # For each graph, list (docs/q, recall) pareto-ish points across the whole grid.
    print("    Per graph: max recall achieved, and docs/q at that point:")
    for g in graphs:
        pts = [(v[2], v[0]) for k, v in comb.items() if k[0] == g]
        best = max(pts, key=lambda x: x[1])
        print(f"    {g:10s}: max recall {best[1]:.4f} at {best[0]:.0f} docs/q  (cells={len(pts)})")
    # Head-to-head at matched docs/q buckets: for buckets of docs/q, best recall per graph.
    print("\n    Best recall within docs/q buckets (all qc/hf/nk pooled):")
    buckets = [(0,1500),(1500,2500),(2500,4000),(4000,7000),(7000,12000)]
    print(f"    {'docs/q range':>16}{'approx':>10}{'nndescent':>11}{'unpruned':>10}")
    for lo, hi in buckets:
        row = {}
        for g in graphs:
            rs = [v[0] for k, v in comb.items() if k[0]==g and lo<=v[2]<hi]
            row[g] = max(rs) if rs else None
        fmt = lambda x: f"{x:.4f}" if x is not None else "   -  "
        print(f"    {f'[{lo},{hi})':>16}{fmt(row.get('approx')):>10}{fmt(row.get('nndescent')):>11}{fmt(row.get('unpruned')):>10}")


if __name__ == "__main__":
    main()
