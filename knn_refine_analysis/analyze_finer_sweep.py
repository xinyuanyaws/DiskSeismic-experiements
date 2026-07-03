#!/usr/bin/env python3
"""
Analyze the FINER sweep (finer_sweep/combined.csv, exact hf relabeled):
 (V) VALIDATE finer vs exp1_knn_rerun baseline at the OVERLAPPING configs
     (qc3-10 x hf{0.70,0.75,..1.10} x nk{0,2,..10}) — must match to ~0.001.
 (1) Ordering nndescent >= unpruned > approx across the whole finer grid.
 (2) nndescent-over-approx recall gain, finely resolved by hf (nk=10).
 (3) Iso-cost frontier at matched degree (nk<=10): recall vs docs/query buckets.
 (4) Best (qc,hf) achieving target recalls at least docs/query — the fine Pareto.
"""
import csv, os
from collections import defaultdict

ROOT = "/home/ec2-user/seismic"
COMB = f"{ROOT}/knn_refine_analysis/finer_sweep/combined.csv"
BASE = f"{ROOT}/exp1_knn_rerun_results/summary.csv"


def load_comb(path):
    d = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            d[(r["graph"], int(r["query_cut"]), round(float(r["heap_factor"]), 3), int(r["n_knn"]))] = \
                (float(r["recall_at_10"]), float(r["avg_latency_us"]), float(r["docs_per_query"]))
    return d


def validate(comb):
    if not os.path.exists(BASE):
        print("  (no baseline)"); return
    worst = 0.0; n = 0
    with open(BASE) as f:
        for r in csv.DictReader(f):
            qc = int(r["query_cut"]); hf = round(float(r["heap_factor"]), 3); nk = int(r["n_knn"])
            key = ("approx", qc, hf, nk)
            if key in comb:
                d = abs(comb[key][0] - float(r["recall_at_10"]))
                worst = max(worst, d); n += 1
    print(f"  overlapping approx configs compared: {n};  max |finer - baseline recall| = {worst:.4f}",
          "(MATCH)" if worst <= 0.0015 else "(!! CHECK)")


def main():
    comb = load_comb(COMB)
    graphs = sorted({k[0] for k in comb})
    qcs = sorted({k[1] for k in comb})
    hfs = sorted({k[2] for k in comb})
    nks = sorted({k[3] for k in comb})
    print(f"cells={len(comb)} graphs={graphs}\n qc={qcs}\n hf={hfs}\n nk={nks}\n")

    print("=" * 64); print("(V) VALIDATE finer vs exp1_knn_rerun baseline (overlap)"); print("=" * 64)
    validate(comb)

    print("\n" + "=" * 64); print("(1) ORDERING across finer grid (nk>0, all 3 present)"); print("=" * 64)
    n = ge = gt = ug = 0; vnu = []; vna = []
    for qc in qcs:
        for hf in hfs:
            for nk in nks:
                if nk == 0:
                    continue
                ka, kn, ku = ("approx",qc,hf,nk),("nndescent",qc,hf,nk),("unpruned",qc,hf,nk)
                if ka in comb and kn in comb and ku in comb:
                    ra, rn, ru = comb[ka][0], comb[kn][0], comb[ku][0]; n += 1
                    if rn >= ru: ge += 1
                    else: vnu.append((qc,hf,nk,rn-ru))
                    if rn > ra: gt += 1
                    else: vna.append((qc,hf,nk,rn-ra))
                    if ru > ra: ug += 1
    print(f"  compared {n} cells")
    print(f"  nndescent>=unpruned: {ge}/{n} ({ge/n*100:.1f}%)")
    print(f"  nndescent> approx  : {gt}/{n} ({gt/n*100:.1f}%)")
    print(f"  unpruned > approx  : {ug}/{n} ({ug/n*100:.1f}%)")
    for name, v in [("nndescent<unpruned", vnu), ("nndescent<=approx", vna)]:
        if v:
            print(f"  {name} exceptions ({len(v)}), worst 5:")
            for qc,hf,nk,d in sorted(v, key=lambda x:x[3])[:5]:
                print(f"    qc{qc} hf{hf} nk{nk}: {d:+.4f}")

    print("\n" + "=" * 64); print("(2) nndescent-over-approx gain by hf (nk=10, mean over qc)"); print("=" * 64)
    print(f"    {'hf':>6}{'mean Δ':>9}{'max Δ':>9}{'n':>4}")
    for hf in hfs:
        ds = [comb[("nndescent",qc,hf,10)][0]-comb[("approx",qc,hf,10)][0]
              for qc in qcs if ("nndescent",qc,hf,10) in comb and ("approx",qc,hf,10) in comb]
        if ds:
            print(f"    {hf:>6.3f}{sum(ds)/len(ds):>9.4f}{max(ds):>9.4f}{len(ds):>4}")

    print("\n" + "=" * 64); print("(3) ISO-COST frontier, matched degree nk<=10, best recall / docs-q bucket"); print("=" * 64)
    buckets = [(0,1000),(1000,1500),(1500,2500),(2500,4000),(4000,7000),(7000,12000)]
    print(f"    {'docs/q':>14}{'approx':>9}{'nndesc':>9}{'unprun':>9}")
    for lo, hi in buckets:
        row = {}
        for g in graphs:
            rs = [v[0] for k,v in comb.items() if k[0]==g and k[3]<=10 and lo<=v[2]<hi]
            row[g] = max(rs) if rs else None
        fmt = lambda x: f"{x:.4f}" if x is not None else "   -  "
        print(f"    {f'[{lo},{hi})':>14}{fmt(row.get('approx')):>9}{fmt(row.get('nndescent')):>9}{fmt(row.get('unpruned')):>9}")

    print("\n" + "=" * 64); print("(4) FINE PARETO (nndescent): cheapest (min docs/q) config reaching each recall target"); print("=" * 64)
    print(f"    {'target':>8}{'min docs/q':>12}{'qc':>4}{'hf':>7}{'nk':>4}{'recall':>9}{'lat_us':>8}")
    for tgt in [0.95, 0.96, 0.97, 0.975, 0.98, 0.985, 0.99]:
        best = None
        for k, v in comb.items():
            if k[0] != "nndescent" or k[3] > 10:
                continue
            if v[0] >= tgt and (best is None or v[2] < best[1][2]):
                best = (k, v)
        if best:
            (g,qc,hf,nk),(rec,lat,docs) = best
            print(f"    {tgt:>8.3f}{docs:>12.1f}{qc:>4}{hf:>7.3f}{nk:>4}{rec:>9.4f}{lat:>8.0f}")
        else:
            print(f"    {tgt:>8.3f}  (not reached by nndescent nk<=10)")


if __name__ == "__main__":
    main()
