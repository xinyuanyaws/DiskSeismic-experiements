#!/usr/bin/env python3
"""
Close adversarial gap G3: join the offline coverage-model prediction to the measured
real-engine recall at every config and print measured-minus-predicted, so the
"<=0.001 tracking" claim is testable in the artifact (not just asserted).

Predictions come from the coverage model directly (recomputed here from the flat
graphs + seed TSVs via the same identity as compare_graphs_nnd.py), so this is a
self-contained check with no hand-copied numbers.
"""
import struct, os
import numpy as np

ROOT = "/home/ec2-user/seismic"
GT_TSV = f"{ROOT}/data/groundtruth.tsv"
SEEDDIR = f"{ROOT}/exp1_knn_rerun_results"
COMBINED = f"{ROOT}/knn_refine_analysis/engine_verify/combined.csv"
FLAT = {
    "approx": f"{ROOT}/indexes/seismic_bench.knn.flat",
    "nndescent": f"{ROOT}/indexes/seismic_bench_nndescent_k10.knn.flat",
    "unpruned": f"{ROOT}/indexes/seismic_bench_unpruned_k20.knn.flat",
}
K = 10
MAGIC = 0x4B4E4E464C415430


def load_flat(path):
    with open(path, "rb") as f:
        magic, n, dim = struct.unpack("<QQQ", f.read(24))
    assert magic == MAGIC
    return np.asarray(np.memmap(path, dtype=np.uint32, mode="r", offset=24, shape=(n, dim))), dim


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


def predict(seeds, gt, g, eqs, nknn, ncols):
    nn = min(nknn, ncols)
    hit = 0.0
    for q in eqs:
        S = seeds[q]; U = set(int(x) for x in S)
        if nn > 0:
            U |= set(int(x) for x in g[S, :nn].reshape(-1))
        G = gt[q]
        hit += sum(1 for d in G.tolist() if d in U) / len(G)
    return hit / len(eqs)


def load_measured(path):
    """(graph,qc,nk) -> measured recall."""
    m = {}
    with open(path) as f:
        next(f)
        for line in f:
            c = line.strip().split(",")
            if len(c) < 5:
                continue
            m[(c[0], int(c[1]), int(c[3]))] = float(c[4])
    return m


def main():
    gt = load_map(GT_TSV, gtrank=True)
    graphs = {name: load_flat(p) for name, p in FLAT.items()}
    measured = load_measured(COMBINED)
    print(f"{'graph':<11}{'qc':>3}{'nk':>4}{'measured':>10}{'predicted':>11}{'meas-pred':>11}")
    worst = 0.0
    nviol = 0
    for qc in [3, 10]:
        seeds = load_map(f"{SEEDDIR}/results_qc{qc}_hf0.70_nk0.tsv")
        eqs = sorted(set(seeds) & set(gt))
        for name, (g, dim) in graphs.items():
            for nk in [0, 2, 4, 6, 8, 10]:
                if (name, qc, nk) not in measured:
                    continue
                pred = predict(seeds, gt, g, eqs, nk, dim)
                meas = measured[(name, qc, nk)]
                d = meas - pred
                worst = max(worst, abs(d))
                flag = ""
                if abs(d) > 0.001:
                    nviol += 1; flag = "  <-- >0.001"
                print(f"{name:<11}{qc:>3}{nk:>4}{meas:>10.4f}{pred:>11.4f}{d:>+11.4f}{flag}")
    print(f"\nmax |measured - predicted| = {worst:.4f}   configs exceeding 0.001: {nviol}")
    print("Verdict on C3 (<=0.001 tracking):", "HOLDS" if worst <= 0.001 else "VIOLATED")


if __name__ == "__main__":
    main()
