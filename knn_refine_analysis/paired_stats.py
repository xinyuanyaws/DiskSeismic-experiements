#!/usr/bin/env python3
"""
Close adversarial gap G1: is the nndescent-vs-unpruned recall win real, or a
knife-edge artifact of which queries each graph happens to catch?

Recall is deterministic per graph (fixed index/seeds), so run-to-run jitter is a
red herring; the right question is query-sampling stability. We compute per-query
recall@10 for each graph from the -o TSV output, then:
  - paired mean delta (nndescent - unpruned) and (nndescent - approx),
  - a SIGN TEST over queries (how many queries nnd>unp vs nnd<unp),
  - a bootstrap 95% CI over queries on the mean delta,
to state whether the sign is stable under resampling the query set.

Also reads the .latencies companion for p95/p99 tail (gap G7).

Per-query TSV format (from perf_inverted_index -o): query_id \t doc_id \t rank \t score.
GT: query_idx \t doc_id \t rank \t rel (rank<=k = relevant top-k).
"""
import sys, os
import numpy as np

ROOT = "/home/ec2-user/seismic"
OUT = f"{ROOT}/knn_refine_analysis/engine_verify2"
GT_TSV = f"{ROOT}/data/groundtruth.tsv"
K = 10
NQ = 6980
BOOT = 20000


def load_gt(path, k):
    gt = {}
    with open(path) as f:
        for line in f:
            p = line.split("\t")
            if len(p) < 3:
                continue
            q, d, rank = int(p[0]), int(p[1]), int(p[2])
            if rank <= k:
                gt.setdefault(q, set()).add(d)
    return gt


def load_results(path, k):
    res = {}
    with open(path) as f:
        for line in f:
            p = line.split("\t")
            if len(p) < 2:
                continue
            q, d = int(p[0]), int(p[1])
            res.setdefault(q, [])
            if len(res[q]) < k:
                res[q].append(d)
    return res


def per_query_recall(res, gt, k):
    """recall@k per query = |returned ∩ gt| / |gt|, over queries present in gt."""
    qs = sorted(gt)
    r = np.zeros(len(qs))
    for i, q in enumerate(qs):
        g = gt[q]
        if not g:
            continue
        got = set(res.get(q, [])[:k])
        r[i] = len(got & g) / len(g)
    return np.array(qs), r


def sign_and_bootstrap(delta, rng_seed_vec):
    pos = int((delta > 0).sum()); neg = int((delta < 0).sum()); tie = int((delta == 0).sum())
    # bootstrap CI over queries using a fixed deterministic index matrix
    n = len(delta)
    means = np.empty(BOOT)
    # deterministic resample: rng_seed_vec is a (BOOT,n) index array passed in
    for b in range(BOOT):
        means[b] = delta[rng_seed_vec[b]].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return pos, neg, tie, delta.mean(), lo, hi


def main():
    gt = load_gt(GT_TSV, K)
    graphs = ["approx", "nndescent", "unpruned"]
    # Deterministic bootstrap index matrix (no Math.random equivalent needed; seed fixed).
    rs = np.random.RandomState(12345)
    idxmat = rs.randint(0, len(gt), size=(BOOT, len(gt)))

    for qc in [3, 10]:
        print("\n" + "=" * 70)
        print(f"PER-QUERY PAIRED STATS  qc={qc} hf=0.70 n_knn=10  (K={K})")
        print("=" * 70)
        recalls = {}
        lat = {}
        ok = True
        for g in graphs:
            f = f"{OUT}/perq_{g}_qc{qc}.tsv"
            if not os.path.exists(f):
                print(f"  missing {f}"); ok = False; continue
            _, r = per_query_recall(load_results(f, K), gt, K)
            recalls[g] = r
            lf = f + ".latencies"
            if os.path.exists(lf):
                lat[g] = np.loadtxt(lf) / 1000.0  # ns -> us
        if not ok:
            continue
        for g in graphs:
            print(f"  {g:10s} mean recall@10 = {recalls[g].mean():.4f}")
        for a, b in [("nndescent", "unpruned"), ("nndescent", "approx"), ("unpruned", "approx")]:
            d = recalls[a] - recalls[b]
            pos, neg, tie, m, lo, hi = sign_and_bootstrap(d, idxmat)
            sig = "CI excludes 0 (stable sign)" if (lo > 0 or hi < 0) else "CI includes 0 (sign NOT stable)"
            print(f"\n  {a} - {b}:")
            print(f"    mean delta = {m:+.5f}   bootstrap95 CI = [{lo:+.5f}, {hi:+.5f}]  -> {sig}")
            print(f"    per-query sign: {a}>{b} in {pos} q, <{b} in {neg} q, tie in {tie} q  "
                  f"(net {pos-neg:+d})")
        if lat:
            print("\n  latency (us): mean / p50 / p95 / p99")
            for g in graphs:
                if g in lat:
                    L = lat[g]
                    print(f"    {g:10s} {L.mean():7.1f} / {np.percentile(L,50):7.1f} / "
                          f"{np.percentile(L,95):7.1f} / {np.percentile(L,99):7.1f}")


if __name__ == "__main__":
    main()
