#!/usr/bin/env python3
"""Compare dot vs cosine clustering on the SII iso-recall / docs-scored curve.

Both CSVs come from sii_ram_bench with identical params; the ONLY difference is
the clustering metric used at build time (raw dot vs cosine). SII's scored-doc
set is determined by summaries + K', so this isolates the pure clustering effect:
  - same recall reached at fewer unique_docs_scored  => tighter blocks (win)
  - higher recall at same K'                          => better block ranking
"""
import csv
import sys


def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items()})
    return rows


def interp_docs_at_recall(rows, target):
    """Linear-interpolate unique_docs_scored at a target recall along the K' sweep."""
    xs = [(r["recall"], r["unique_docs_scored"]) for r in rows]
    xs.sort()
    if target <= xs[0][0]:
        return xs[0][1]
    if target >= xs[-1][0]:
        return xs[-1][1]
    for (r0, d0), (r1, d1) in zip(xs, xs[1:]):
        if r0 <= target <= r1:
            t = (target - r0) / (r1 - r0) if r1 > r0 else 0.0
            return d0 + t * (d1 - d0)
    return xs[-1][1]


def main():
    dot = load(sys.argv[1] if len(sys.argv) > 1 else "/tmp/clustering_exp/dot_qc5.csv")
    cos = load(sys.argv[2] if len(sys.argv) > 2 else "/tmp/clustering_exp/cosine_qc5.csv")

    print("=" * 78)
    print("SAME K'  →  recall & unique-docs-scored (dot = control, cosine = variant)")
    print("=" * 78)
    print(f"{'K':>5} | {'recall_dot':>10} {'recall_cos':>10} {'Δrecall':>9} | "
          f"{'docs_dot':>9} {'docs_cos':>9} {'Δdocs%':>7}")
    print("-" * 78)
    by_k = {r["kprime"]: r for r in cos}
    for d in dot:
        k = d["kprime"]
        if k not in by_k:
            continue
        c = by_k[k]
        dr = c["recall"] - d["recall"]
        dd = (c["unique_docs_scored"] - d["unique_docs_scored"]) / d["unique_docs_scored"] * 100
        print(f"{k:>5.0f} | {d['recall']:>10.4f} {c['recall']:>10.4f} {dr:>+9.4f} | "
              f"{d['unique_docs_scored']:>9.0f} {c['unique_docs_scored']:>9.0f} {dd:>+7.1f}")

    print()
    print("=" * 78)
    print("ISO-RECALL  →  unique-docs-scored at matched recall (lower = better)")
    print("  (the real SII economics: fewer docs fetched/scored for the same recall)")
    print("=" * 78)
    print(f"{'recall':>8} | {'docs_dot':>10} {'docs_cos':>10} {'Δdocs':>8} {'speedup':>8}")
    print("-" * 78)
    dot_max = max(r["recall"] for r in dot)
    cos_max = max(r["recall"] for r in cos)
    lo = min(min(r["recall"] for r in dot), min(r["recall"] for r in cos))
    for target in [0.85, 0.88, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97]:
        if target < lo or target > min(dot_max, cos_max):
            continue
        dd = interp_docs_at_recall(dot, target)
        cc = interp_docs_at_recall(cos, target)
        delta = (cc - dd) / dd * 100
        speed = dd / cc
        print(f"{target:>8.2f} | {dd:>10.0f} {cc:>10.0f} {delta:>+7.1f}% {speed:>7.3f}x")
    print("=" * 78)
    print("Δdocs% < 0  ⇒  cosine scores fewer docs at iso-recall  ⇒  better clustering")


if __name__ == "__main__":
    main()
