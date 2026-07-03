#!/usr/bin/env python3
"""Cross-query visit coverage for SEISMIC vs SII (recall~0.92, qc3), accumulating
FROM the most-frequently-visited doc. Mirrors the DiskANN coverage figure so the
two are directly comparable.

x = number of hottest docs included (rank 1 = most-visited across the workload)
y = cumulative % of all cross-query visit events those docs absorb
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

N_CORPUS = 8_841_823
N_QUERIES = 6_980
RUNS = [
    ("dup_visits_seismic_qc3.csv", "SEISMIC (qc3, hf1.0)", "#d62728"),
    ("dup_visits_sii_qc3.csv", "SII (qc3, K'=25)", "#1f77b4"),
]


def load(path):
    v = np.loadtxt(path, delimiter=",", skiprows=1, usecols=1, dtype=np.int64)
    v = np.sort(v)[::-1]
    return v, np.cumsum(v) / v.sum()


fig, (axA, axB) = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
fig.suptitle(
    "SEISMIC vs SII — cross-query visit coverage (recall≈0.92, qc3, "
    f"{N_QUERIES:,} queries, corpus {N_CORPUS:,})\n"
    "x = # hottest docs included (most-visited → least); y = % of all cross-query visits absorbed",
    fontsize=12, fontweight="bold",
)

summary = []
for f, lab, c in RUNS:
    v, cf = load(f)
    rank = np.arange(1, v.size + 1)
    axA.semilogx(rank, 100 * cf, color=c, lw=2, label=f"{lab}  —  {v.size:,} distinct ({100*v.size/N_CORPUS:.2f}% corpus)")
    # (b) coverage vs % of corpus, to compare against DiskANN's duplication-budget axis
    axB.plot(100 * rank / N_CORPUS, 100 * cf, color=c, lw=2, label=lab)
    summary.append((lab, v, cf))

# (a) annotate top-K on SEISMIC curve
v, cf = load(RUNS[0][0])
for k in [1, 10, 100, 1000, 10000]:
    if k <= v.size:
        axA.plot([k], [100*cf[k-1]], "o", color="black", ms=4)
        axA.annotate(f"top-{k:,}: {100*cf[k-1]:.0f}%", xy=(k, 100*cf[k-1]),
                     xytext=(3, -12), textcoords="offset points", fontsize=8)

axA.set_xlabel("number of hottest docs included (log)")
axA.set_ylabel("cumulative % of cross-query visits")
axA.set_title("(a) Coverage vs # hottest docs (log x)")
axA.yaxis.set_major_formatter(PercentFormatter(100))
axA.grid(True, which="both", alpha=0.3); axA.set_ylim(0, 100); axA.legend(loc="lower right", fontsize=9)

axB.set_xlabel("% of corpus cached/duplicated (hottest docs)")
axB.set_ylabel("% of cross-query visits absorbed")
axB.set_title("(b) Coverage vs % of corpus  (cf. DiskANN: 3.87% corpus visited)")
axB.yaxis.set_major_formatter(PercentFormatter(100))
axB.grid(True, alpha=0.3); axB.set_ylim(0, 100)
axB.set_xlim(0, max(s[1].size for s in summary) / N_CORPUS * 100 * 1.05)
axB.legend(loc="lower right", fontsize=9)

plt.savefig("seismic_visit_coverage_qc3.png", dpi=200, bbox_inches="tight", facecolor="white")
print("wrote seismic_visit_coverage_qc3.png")

# console summary
for lab, v, cf in summary:
    tot = v.sum()
    print(f"\n=== {lab} ===  {v.size:,} distinct docs ({100*v.size/N_CORPUS:.3f}% corpus), {tot:,} visit-events")
    print(f"  max={v[0]:,} (in {100*v[0]/N_QUERIES:.0f}% of queries)  median={int(np.median(v))}  mean={v.mean():.1f}")
    for k in [10, 100, 1000, 5000, 10000]:
        if k <= v.size:
            print(f"  top {k:>6,} docs ({100*k/N_CORPUS:.3f}% corpus) -> {100*cf[k-1]:5.1f}% of visits")
