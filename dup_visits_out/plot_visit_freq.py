#!/usr/bin/env python3
"""Visualize the per-document visit-frequency distribution from a DiskANN
instrumented search run (msmarco dense, MS MARCO dev-small, 6980 queries).

Heavy-tailed data: one doc hit by 100% of queries, median 1. A single raw
histogram is uninformative, so we draw four complementary panels:
  (a) rank-frequency (Zipf) log-log  -> is it power-law? how steep?
  (b) cumulative coverage            -> "top-X docs hold Y% of visits" (THE duplication curve)
  (c) log-binned visit histogram     -> shape of the bulk
  (d) replication budget vs coverage -> direct answer: how many hot docs to duplicate
"""
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

CSV = sys.argv[1] if len(sys.argv) > 1 else "msmarco_full.L40_bw4.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "visit_freq_distribution.png"
# Optional second CSV (higher L) to overlay on panels (a) and (b).
CSV2 = sys.argv[3] if len(sys.argv) > 3 else None
N_CORPUS = 8_841_823
N_QUERIES = 6_980
LABEL = CSV.split("/")[-1].replace(".csv", "")

# --- load (already sorted by visits desc in the dumper, but re-sort defensively) ---
def load(path):
    v = np.loadtxt(path, delimiter=",", skiprows=1, usecols=1, dtype=np.int64)
    v = np.sort(v)[::-1]
    return v, v.sum(), np.arange(1, v.size + 1), np.cumsum(v) / v.sum()

visits, total, rank, cum_frac = load(CSV)
n_visited = visits.size
ov = None
if CSV2:
    ov_label = CSV2.split("/")[-1].replace(".csv", "")
    ov = load(CSV2)  # (visits, total, rank, cum_frac)

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold"})
fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
fig.suptitle(
    f"SEISMIC cross-query per-document visit frequency — {LABEL}\n"
    f"{n_visited:,} of {N_CORPUS:,} docs visited ({100*n_visited/N_CORPUS:.2f}% of corpus) "
    f"over {N_QUERIES:,} queries; {total:,} total visits",
    fontsize=13, fontweight="bold",
)

# (a) Zipf: rank vs frequency, log-log
ax = axes[0, 0]
ax.loglog(rank, visits, color="#1f77b4", lw=1.5, label=LABEL)
if ov:
    ax.loglog(ov[2], ov[0], color="#ff7f0e", lw=1.5, alpha=0.8, label=ov_label)
    ax.legend(fontsize=8, loc="upper right")
ax.set_xlabel("document rank (by visits, descending)")
ax.set_ylabel("visits")
ax.set_title("(a) Rank–frequency (Zipf), log–log")
ax.grid(True, which="both", alpha=0.3)
ax.annotate(
    f"hottest doc: {visits[0]:,} visits\n(= {100*visits[0]/N_QUERIES:.0f}% of all queries)",
    xy=(1, visits[0]), xytext=(0.18, 0.18), textcoords="axes fraction",
    fontsize=9, arrowprops=dict(arrowstyle="->", color="crimson"), color="crimson",
)

# (b) cumulative coverage vs number of hottest docs (log x) — the duplication curve
ax = axes[0, 1]
ax.semilogx(rank, cum_frac, color="#2ca02c", lw=2, label=LABEL)
if ov:
    ax.semilogx(ov[2], ov[3], color="#ff7f0e", lw=2, alpha=0.8, label=ov_label)
    ax.legend(fontsize=8, loc="upper left")
ax.set_xlabel("number of hottest docs duplicated (log)")
ax.set_ylabel("fraction of all visits covered")
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_title("(b) Cumulative visit coverage")
ax.grid(True, which="both", alpha=0.3)
ax.set_ylim(0, 1)
for k in [100, 1_000, 10_000, 100_000]:
    if k <= n_visited:
        y = cum_frac[k - 1]
        ax.plot([k], [y], "o", color="crimson", ms=5)
        ax.annotate(f"{k:,}→{100*y:.0f}%", xy=(k, y), xytext=(0, 8),
                    textcoords="offset points", fontsize=8, ha="center", color="crimson")

# (c) log-binned histogram of visit counts
ax = axes[1, 0]
vmax = visits[0]
bins = np.unique(np.floor(np.logspace(0, np.log10(vmax + 1), 40)).astype(int))
ax.hist(visits, bins=bins, color="#9467bd", edgecolor="black", lw=0.3)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("visits per doc (log)")
ax.set_ylabel("number of docs (log)")
ax.set_title("(c) Visit-count histogram (log–log)")
ax.grid(True, which="both", alpha=0.3)
med = int(np.median(visits))
ax.axvline(med, color="crimson", ls="--", lw=1)
ax.annotate(f"median = {med}\n({100*np.mean(visits==1):.0f}% of visited docs hit once)",
            xy=(med, ax.get_ylim()[1]), xytext=(0.35, 0.8), textcoords="axes fraction",
            fontsize=9, color="crimson")

# (d) replication-budget view: storage cost (% corpus duplicated) vs coverage
ax = axes[1, 1]
corpus_frac = rank / N_CORPUS
ax.plot(100 * corpus_frac, 100 * cum_frac, color="#d62728", lw=2)
ax.set_xlabel("% of corpus duplicated (hottest docs)")
ax.set_ylabel("% of disk visits made sequential")
ax.set_title("(d) Duplication budget vs payoff")
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 100 * n_visited / N_CORPUS)
# mark a few budgets
for k in [10_000, 50_000, 100_000, 200_000]:
    if k <= n_visited:
        ax.plot([100*k/N_CORPUS], [100*cum_frac[k-1]], "o", color="black", ms=5)
        ax.annotate(f"{100*k/N_CORPUS:.2f}% corpus\n→{100*cum_frac[k-1]:.0f}% visits",
                    xy=(100*k/N_CORPUS, 100*cum_frac[k-1]), xytext=(5, -5),
                    textcoords="offset points", fontsize=8)

plt.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
print(f"wrote {OUT}")

# --- console summary (the numbers behind the picture) ---
print(f"\n=== {LABEL} ===")
print(f"visited {n_visited:,}/{N_CORPUS:,} docs ({100*n_visited/N_CORPUS:.2f}%), {total:,} visits")
print(f"max={visits[0]:,}  mean={visits.mean():.2f}  median={med}  once-only={100*np.mean(visits==1):.1f}%")
for k in [100, 1_000, 10_000, 50_000, 100_000, 200_000]:
    if k <= n_visited:
        print(f"  top {k:>7,} ({100*k/N_CORPUS:5.2f}% corpus) -> {100*cum_frac[k-1]:5.1f}% of visits")
