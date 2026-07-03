#!/usr/bin/env python3
"""Rebuild Tables 1-3 (docs/query, avg cold latency, per-doc latency) for CURRENT
SEISMIC vs SII on the canonical seismic_bench index, with DiskANN as the fixed
reference column. Per-method linear interpolation between MEASURED (recall, metric)
points at integer recall 88-95% (no extrapolation) — the original methodology.

Sources:
  DiskANN : DiskANN/data/output/msmarco_dense_{results,fineL_results}.json (mean_ios, mean_latency)
  SII     : /tmp/cmp_sii.log      (rows: kprime=N recall avg_μs ... docs/q)
  SEISMIC : /tmp/cmp_seismic.log   (per-heap_factor blocks: recall=, avg= μs, docs/q=)
"""
import json, re, sys

BAND = list(range(88, 96))

def find_results(o):
    if isinstance(o, dict):
        if "search_results_per_l" in o: return o["search_results_per_l"]
        for v in o.values():
            r = find_results(v)
            if r: return r
    if isinstance(o, list):
        for v in o:
            r = find_results(v)
            if r: return r

def load_diskann():
    pts = {}
    for p in ["/home/ec2-user/DiskANN/data/output/msmarco_dense_results.json",
              "/home/ec2-user/DiskANN/data/output/msmarco_dense_fineL_results.json"]:
        for r in find_results(json.load(open(p))) or []:
            pts[r["search_l"]] = {"recall": r["recall"], "docs": r["mean_ios"], "lat_us": r["mean_latency"]}
    return sorted(pts.values(), key=lambda x: x["recall"])

def load_sii(path="/tmp/cmp_sii.log"):
    pts = []
    for line in open(path):
        m = re.search(r"kprime=(\d+)\s+([\d.]+)\s+(\d+)\s+\d+\s+\d+\s+(\d+)", line)
        if m:
            pts.append({"recall": float(m.group(2)) * 100, "lat_us": float(m.group(3)),
                        "docs": float(m.group(4)), "cfg": f"k{m.group(1)}"})
    return sorted(pts, key=lambda x: x["recall"])

def load_seismic(path="/tmp/cmp_seismic.log"):
    pts = []; cur = {}
    for line in open(path):
        hf = re.search(r"HEAP_FACTOR=([\d.]+)", line)
        if hf: cur = {"hf": hf.group(1)}
        r = re.search(r"recall=([\d.]+)\s+avg=(\d+)\s*μs", line)
        if r: cur["recall"] = float(r.group(1)) * 100; cur["lat_us"] = float(r.group(2))
        d = re.search(r"docs/q=(\d+)", line)
        if d and "recall" in cur:
            cur["docs"] = float(d.group(1)); pts.append(dict(cur)); cur = {"hf": cur.get("hf")}
    return sorted(pts, key=lambda x: x["recall"])

def interp(pts, target, key):
    xs = [p["recall"] for p in pts]
    if not pts or target < xs[0] or target > xs[-1]: return None
    for i in range(len(pts) - 1):
        lo, hi = pts[i], pts[i + 1]
        if lo["recall"] <= target <= hi["recall"]:
            if hi["recall"] == lo["recall"]: return lo[key]
            f = (target - lo["recall"]) / (hi["recall"] - lo["recall"])
            return lo[key] + f * (hi[key] - lo[key])
    return pts[-1][key]

def main():
    dk, se, si = load_diskann(), load_seismic(), load_sii()
    print(f"loaded: DiskANN {len(dk)}pts, SEISMIC {len(se)}pts "
          f"(recall {se[0]['recall']:.1f}-{se[-1]['recall']:.1f})" if se else "SEISMIC 0",
          f", SII {len(si)}pts (recall {si[0]['recall']:.1f}-{si[-1]['recall']:.1f})" if si else "SII 0")
    L = []
    def p(s=""): L.append(s)
    def row(rec, f):
        d = interp(dk, rec, f); s = interp(se, rec, f); i = interp(si, rec, f)
        return d, s, i

    p("="*80); p("TABLE 1 — DOCS / QUERY  (documents the algorithm must inspect)"); p("="*80)
    p(f"{'recall':>7} {'DiskANN':>9} {'SEISMIC':>9} {'SII':>9} {'SE/DK':>7} {'SII/DK':>7}")
    for rec in BAND:
        d,s,i = row(rec,"docs")
        if d and s and i:
            p(f"{rec:>6}% {d:>9.0f} {s:>9.0f} {i:>9.0f} {s/d:>6.1f}x {i/d:>6.1f}x")
        else:
            p(f"{rec:>6}% {d or '--':>9} {s or '--':>9} {i or '--':>9}  (out of range)")
    p("")
    p("="*80); p("TABLE 2 — AVERAGE QUERY LATENCY (ms, cold)"); p("="*80)
    p(f"{'recall':>7} {'DiskANN':>9} {'SEISMIC':>9} {'SII':>9} {'SE/DK':>7} {'SII/DK':>7}")
    for rec in BAND:
        d,s,i = row(rec,"lat_us")
        if d and s and i:
            p(f"{rec:>6}% {d/1000:>9.1f} {s/1000:>9.1f} {i/1000:>9.1f} {s/d:>6.1f}x {i/d:>6.1f}x")
        else:
            p(f"{rec:>6}% {(d/1000 if d else '--'):>9} {(s/1000 if s else '--'):>9} {(i/1000 if i else '--'):>9}  (oor)")
    p("")
    p("="*80); p("TABLE 3 — PER-DOCUMENT LATENCY (us/doc) = avg_latency / docs_per_query"); p("="*80)
    p(f"{'recall':>7} {'DiskANN':>9} {'SEISMIC':>9} {'SII':>9}")
    for rec in BAND:
        dd,sd,idc = row(rec,"docs"); dl,sl,il = row(rec,"lat_us")
        def pd(l,d): return f"{l/d:>9.0f}" if (l and d) else f"{'--':>9}"
        p(f"{rec:>6}% {pd(dl,dd)} {pd(sl,sd)} {pd(il,idc)}")
    p("")
    p("NOTES: current code on seismic_bench.index.seismic (n_postings=4000), qc=5, k=10, 500 cold queries,")
    p("mmap+madvise eviction (original SE/SII methodology). DiskANN = cold O_DIRECT 6980 q, beam=4 (reference).")
    p("FI on local NVMe /mnt/nvme (matching index); latency tier reflects that device.")
    out = "\n".join(L)
    open("/home/ec2-user/seismic/three_tier_current.txt", "w").write(out + "\n")
    print(out)

if __name__ == "__main__":
    main()
