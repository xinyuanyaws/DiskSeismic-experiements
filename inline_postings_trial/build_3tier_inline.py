#!/usr/bin/env python3
"""3-tier comparison: SEISMIC + SII on the SPANN-like INLINE layout (cold O_DIRECT,
1 contiguous read per entered block) vs the ORIGINAL DiskANN experiment results.

docs/query here = documents SCORED per query (SEISMIC: docs in entered blocks incl.
cross-block dup re-reads; SII: reorder set). Latency = cold single-thread O_DIRECT on
local NVMe. DiskANN column = original run (cold O_DIRECT, beam=4): mean_ios + mean_latency.

Sources:
  DiskANN : DiskANN/data/output/msmarco_dense_{results,fineL_results}.json
  SEISMIC-inline : /mnt/nvme/idx/se_inline.log   (rows: hf recall docs/q reads/q avg_us p50 pages/q)
  SII-inline     : /mnt/nvme/idx/sii_inline.log   (headline rows: K' recall .. inline Xus(p50 Y))
"""
import json, re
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

def load_se(path="/mnt/nvme/idx/se_inline.log"):
    pts = []
    for line in open(path):
        m = re.match(r"\s*([\d.]+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s+(\d+)", line)
        if m and float(m.group(1)) <= 1.01:  # hf row
            pts.append({"recall": float(m.group(2)) * 100, "docs": float(m.group(3)),
                        "reads": float(m.group(4)), "lat_us": float(m.group(5))})
    return sorted(pts, key=lambda x: x["recall"])

def load_sii(path="/mnt/nvme/idx/sii_inline.log"):
    pts = []
    for line in open(path):
        # headline row: "   25  0.9225   598  1.1 | V2scat ...us(...) | inline   2858us(p50 2856) | ..."
        m = re.search(r"^\s*(\d+)\s+([\d.]+)\s+(\d+)\s+[\d.]+.*?inline\s+(\d+)us\(p50\s+(\d+)\)", line)
        if m:
            pts.append({"recall": float(m.group(2)) * 100, "docs": float(m.group(3)),
                        "lat_us": float(m.group(4))})
    return sorted(pts, key=lambda x: x["recall"])

def interp(pts, t, key):
    xs = [p["recall"] for p in pts]
    if not pts or t < xs[0] or t > xs[-1]: return None
    for i in range(len(pts) - 1):
        lo, hi = pts[i], pts[i + 1]
        if lo["recall"] <= t <= hi["recall"]:
            if hi["recall"] == lo["recall"]: return lo[key]
            f = (t - lo["recall"]) / (hi["recall"] - lo["recall"])
            return lo[key] + f * (hi[key] - lo[key])
    return pts[-1][key]

dk, se, si = load_diskann(), load_se(), load_sii()
L = []
def p(s=""): L.append(s)
p(f"# SEISMIC + SII on SPANN-like INLINE layout (cold O_DIRECT, /mnt/nvme) vs ORIGINAL DiskANN")
p(f"# loaded: DiskANN {len(dk)}pts | SEISMIC-inline {len(se)}pts"
  + (f" ({se[0]['recall']:.1f}-{se[-1]['recall']:.1f}%)" if se else "")
  + f" | SII-inline {len(si)}pts" + (f" ({si[0]['recall']:.1f}-{si[-1]['recall']:.1f}%)" if si else ""))
p("")
def c(x, fmt="{:>9.0f}"):
    return fmt.format(x) if x is not None else f"{'--':>9}"
def rr(a, b):
    return f"{a/b:>6.1f}x" if (a is not None and b) else f"{'--':>7}"

p("="*76); p("TABLE 1 — DOCS / QUERY  (documents scored per query)"); p("="*76)
p(f"{'recall':>7} {'DiskANN':>9} {'SEISMIC':>9} {'SII':>9} {'SE/DK':>7} {'SII/DK':>7}")
for rec in BAND:
    d,s,i = interp(dk,rec,"docs"), interp(se,rec,"docs"), interp(si,rec,"docs")
    p(f"{rec:>6}% {c(d)} {c(s)} {c(i)} {rr(s,d)} {rr(i,d)}")
p("")
p("="*76); p("TABLE 2 — AVERAGE QUERY LATENCY (ms, cold)"); p("="*76)
p(f"{'recall':>7} {'DiskANN':>9} {'SEISMIC':>9} {'SII':>9} {'SE/DK':>7} {'SII/DK':>7}")
for rec in BAND:
    d,s,i = interp(dk,rec,"lat_us"), interp(se,rec,"lat_us"), interp(si,rec,"lat_us")
    dm = d/1e3 if d else None; sm = s/1e3 if s else None; im = i/1e3 if i else None
    p(f"{rec:>6}% {c(dm,'{:>9.1f}')} {c(sm,'{:>9.1f}')} {c(im,'{:>9.1f}')} {rr(s,d)} {rr(i,d)}")
p("")
p("="*76); p("TABLE 3 — PER-DOCUMENT LATENCY (us/doc) = avg_latency / docs_per_query"); p("="*76)
p(f"{'recall':>7} {'DiskANN':>9} {'SEISMIC':>9} {'SII':>9}")
for rec in BAND:
    dd,sd,idc = interp(dk,rec,"docs"), interp(se,rec,"docs"), interp(si,rec,"docs")
    dl,sl,il = interp(dk,rec,"lat_us"), interp(se,rec,"lat_us"), interp(si,rec,"lat_us")
    f = lambda l,d: f"{l/d:>9.0f}" if (l and d) else f"{'--':>9}"
    p(f"{rec:>6}% {f(dl,dd)} {f(sl,sd)} {f(il,idc)}")
p("")
p("NOTES: SEISMIC & SII retrieval on the SPANN-like INLINE posting layout (each entered")
p("block = ONE contiguous O_DIRECT read; docs stored inline, no shared FI). Canonical")
p("seismic_bench index (n_postings=4000), qc=5, k=10, 500 cold queries, local NVMe /mnt/nvme.")
p("DiskANN = ORIGINAL experiment (cold O_DIRECT, beam=4, 6980 q, PQ_192) — its index is on EBS,")
p("so DiskANN's per-doc ~333us reflects EBS reads; SEISMIC/SII per-doc reflects NVMe. docs/q is")
p("device-independent (fair); latency tiers are NOT device-matched (DiskANN=EBS, SE/SII=NVMe).")
open("/home/ec2-user/seismic_inline/three_tier_inline_vs_diskann.txt", "w").write("\n".join(L) + "\n")
print("\n".join(L))
