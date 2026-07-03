#!/usr/bin/env python3
"""
Estimate the COMPUTE of an exact k-NN graph (true top-k dot per doc) on the
MS MARCO SPLADE corpus, and convert it to a GPU runtime on the A10G x4 box.

The irreducible arithmetic of the exact all-pairs sparse dot product is
    W = Σ_t df_t^2          (df_t = document frequency of term t)
because term t (present in df_t docs) contributes a multiply-add to every one of
the df_t^2 ordered doc-pairs that share it. This equals Σ_doc Σ_{t∈doc} df_t, i.e.
the total scatter-accumulate ops an inverted-index self-join performs UNPRUNED.
W is the right cost: it's exact, it captures SPLADE's Zipfian-tail blow-up, and a
tiled brute-force GPU MIPS does ~W multiply-adds regardless of tiling.

Reads data/documents.bin (seismic format: u32 n; per doc u32 len, len*u32 comps,
len*f32 vals). Read-only. Prints W, the df tail, and runtime bands. No files written.
"""
import os
import struct
import time
import numpy as np

DOCS = "/home/ec2-user/seismic/data/documents.bin"


def vectorized_ranges(starts, lengths):
    """Concatenation of arange(starts[i], starts[i]+lengths[i]) for all i, vectorized."""
    lengths = lengths.astype(np.int64)
    total = int(lengths.sum())
    out = np.ones(total, dtype=np.int64)
    csum = np.cumsum(lengths)[:-1]
    # position where each run begins in the output
    run_begin = np.zeros(len(lengths), dtype=np.int64)
    run_begin[1:] = csum
    # value at each run begin = starts[i] ; subsequent +1 via cumulative ones
    out[run_begin] = starts.astype(np.int64)
    # subtract so that within-run it increments by 1 from starts[i]
    decr = np.zeros(total, dtype=np.int64)
    decr[run_begin[1:]] = (starts[1:].astype(np.int64) - starts[:-1].astype(np.int64)
                           - lengths[:-1] + 1) * -1 + 1  # placeholder, replaced below
    # Simpler, robust approach: build via cumulative sum of step deltas.
    steps = np.ones(total, dtype=np.int64)
    steps[0] = starts[0]
    steps[run_begin[1:]] = starts[1:] - (starts[:-1] + lengths[:-1] - 1)
    return np.cumsum(steps)


def main():
    t0 = time.time()
    fsize = os.path.getsize(DOCS)
    W = np.fromfile(DOCS, dtype=np.uint32)
    n = int(W[0])
    total_nnz = (fsize - 4 - 4 * n) // 8
    print(f"docs={n:,}  file={fsize/1e9:.2f}GB  total_nnz={total_nnz:,}  "
          f"avg_nnz={total_nnz/n:.1f}  ({time.time()-t0:.1f}s to read)")

    # Sequential walk to recover per-doc lengths (length-words are data-dependent).
    lens = np.empty(n, dtype=np.int64)
    p = 1
    Wl = W  # local
    tw = time.time()
    for i in range(n):
        L = int(Wl[p])
        lens[i] = L
        p += 1 + 2 * L
    assert total_nnz == int(lens.sum()), (total_nnz, int(lens.sum()))
    print(f"  walked lengths in {time.time()-tw:.1f}s  (consumed {p} of {len(W)} words)")

    # Vectorized recovery of all component-id positions, then df via bincount.
    cumsum_excl = np.zeros(n, dtype=np.int64)
    np.cumsum(lens[:-1], out=cumsum_excl[1:])
    pos = 1 + np.arange(n, dtype=np.int64) + 2 * cumsum_excl   # index of each len-word
    comp_start = pos + 1
    comp_idx = vectorized_ranges(comp_start, lens)
    comps = W[comp_idx]
    ncol = int(comps.max()) + 1
    df = np.bincount(comps, minlength=ncol).astype(np.int64)
    nz_terms = int((df > 0).sum())
    print(f"  terms with df>0: {nz_terms:,} (max term id {ncol-1})")

    # The cost quantity.
    dff = df.astype(np.float64)
    Wsum = float((dff * dff).sum())
    print("\n" + "=" * 64)
    print("EXACT ALL-PAIRS WORK  W = Σ df_t²")
    print("=" * 64)
    print(f"  W = {Wsum:.3e} multiply-adds  (= {2*Wsum:.3e} FLOP)")
    print(f"  naive dense all-pairs would be n²·avg_nnz = {n*n*(total_nnz/n):.3e} -> W is {n*n*(total_nnz/n)/Wsum:.1f}x cheaper")

    # df tail: how concentrated is the cost?
    order = np.argsort(df)[::-1]
    print("\n  top-10 terms by df (the cost hubs):")
    for r in range(10):
        t = order[r]
        print(f"    term {t:6d}: df={df[t]:>9,}  df²={df[t]**2:.3e}  ({df[t]**2/Wsum*100:5.2f}% of W)")
    for frac in (0.001, 0.01, 0.05, 0.10):
        ntop = max(1, int(nz_terms * frac))
        share = (dff[order[:ntop]] ** 2).sum() / Wsum
        print(f"  top {frac*100:5.2f}% terms ({ntop:5d}) hold {share*100:5.1f}% of W")

    # ---- Runtime conversion ----
    # Tiled brute-force MIPS on GPU does ~W madds. Effective sparse throughput on an
    # A10G is the unknown; bracket it. A10G peak: 31 TFLOP FP32, ~70 TFLOP TF32.
    # Irregular sparse self-join realistically lands 0.5–5 TFLOP effective/GPU.
    print("\n" + "=" * 64)
    print("GPU RUNTIME ESTIMATE  (4× A10G, work split evenly)")
    print("=" * 64)
    flop = 2 * Wsum
    print(f"  {'eff TFLOP/s/GPU':>16} | {'1 GPU':>10} | {'4 GPUs':>10}")
    for eff in (0.5, 1.0, 2.0, 5.0, 10.0):
        s1 = flop / (eff * 1e12)
        s4 = s1 / 4
        def fmt(s):
            return f"{s:6.0f}s" if s < 600 else f"{s/60:6.1f}m" if s < 7200 else f"{s/3600:6.2f}h"
        print(f"  {eff:>16.1f} | {fmt(s1):>10} | {fmt(s4):>10}")
    print("\n  (anchor with the torch microbenchmark for the realistic eff column)")
    print(f"\nDone ({time.time()-t0:.1f}s).")


if __name__ == "__main__":
    main()
