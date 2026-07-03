#!/usr/bin/env python3
"""
Parse data/documents.bin (SEISMIC sparse format) into a scipy CSR matrix and
cache it as .npz for reuse by the NN-Descent refinement.

Format (little-endian): u32 n; then per doc: u32 len, len*u32 comps, len*f32 vals.
comps/vals are per-doc blocks (interleaved by doc), NOT globally contiguous, so we
recover their positions with a vectorized range builder.

Validated against known corpus facts: n=8,841,823, nnz=1,060,698,636, avg_nnz=120,
vocab max term id 30510.
"""
import os, struct, time
import numpy as np
from scipy import sparse

DOCS = "/home/ec2-user/seismic/data/documents.bin"
OUT = "/home/ec2-user/seismic/knn_refine_analysis/corpus_csr.npz"


def vectorized_ranges(starts, lengths):
    """Concatenation of arange(starts[i], starts[i]+lengths[i]) — vectorized."""
    lengths = lengths.astype(np.int64)
    total = int(lengths.sum())
    run_begin = np.zeros(len(lengths), dtype=np.int64)
    run_begin[1:] = np.cumsum(lengths)[:-1]
    steps = np.ones(total, dtype=np.int64)
    steps[0] = starts[0]
    steps[run_begin[1:]] = starts[1:] - (starts[:-1] + lengths[:-1] - 1)
    return np.cumsum(steps)


def main():
    if os.path.exists(OUT):
        print(f"{OUT} exists; loading to verify.")
        X = sparse.load_npz(OUT)
        print(f"  shape={X.shape} nnz={X.nnz} dtype={X.dtype}")
        return

    t0 = time.time()
    W = np.fromfile(DOCS, dtype=np.uint32)
    n = int(W[0])
    print(f"read {len(W):,} u32 words, n={n:,} ({time.time()-t0:.1f}s)")

    # Recover per-doc lengths by walking the length-words (data-dependent stride).
    lens = np.empty(n, dtype=np.int64)
    p = 1
    for i in range(n):
        L = int(W[p]); lens[i] = L; p += 1 + 2 * L
    nnz = int(lens.sum())
    print(f"walked lengths: nnz={nnz:,} avg={nnz/n:.1f} ({time.time()-t0:.1f}s)")

    # Position of each doc's length-word, then comps/vals blocks.
    cum_excl = np.zeros(n, dtype=np.int64)
    np.cumsum(lens[:-1], out=cum_excl[1:])
    lenword_pos = 1 + np.arange(n, dtype=np.int64) + 2 * cum_excl
    comp_start = lenword_pos + 1
    val_start = comp_start + lens                     # vals follow comps within each doc
    comp_idx = vectorized_ranges(comp_start, lens)
    val_idx = vectorized_ranges(val_start, lens)

    indices = W[comp_idx].astype(np.int32)            # component ids
    data = W[val_idx].view(np.float32).copy()         # f32 bit-patterns stored as u32
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(lens, out=indptr[1:])
    vocab = int(indices.max()) + 1
    print(f"vocab={vocab} data[min,max]=[{data.min():.3f},{data.max():.3f}] ({time.time()-t0:.1f}s)")

    X = sparse.csr_matrix((data, indices, indptr), shape=(n, vocab))
    assert X.nnz == nnz
    # sanity: all values should be >= 0 for SPLADE
    assert data.min() >= 0, "SPLADE weights should be non-negative"
    sparse.save_npz(OUT, X)
    print(f"saved {OUT} ({os.path.getsize(OUT)/1e9:.2f}GB on disk) total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
