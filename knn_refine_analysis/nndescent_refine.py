#!/usr/bin/env python3
"""
NN-Descent-style refinement of the unpruned k20 MIPS k-NN graph, using EXACT
doc-doc dot products (scipy sparse), NOT the inverted index. This is the point:
NN-Descent propagates edges via graph structure, so it is NOT bounded by the
index's posting-list truncation — it can recover neighbours the self-query build
could never see. Tests whether the ~63% index-truncation residual of the
unreachable wall is fixable by graph propagation.

Algorithm (local join, seeded from a good graph):
  seed adjacency A = unpruned k20 flat graph (directed top-20 by dot).
  repeat ITERS times:
    for each node u (batched):
      candidates C(u) = N(u) ∪ N(N(u)) ∪ {v : u ∈ N(v)}      # out + 2-hop + reverse
      score all c in C(u) by exact dot(x_u, x_c)              # sparse mm, batched
      A'(u) = top-K by dot (excluding u itself)
    A = A'
  emit refined flat graph (same DISK_KNN format) at K.

Batched scoring: for a block of B source docs, take the union U of all their
candidates, compute the B×|U| dot matrix as X[block] @ X[U].T (scipy CSR mm, C-optimized),
then top-K per row. Memory-bounded by choosing B so B×|U| stays reasonable.

Read-only on all inputs; writes only the refined flat graph under indexes/.
"""
import os, struct, time, argparse
import numpy as np
from scipy import sparse

ROOT = "/home/ec2-user/seismic"
CSR = f"{ROOT}/knn_refine_analysis/corpus_csr.npz"
# Seed from the ORIGINAL PRUNED/shipped graph (dim=10). The question: can cheap
# NN-Descent on the cheap ~12min shipped graph recover what the 15h unpruned
# self-query build bought? If yes, the expensive unpruned build is unnecessary.
SEED_FLAT = f"{ROOT}/indexes/seismic_bench.knn.flat"
MAGIC = 0x4B4E4E464C415430
HEADER = 24


def load_flat(path):
    with open(path, "rb") as f:
        magic, n, dim = struct.unpack("<QQQ", f.read(HEADER))
    assert magic == MAGIC
    g = np.memmap(path, dtype=np.uint32, mode="r", offset=HEADER, shape=(n, dim))
    return np.asarray(g), n, dim


def write_flat(path, adj):
    n, dim = adj.shape
    with open(path, "wb") as f:
        f.write(struct.pack("<QQQ", MAGIC, n, dim))
        f.write(adj.astype(np.uint32).tobytes())
        total = HEADER + n * dim * 4
        pad = (-total) % 4096
        if pad:
            f.write(b"\x00" * pad)


def build_reverse_csr(adj, n):
    """CSR of reverse adjacency: for node v, the set {u : v in adj[u]}."""
    src = np.repeat(np.arange(n, dtype=np.int64), adj.shape[1])
    dst = adj.reshape(-1).astype(np.int64)
    order = np.argsort(dst, kind="stable")
    dst_s = dst[order]; src_s = src[order]
    counts = np.bincount(dst_s, minlength=n)
    indptr = np.zeros(n + 1, dtype=np.int64); np.cumsum(counts, out=indptr[1:])
    return indptr, src_s


def build_candidates(blk, adj, dim, indptr_r, rev, rev_cap):
    """Ragged per-row candidate lists: out(u) ∪ out(out(u)) ∪ reverse(u), self removed.
    Returns (flat_src, flat_cand, row_ptr) as a flattened pair list for batched dot."""
    out1 = adj[blk]                                              # (B, dim)
    hop2 = adj[out1.reshape(-1)].reshape(len(blk), dim * dim)    # (B, dim*dim)
    flat_src = []
    flat_cand = []
    row_ptr = np.zeros(len(blk) + 1, dtype=np.int64)
    for i, u in enumerate(blk):
        r = rev[indptr_r[u]:indptr_r[u + 1]]
        if r.size > rev_cap:
            r = r[:rev_cap]
        c = np.concatenate((out1[i], hop2[i], r.astype(np.uint32)))
        c = np.unique(c)
        c = c[c != u]
        flat_cand.append(c)
        flat_src.append(np.full(c.size, u, dtype=np.int64))
        row_ptr[i + 1] = row_ptr[i] + c.size
    return (np.concatenate(flat_src), np.concatenate(flat_cand).astype(np.int64), row_ptr)


def refine(X, adj, K, iters, block, rev_cap, log):
    """Score ONLY per-row candidate pairs via aligned element-wise sparse product
    (work ~ Σ|cand|·avg_nnz), NOT a B×|U| matmul (which is quadratic in the block)."""
    n, dim = adj.shape
    for it in range(iters):
        t0 = time.time()
        indptr_r, rev = build_reverse_csr(adj, n)
        new_adj = np.empty((n, K), dtype=np.uint32)
        for bi, b0 in enumerate(range(0, n, block)):
            b1 = min(b0 + block, n)
            blk = np.arange(b0, b1)
            src, cand, row_ptr = build_candidates(blk, adj, dim, indptr_r, rev, rev_cap)
            # Exact dot for each (src, cand) pair: elementwise product of aligned
            # sparse rows, summed over columns. One scipy C op over all pairs.
            dots = np.asarray(X[src].multiply(X[cand]).sum(axis=1)).ravel()
            for i, u in enumerate(blk):
                lo, hi = row_ptr[i], row_ptr[i + 1]
                sc = dots[lo:hi]
                cnd = cand[lo:hi]
                if sc.size > K:
                    part = np.argpartition(sc, -K)[-K:]
                    order = part[np.argsort(sc[part])[::-1]]
                else:
                    order = np.argsort(sc)[::-1]
                chosen = cnd[order][:K]
                if chosen.size < K:                              # rare: pad from seed
                    seed = adj[u][:K].astype(np.int64)
                    fill = seed[~np.isin(seed, chosen)]
                    chosen = np.concatenate((chosen, fill))[:K]
                    if chosen.size < K:
                        chosen = np.concatenate((chosen, np.full(K - chosen.size, u, dtype=np.int64)))
                new_adj[u] = chosen.astype(np.uint32)
            if bi % 50 == 0:
                el = time.time() - t0
                rate = b1 / max(el, 1e-6)
                log(f"  iter {it} {b1}/{n} ({b1/n*100:.1f}%) {el:.0f}s eta {(n-b1)/max(rate,1)/60:.1f}min")
        changed = int((np.sort(new_adj, axis=1) != np.sort(adj[:, :K], axis=1)).any(axis=1).sum())
        adj = new_adj
        log(f"iter {it} done in {time.time()-t0:.0f}s; rows changed top-{K}: {changed} ({changed/n*100:.1f}%)")
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--block", type=int, default=4096)
    ap.add_argument("--rev-cap", type=int, default=40)
    ap.add_argument("--seed", default=SEED_FLAT, help="seed flat graph (default: shipped pruned k10)")
    ap.add_argument("--out", default=f"{ROOT}/indexes/seismic_bench_nndescent_k10.knn.flat")
    args = ap.parse_args()

    def log(m): print(m, flush=True)
    t0 = time.time()
    X = sparse.load_npz(CSR).astype(np.float32)
    log(f"loaded CSR {X.shape} nnz={X.nnz} ({time.time()-t0:.1f}s)")
    adj, n, dim = load_flat(args.seed)
    log(f"seed graph {args.seed} {adj.shape} dim={dim}")

    if os.path.exists(args.out):
        log(f"REFUSING to overwrite {args.out}; move aside first."); return

    refined = refine(X, adj, args.k, args.iters, args.block, args.rev_cap, log)
    write_flat(args.out, refined)
    log(f"wrote {args.out} ({os.path.getsize(args.out)/1e6:.0f}MB) total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
