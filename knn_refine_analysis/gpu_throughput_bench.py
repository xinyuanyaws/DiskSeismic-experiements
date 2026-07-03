#!/usr/bin/env python3
"""
Microbenchmark A10G throughput for the two viable exact-kNN GPU algorithms,
to anchor the 'effective TFLOP/s' in the runtime estimate. Runs on ONE GPU,
a few seconds of kernels. Reports measured madd-rates and extrapolates to the
full 8.84M-doc build on 4 GPUs.

Corpus facts (measured): n=8,841,823 docs, vocab K=30,511, avg_nnz=120,
exact sparse-join work W=Σdf²=2.804e14 madds; dense-RHS SpMM work = n²·avg_nnz
= 9.38e15 madds.
"""
import time
import numpy as np
import torch

N = 8_841_823
K = 30_511
AVG_NNZ = 120
W_SPARSE = 2.804e14          # Σ df²  (true sparse self-join)
W_SPMM = N * N * AVG_NNZ     # sparse-LHS × dense-RHS-tile work
NG = 4

assert torch.cuda.is_available()
dev = torch.device("cuda:0")
torch.cuda.set_device(dev)
print(f"GPU: {torch.cuda.get_device_name(0)}  torch {torch.__version__}")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def timed(fn, iters=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / iters


def fmt(s):
    return f"{s:5.0f}s" if s < 600 else (f"{s/60:5.1f}m" if s < 7200 else f"{s/3600:5.2f}h")


print("\n[1] Dense GEMM ceiling (RHS-dense tile core op): R×K · K×C")
# Source tile densified R×K, database tile K×C densified; tensor-core GEMM.
R, C = 8192, 8192
for dt, name in [(torch.float16, "fp16"), (torch.bfloat16, "bf16")]:
    a = torch.randn(R, K, device=dev, dtype=dt)
    b = torch.randn(K, C, device=dev, dtype=dt)
    t = timed(lambda: torch.mm(a, b))
    madd = R * K * C
    tflops = madd / t / 1e12
    print(f"    {name}: {t*1e3:6.1f}ms/tile  -> {tflops:6.1f} Tmadd/s  ({2*tflops:6.1f} TFLOP/s)")
    del a, b
    torch.cuda.empty_cache()
# tf32 path
a = torch.randn(R, K, device=dev, dtype=torch.float32)
b = torch.randn(K, C, device=dev, dtype=torch.float32)
t = timed(lambda: torch.mm(a, b))
tf32_rate = R * K * C / t
print(f"    tf32: {t*1e3:6.1f}ms/tile  -> {tf32_rate/1e12:6.1f} Tmadd/s  ({2*tf32_rate/1e12:6.1f} TFLOP/s)")
del a, b
torch.cuda.empty_cache()

# But the RHS-dense SpMM only needs the LHS *gathered* rows; the realistic op is
# torch.sparse.mm(sparse R×K, dense K×C). Measure it.
print("\n[2] SpMM realistic op: sparse(R×K, 120nnz/row) · dense(K×C)")
R, C = 16384, 16384
rows = torch.arange(R, device=dev).repeat_interleave(AVG_NNZ)
cols = torch.randint(0, K, (R * AVG_NNZ,), device=dev)
vals = torch.randn(R * AVG_NNZ, device=dev, dtype=torch.float32)
sp = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals, (R, K)).coalesce().to_sparse_csr()
dense = torch.randn(K, C, device=dev, dtype=torch.float32)
try:
    t = timed(lambda: torch.sparse.mm(sp, dense), iters=10, warmup=3)
    madd = R * AVG_NNZ * C
    spmm_rate = madd / t
    print(f"    fp32: {t*1e3:6.1f}ms/tile  -> {spmm_rate/1e12:6.2f} Tmadd/s effective")
except Exception as e:
    print(f"    torch.sparse.mm failed ({e}); falling back to dense-gather estimate")
    spmm_rate = tf32_rate * 0.3
del dense, sp
torch.cuda.empty_cache()

print("\n" + "=" * 70)
print("EXTRAPOLATED FULL-BUILD RUNTIME (4× A10G, arithmetic-bound)")
print("=" * 70)
print(f"{'algorithm':<34}{'work(madd)':>12}{'rate used':>12}{'1 GPU':>8}{'4 GPU':>8}")
# A) dense-RHS SpMM: 9.38e15 madds at measured SpMM rate
s1 = W_SPMM / spmm_rate
print(f"{'A) sparse-LHS × dense-RHS SpMM':<34}{W_SPMM:>12.2e}{spmm_rate/1e12:>10.1f}T{fmt(s1):>8}{fmt(s1/NG):>8}")
# A') same work but if it hit dense-GEMM tf32 ceiling (optimistic, fused kernel)
s1b = W_SPMM / tf32_rate
label_b = "A') ...at dense tf32 ceiling"
print(f"{label_b:<34}{W_SPMM:>12.2e}{tf32_rate/1e12:>10.1f}T{fmt(s1b):>8}{fmt(s1b/NG):>8}")
# B) true sparse self-join (W madds) at a conservative 1-3 Tmadd/s sparse rate
for r in (1e12, 3e12):
    s1c = W_SPARSE / r
    print(f"{'B) sparse self-join (Σdf²)':<34}{W_SPARSE:>12.2e}{r/1e12:>10.1f}T{fmt(s1c):>8}{fmt(s1c/NG):>8}")

print("\nNotes:")
print(" - fp16/tf32 accumulation is fine for TOP-K selection (ranking), but for a")
print("   byte-exact graph use fp32 accumulate on the final dot of survivors.")
print(" - arithmetic-bound only; add ~corpus load + top-k merge + write (~minutes).")
