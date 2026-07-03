"""Compute NDCG@K for result files produced by bench_ram_baseline.sh or sii_ram_bench.
Reads a result TSV (query_row_idx \t doc_id \t rank \t score) and joins with qrels via query_ids.npy.
Usage: python3 compute_ndcg.py <result_file.tsv> [--k 10]
"""
import sys
import math
import numpy as np

def compute_ndcg(result_file, qrels_path, query_ids_path, k=10):
    query_ids = np.load(query_ids_path, allow_pickle=True)

    qrels = {}
    with open(qrels_path) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 4:
                continue
            msmarco_qid = int(parts[0])
            doc_id = int(parts[2])
            qrels.setdefault(msmarco_qid, set()).add(doc_id)

    results = {}
    with open(result_file) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 3:
                continue
            qid, did, rank = int(parts[0]), int(parts[1]), int(parts[2])
            results.setdefault(qid, []).append((did, rank))

    for qid in results:
        results[qid].sort(key=lambda x: x[1])

    total_ndcg = 0.0
    count = 0
    for qid in range(min(len(query_ids), max(results.keys()) + 1)):
        if qid not in results:
            continue
        msmarco_qid = int(query_ids[qid])
        if msmarco_qid not in qrels:
            continue
        relevant = qrels[msmarco_qid]
        if len(relevant) == 0:
            continue

        count += 1
        ranked_docs = [d for d, _ in results[qid][:k]]

        dcg = 0.0
        for i, doc_id in enumerate(ranked_docs):
            if doc_id in relevant:
                dcg += 1.0 / math.log2(i + 2)

        n_rel = min(k, len(relevant))
        idcg = sum(1.0 / math.log2(i + 2) for i in range(n_rel))

        total_ndcg += dcg / idcg if idcg > 0 else 0.0

    ndcg = total_ndcg / count if count > 0 else 0.0
    return ndcg, count

if __name__ == "__main__":
    result_file = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    qrels_path = "/home/ec2-user/seismic/data/qrels.tsv"
    query_ids_path = "/home/ec2-user/seismic/data/queries_ids.npy"

    ndcg, count = compute_ndcg(result_file, qrels_path, query_ids_path, k)
    print(f"{ndcg:.6f}")
