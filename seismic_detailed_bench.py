"""Detailed benchmark for Seismic matching the format of cpp-lucene b6_rabitq_gate.log.

NDCG@10 calculation (same method as cpp-lucene/detailed_bench.py):
  Uses binary relevance from qrels.tsv.
  DCG@k  = sum_{i=1}^{k} rel_i / log2(i+1)   where rel_i=1 if doc at rank i is in qrels
  IDCG@k = sum_{i=1}^{min(k, |relevant|)} 1 / log2(i+1)
  NDCG@k = DCG@k / IDCG@k
"""
import numpy as np
import subprocess
import os
import json
import sys


def load_ground_truth(gt_file):
    return np.loadtxt(gt_file, delimiter=",")


def load_qrels(qrels_path, query_ids_path):
    query_ids = open(query_ids_path).read().strip().split('\n')
    qrels_map = {}
    qrels_data = np.loadtxt(qrels_path, dtype=str)
    for row in qrels_data:
        qid = row[0]
        did = int(row[1])
        if qid not in qrels_map:
            qrels_map[qid] = []
        qrels_map[qid].append(did)
    return qrels_map, query_ids


def compute_recall_at_k(results, ground_truth, k=10):
    n_queries = len(results)
    per_query_recall = np.zeros(n_queries)
    for i in range(n_queries):
        retrieved = set(results[i][:k])
        relevant = set(ground_truth[i][:k].astype(int))
        per_query_recall[i] = len(retrieved & relevant) / k
    return per_query_recall


def compute_ndcg_at_k(results, qrels_map, query_ids, k=10):
    """NDCG@k with binary relevance from qrels (matches cpp-lucene/detailed_bench.py)."""
    n_queries = len(results)
    per_query_ndcg = np.zeros(n_queries)

    for i in range(n_queries):
        qid = query_ids[i]
        relevant_docs = qrels_map.get(qid, [])

        if not relevant_docs:
            per_query_ndcg[i] = 0.0
            continue

        retrieved = results[i][:k]

        dcg = 0.0
        for rank, doc_id in enumerate(retrieved):
            if doc_id in relevant_docs:
                dcg += 1.0 / np.log2(rank + 2)

        n_relevant = min(k, len(relevant_docs))
        idcg = 0.0
        for rank in range(n_relevant):
            idcg += 1.0 / np.log2(rank + 2)

        per_query_ndcg[i] = dcg / idcg if idcg > 0 else 0.0

    return per_query_ndcg


def parse_seismic_results(output_path, n_queries):
    """Parse Seismic TSV output (query_id, doc_id, rank, score) into results array."""
    results = [[] for _ in range(n_queries)]
    with open(output_path, "r") as f:
        for line in f:
            parts = line.strip().split('\t')
            qid = int(parts[0])
            doc_id = int(parts[1])
            results[qid].append(doc_id)
    return results


def load_per_query_latencies(latency_path):
    """Load per-query latencies (nanoseconds) and convert to microseconds."""
    latencies_ns = np.loadtxt(latency_path, dtype=np.int64)
    return latencies_ns / 1000.0  # convert to microseconds


def run_seismic_query(index_file, query_file, query_cut, heap_factor, output_path):
    cmd = [
        "./target/release/perf_inverted_index",
        "--index-file", index_file,
        "-k", "10",
        "--query-file", query_file,
        "--query-cut", str(query_cut),
        "--heap-factor", str(heap_factor),
        "--n-runs", "1",
        "--output-path", output_path,
        "--value-type", "f16",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd="/home/ec2-user/seismic")
    return result.stdout


def main():
    data_dir = "/home/ec2-user/cpp-lucene/data"
    seismic_dir = "/home/ec2-user/seismic"
    index_file = os.path.join(seismic_dir, "indexes",
        "seismic_bench_c-f_0.1_c-a_r-k-i-a_k-d-c_15_k-p-f_0.005_knn_0_m-f_1.5_m-c-s_5_n-p_4000_p-s_g-t_s-e_0.4_v-t_f16.index.seismic")
    query_file = os.path.join(seismic_dir, "data", "queries.bin")
    gt_file = os.path.join(data_dir, "cocondense_ground_truth.txt")
    qrels_path = os.path.join(data_dir, "qrels.tsv")
    query_ids_path = os.path.join(data_dir, "query_ids.txt")

    output_log = os.path.join(seismic_dir, "experiments_output", "seismic_detailed_bench.log")
    tee = open(output_log, "w")

    def log(msg=""):
        print(msg)
        tee.write(msg + "\n")
        tee.flush()

    log("Loading ground truth and qrels...")
    ground_truth = load_ground_truth(gt_file)
    qrels_map, query_ids = load_qrels(qrels_path, query_ids_path)
    n_queries = len(query_ids)
    log(f"Loaded {n_queries} queries, {sum(len(v) for v in qrels_map.values())} relevance judgments")

    # Get index memory info from one run
    tmp_output = "/tmp/seismic_bench_tmp.tsv"
    stdout = run_seismic_query(index_file, query_file, 3, 0.9, tmp_output)
    log("")
    log("========== Seismic Index Memory Usage ==========")
    for line in stdout.split('\n'):
        if line.strip():
            if any(x in line for x in ['Number of', 'Avg number', 'Space Usage',
                                         'Forward', 'Posting', 'packed', 'block_off',
                                         'summaries', 'Knn', 'Total:']):
                log(line)
    log("=================================================")
    log("")

    # Parameter grid
    query_cuts = [3, 4, 5, 6, 7, 8]
    heap_factors = [0.80, 0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 1.00]

    target_recall = 0.9
    recall_tolerance = 0.005

    all_results = []

    header = f"{'Config':<16}{'Recall@10':<12}{'NDCG@10':<12}{'Avg(us)':<12}{'P25(us)':<10}{'P50(us)':<10}{'P75(us)':<10}{'P90(us)':<10}{'P95(us)':<10}{'P99(us)':<10}{'Std(us)':<10}"
    log(header)
    log("-" * len(header))

    for query_cut in query_cuts:
        for heap_factor in heap_factors:
            config_name = f"cut{query_cut}_hf{heap_factor:.2f}"
            output_path = f"/tmp/seismic_{config_name}.tsv"

            # Run search (single run, per-query latencies captured by the binary)
            stdout = run_seismic_query(index_file, query_file, query_cut, heap_factor, output_path)

            # Load per-query latencies from companion file
            latency_path = f"{output_path}.latencies"
            latencies_us = load_per_query_latencies(latency_path)

            # Parse results for recall/NDCG
            results = parse_seismic_results(output_path, n_queries)

            per_query_recall = compute_recall_at_k(results, ground_truth, k=10)
            per_query_ndcg = compute_ndcg_at_k(results, qrels_map, query_ids, k=10)

            avg_recall = float(np.mean(per_query_recall))
            avg_ndcg = float(np.mean(per_query_ndcg))

            avg_latency = float(np.mean(latencies_us))
            p25_latency = float(np.percentile(latencies_us, 25))
            p50_latency = float(np.percentile(latencies_us, 50))
            p75_latency = float(np.percentile(latencies_us, 75))
            p90_latency = float(np.percentile(latencies_us, 90))
            p95_latency = float(np.percentile(latencies_us, 95))
            p99_latency = float(np.percentile(latencies_us, 99))
            std_latency = float(np.std(latencies_us))

            meets_target = abs(avg_recall - target_recall) <= recall_tolerance
            status = "  *** TARGET ***" if meets_target else ""

            log(f"{config_name:<16}{avg_recall:<12.4f}{avg_ndcg:<12.4f}{avg_latency:<12.1f}{p25_latency:<10.1f}{p50_latency:<10.1f}{p75_latency:<10.1f}{p90_latency:<10.1f}{p95_latency:<10.1f}{p99_latency:<10.1f}{std_latency:<10.1f}{status}")

            entry = {
                "config": config_name,
                "query_cut": query_cut,
                "heap_factor": heap_factor,
                "recall_at_10": avg_recall,
                "ndcg_at_10": avg_ndcg,
                "avg_latency_us": avg_latency,
                "p25_latency_us": p25_latency,
                "p50_latency_us": p50_latency,
                "p75_latency_us": p75_latency,
                "p90_latency_us": p90_latency,
                "p95_latency_us": p95_latency,
                "p99_latency_us": p99_latency,
                "std_latency_us": std_latency,
            }
            all_results.append(entry)

    # Print target summary
    target_results = [r for r in all_results if abs(r["recall_at_10"] - target_recall) <= recall_tolerance]
    log(f"\n\nConfigs near Recall@10 = {target_recall} (+/-{recall_tolerance}):")
    header2 = f"{'Config':<16}{'Recall@10':<12}{'NDCG@10':<12}{'Avg(us)':<12}"
    log(header2)
    log("-" * len(header2))
    for r in target_results:
        log(f"{r['config']:<16}{r['recall_at_10']:<12.4f}{r['ndcg_at_10']:<12.4f}{r['avg_latency_us']:<12.1f}")

    # Save JSON
    output_json = os.path.join(seismic_dir, "experiments_output", "seismic_detailed_results.json")
    with open(output_json, "w") as f:
        json.dump(all_results, f, indent=2)
    log(f"\nResults saved to {output_json}")
    tee.close()


if __name__ == "__main__":
    main()
