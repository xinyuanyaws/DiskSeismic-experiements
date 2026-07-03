"""Convert CSR format data (from cpp-lucene) to Seismic binary format."""
import numpy as np
import struct
import os


def read_csr(fname):
    """Read a CSR matrix from the cpp-lucene binary format."""
    with open(fname, "rb") as f:
        sizes = np.fromfile(f, dtype="int64", count=3)
        nrow, ncol, nnz = sizes
        indptr = np.fromfile(f, dtype="int64", count=nrow + 1)
        indices = np.fromfile(f, dtype="int32", count=nnz)
        data = np.fromfile(f, dtype="float32", count=nnz)
    return nrow, ncol, nnz, indptr, indices, data


def write_seismic_bin(output_path, nrow, indptr, indices, data):
    """Write sparse vectors in Seismic binary format.

    Format: num_vectors (u32), then for each vector:
        length (u32), component_ids[length] (u32 each), values[length] (f32 each)
    """
    with open(output_path, "wb") as f:
        f.write(struct.pack("<I", int(nrow)))
        for i in range(int(nrow)):
            start = int(indptr[i])
            end = int(indptr[i + 1])
            length = end - start
            vec_indices = indices[start:end]
            vec_values = data[start:end]

            # Sort by component ID (Seismic expects sorted components)
            sort_order = np.argsort(vec_indices)
            vec_indices = vec_indices[sort_order]
            vec_values = vec_values[sort_order]

            f.write(struct.pack("<I", length))
            f.write(vec_indices.astype(np.uint32).tobytes())
            f.write(vec_values.astype(np.float32).tobytes())

            if i % 1000000 == 0 and i > 0:
                print(f"  Processed {i}/{nrow} vectors...")


def convert_ground_truth(gt_file, output_path):
    """Convert cpp-lucene ground truth (comma-separated doc IDs per query)
    to Seismic TSV format: query_id, doc_id, rank, score."""
    with open(gt_file, "r") as f:
        lines = f.readlines()

    with open(output_path, "w") as f:
        for query_id, line in enumerate(lines):
            doc_ids = line.strip().split(",")
            for rank, doc_id_str in enumerate(doc_ids):
                doc_id = int(float(doc_id_str))
                score = len(doc_ids) - rank  # higher rank = higher score
                f.write(f"{query_id}\t{doc_id}\t{rank + 1}\t{score}\n")


def main():
    cpp_data_dir = "/home/ec2-user/cpp-lucene/data"
    output_dir = "/home/ec2-user/seismic/data"
    os.makedirs(output_dir, exist_ok=True)

    # Convert documents
    print("Reading docs.csr...")
    nrow, ncol, nnz, indptr, indices, data = read_csr(
        os.path.join(cpp_data_dir, "docs.csr")
    )
    print(f"  Documents: {nrow} vectors, {ncol} dims, {nnz} nnz")
    print("Writing documents.bin...")
    write_seismic_bin(os.path.join(output_dir, "documents.bin"), nrow, indptr, indices, data)
    print("  Done.")

    # Convert queries
    print("Reading queries.csr...")
    nrow_q, ncol_q, nnz_q, indptr_q, indices_q, data_q = read_csr(
        os.path.join(cpp_data_dir, "queries.csr")
    )
    print(f"  Queries: {nrow_q} vectors, {ncol_q} dims, {nnz_q} nnz")
    print("Writing queries.bin...")
    write_seismic_bin(os.path.join(output_dir, "queries.bin"), nrow_q, indptr_q, indices_q, data_q)
    print("  Done.")

    # Convert ground truth
    print("Converting ground truth...")
    convert_ground_truth(
        os.path.join(cpp_data_dir, "cocondense_ground_truth.txt"),
        os.path.join(output_dir, "groundtruth.tsv"),
    )
    print("  Done.")

    # Save doc_ids and query_ids as numpy arrays
    print("Saving ID mappings...")
    doc_ids = np.loadtxt(os.path.join(cpp_data_dir, "doc_ids.txt"), dtype=int)
    np.save(os.path.join(output_dir, "doc_ids.npy"), doc_ids)

    query_ids = np.loadtxt(os.path.join(cpp_data_dir, "query_ids.txt"), dtype=int)
    np.save(os.path.join(output_dir, "queries_ids.npy"), query_ids)
    print("  Done.")

    # Copy qrels
    print("Copying qrels...")
    import shutil
    shutil.copy(
        os.path.join(cpp_data_dir, "qrels.tsv"),
        os.path.join(output_dir, "qrels.tsv"),
    )
    print("  Done.")

    print(f"\nAll files written to {output_dir}/")
    print("Files:")
    for f in os.listdir(output_dir):
        size_mb = os.path.getsize(os.path.join(output_dir, f)) / (1024 * 1024)
        print(f"  {f}: {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
