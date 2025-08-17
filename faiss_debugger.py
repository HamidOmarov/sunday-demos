#!/usr/bin/env python3
"""
FAISS index inspector.
- Prints index dims, vector counts, and L2-norm health.
- Optional smoke search against provided query vectors.
"""
import argparse, numpy as np, faiss, sys
from pathlib import Path

def check_norms(vecs: np.ndarray, tol=0.05):
    norms = np.linalg.norm(vecs, axis=1)
    mean, std = norms.mean(), norms.std()
    ok = abs(mean - 1.0) <= tol
    return ok, mean, std

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True, help="Path to .faiss")
    ap.add_argument("--vectors", required=True, help="Path to .npy (training/added vectors)")
    ap.add_argument("--query", help="Optional .npy for queries")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    idx = faiss.read_index(args.index)
    vecs = np.load(args.vectors).astype("float32")
    print(f"Index: {type(idx).__name__} | dim={idx.d} | stored≈{idx.ntotal}")
    if vecs.shape[1] != idx.d:
        print(f"[WARN] Dim mismatch: vectors dim={vecs.shape[1]} vs index dim={idx.d}")

    ok, mean, std = check_norms(vecs)
    print(f"L2 norms -> mean={mean:.3f} std={std:.3f} | normalized={ok}")
    # duplicate heuristic
    uniq = np.unique(vecs, axis=0).shape[0]
    if uniq != vecs.shape[0]:
        print(f"[INFO] Potential duplicates: {vecs.shape[0] - uniq}")

    if args.query:
        q = np.load(args.query).astype("float32")
        D, I = idx.search(q, args.k)
        print("Query distances (first row):", np.round(D[0], 4))
        print("Indices:", I[0])

if __name__ == "__main__":
    main()
