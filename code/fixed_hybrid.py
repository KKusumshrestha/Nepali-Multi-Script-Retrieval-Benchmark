#!/usr/bin/env python3
"""Fixed hybrid baseline: Reciprocal Rank Fusion (RRF) of BM25 and semantic."""
import argparse
from collections import defaultdict

BM25_DEFAULT = "results/bm25_results.txt"
SEMANTIC_DEFAULT = "results/semantic_results.txt"
OUTPUT_DEFAULT = "results/fixed_hybrid_results.txt"


def read_trec(path):
    """Read a TREC-format result file: qid Q0 docid rank score tag."""
    by_qid = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split()
            if len(parts) != 6:
                continue
            qid, _, docid, rank, score, _ = parts
            try:
                rank = int(rank)
                score = float(score)
            except ValueError:
                continue
            by_qid[qid].append((docid, rank, score))
    for qid in by_qid:
        by_qid[qid].sort(key=lambda x: x[1])
    return by_qid


def rrf_fuse(bm25, semantic, k=60, top_k=20):
    """Reciprocal Rank Fusion. For each query, sum 1/(k + rank) across systems."""
    all_qids = sorted(set(bm25) | set(semantic))
    fused = {}
    for qid in all_qids:
        scores = defaultdict(float)
        for docid, rank, _ in bm25.get(qid, []):
            scores[docid] += 1.0 / (k + rank)
        for docid, rank, _ in semantic.get(qid, []):
            scores[docid] += 1.0 / (k + rank)
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]
        fused[qid] = ranked
    return fused


def write_trec(fused, path, tag="rrf"):
    with open(path, "w", encoding="utf-8") as f:
        for qid in sorted(fused):
            for i, (docid, score) in enumerate(fused[qid], start=1):
                f.write(f"{qid} Q0 {docid} {i} {score:.8f} {tag}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bm25", default=BM25_DEFAULT)
    p.add_argument("--semantic", default=SEMANTIC_DEFAULT)
    p.add_argument("--output", default=OUTPUT_DEFAULT)
    p.add_argument("--k", type=int, default=60)
    p.add_argument("--top-k", type=int, default=20)
    a = p.parse_args()

    print(f"Reading BM25: {a.bm25}")
    bm25 = read_trec(a.bm25)
    print(f"  queries: {len(bm25)}")
    print(f"Reading semantic: {a.semantic}")
    semantic = read_trec(a.semantic)
    print(f"  queries: {len(semantic)}")

    print(f"RRF with k={a.k}, top_k={a.top_k}")
    fused = rrf_fuse(bm25, semantic, k=a.k, top_k=a.top_k)
    print(f"  fused queries: {len(fused)}")

    write_trec(fused, a.output, tag="rrf")
    print(f"Wrote {a.output}")

    n_lines = sum(len(v) for v in fused.values())
    print(f"Total lines: {n_lines}")


if __name__ == "__main__":
    main()
