#!/usr/bin/env python3
"""Tuned linear hybrid: weighted fusion of BM25 and semantic scores.
Alpha is tuned on validation queries against real qrels; the final fused
result file is produced for all queries (evaluation filters by split later).
"""
import argparse
import csv
import sys
from collections import defaultdict

csv.field_size_limit(sys.maxsize)

BM25_DEFAULT = "results/bm25_results.txt"
SEMANTIC_DEFAULT = "results/semantic_results.txt"
QRELS_DEFAULT = "qrels_final.csv"
VAL_IDS_DEFAULT = "val_query_ids.txt"
OUTPUT_DEFAULT = "results/tuned_linear_hybrid_results.txt"


def read_trec(path):
    """Read TREC format into {qid: [(docid, rank, score), ...]} sorted by rank."""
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


def read_qrels(path):
    """Read qrels into {(qid, docid): relevance_int}."""
    qrels = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            qrels[(r["query_id"], r["doc_id"])] = int(r["relevance_label"])
    return qrels


def read_val_ids(path):
    """Read validation query ids, one per line."""
    with open(path, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def normalise_scores(score_list):
    """Min-max normalise a list of (docid, rank, score) to [0, 1].
    If all scores are equal, return all 1.0."""
    if not score_list:
        return {}
    vals = [s for _, _, s in score_list]
    mn, mx = min(vals), max(vals)
    if mx == mn:
        return {doc: 1.0 for doc, _, _ in score_list}
    return {doc: (s - mn) / (mx - mn) for doc, _, s in score_list}


def fuse(bm25, semantic, alpha, top_k=20):
    """score = alpha * bm25_norm + (1 - alpha) * semantic_norm.
    Documents with no score in one system contribute 0 for that system."""
    all_qids = sorted(set(bm25) | set(semantic))
    fused = {}
    for qid in all_qids:
        b = bm25.get(qid, [])
        s = semantic.get(qid, [])
        b_norm = normalise_scores(b)
        s_norm = normalise_scores(s)
        docs = set(b_norm) | set(s_norm)
        scores = {}
        for d in docs:
            scores[d] = alpha * b_norm.get(d, 0.0) + (1 - alpha) * s_norm.get(d, 0.0)
        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]
        fused[qid] = ranked
    return fused


def compute_map(fused, qrels, qids):
    """MAP over the given query ids. Relevant = label > 0."""
    aps = []
    for qid in qids:
        ranked = fused.get(qid, [])
        if not ranked:
            aps.append(0.0)
            continue
        rels = [1 if qrels.get((qid, d), 0) > 0 else 0 for d, _ in ranked]
        n_rel = sum(rels)
        if n_rel == 0:
            continue  # skip queries with no relevant docs in pool
        cum_rel = 0
        precisions = []
        for i, rel in enumerate(rels, start=1):
            if rel:
                cum_rel += 1
                precisions.append(cum_rel / i)
        aps.append(sum(precisions) / n_rel)
    return sum(aps) / len(aps) if aps else 0.0


def write_trec(fused, path, tag="tunedlin"):
    with open(path, "w", encoding="utf-8") as f:
        for qid in sorted(fused):
            for i, (docid, score) in enumerate(fused[qid], start=1):
                f.write(f"{qid} Q0 {docid} {i} {score:.8f} {tag}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bm25", default=BM25_DEFAULT)
    p.add_argument("--semantic", default=SEMANTIC_DEFAULT)
    p.add_argument("--qrels", default=QRELS_DEFAULT)
    p.add_argument("--val-ids", default=VAL_IDS_DEFAULT)
    p.add_argument("--output", default=OUTPUT_DEFAULT)
    p.add_argument("--top-k", type=int, default=20)
    a = p.parse_args()

    print(f"Reading BM25: {a.bm25}")
    bm25 = read_trec(a.bm25)
    print(f"  queries: {len(bm25)}")
    print(f"Reading semantic: {a.semantic}")
    semantic = read_trec(a.semantic)
    print(f"  queries: {len(semantic)}")
    print(f"Reading qrels: {a.qrels}")
    qrels = read_qrels(a.qrels)
    print(f"  judgments: {len(qrels)}")
    print(f"Reading validation ids: {a.val_ids}")
    val_ids = read_val_ids(a.val_ids)
    print(f"  validation queries: {len(val_ids)}")

    print("\nTuning alpha on validation queries (maximising MAP):")
    best_alpha = None
    best_map = -1.0
    results = []
    for alpha in [round(x / 10, 1) for x in range(11)]:
        fused = fuse(bm25, semantic, alpha, top_k=a.top_k)
        m = compute_map(fused, qrels, val_ids)
        results.append((alpha, m))
        print(f"  alpha={alpha:.1f}  val MAP={m:.4f}")
        if m > best_map:
            best_map = m
            best_alpha = alpha

    print(f"\nBest alpha: {best_alpha:.1f}  (val MAP = {best_map:.4f})")

    print(f"\nProducing final fusion with alpha={best_alpha:.1f}")
    fused = fuse(bm25, semantic, best_alpha, top_k=a.top_k)
    write_trec(fused, a.output, tag="tunedlin")

    n_lines = sum(len(v) for v in fused.values())
    print(f"Wrote {a.output}")
    print(f"Total lines: {n_lines}")


if __name__ == "__main__":
    main()
