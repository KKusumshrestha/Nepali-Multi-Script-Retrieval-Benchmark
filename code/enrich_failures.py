#!/usr/bin/env python3
"""Enrich the failure sample with top-1 doc, relevance, and top-10 relevant count."""
import csv
import sys
from collections import defaultdict

csv.field_size_limit(sys.maxsize)

METRICS = "nDCG@10"


def read_qrels(path):
    qrels = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            qrels[(r["query_id"], r["doc_id"])] = int(r["relevance_label"])
    return qrels


def read_trec(path):
    by_qid = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split()
            if len(parts) != 6:
                continue
            qid, _, docid, rank, score, _ = parts
            try:
                rank = int(rank)
            except ValueError:
                continue
            by_qid[qid].append((docid, rank))
    for qid in by_qid:
        by_qid[qid].sort(key=lambda x: x[1])
    return by_qid


def main():
    qrels = read_qrels("qrels_final.csv")

    result_files = {
        "bm25": "results/bm25_results.txt",
        "semantic": "results/semantic_results.txt",
        "fixed_hybrid": "results/fixed_hybrid_results.txt",
        "tuned_linear": "results/tuned_linear_hybrid_results.txt",
    }
    results = {s: read_trec(p) for s, p in result_files.items()}

    # Load the sample
    with open("error_analysis_sample.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    for r in rows:
        sys_name = r["system"]
        qid = r["query_id"]
        top = results.get(sys_name, {}).get(qid, [])
        top1_doc = top[0][0] if top else ""
        top1_rel = qrels.get((qid, top1_doc), 0) if top1_doc else ""
        top10_rel = sum(1 for d, _ in top[:10] if qrels.get((qid, d), 0) > 0)
        r["top1_doc"] = top1_doc
        r["top1_relevant"] = str(top1_rel) if top1_doc else ""
        r["top10_relevant_count"] = str(top10_rel)

    with open("error_analysis_sample.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"Enriched {len(rows)} rows")
    # Summary
    from collections import Counter
    print("By system:", dict(Counter(r["system"] for r in rows)))
    print("By script:", dict(Counter(r["script"] for r in rows)))


if __name__ == "__main__":
    main()
