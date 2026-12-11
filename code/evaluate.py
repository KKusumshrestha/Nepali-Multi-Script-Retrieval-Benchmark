#!/usr/bin/env python3
"""Evaluation harness: nDCG@10, MAP, MRR, Recall@10, Recall@20 on test queries."""
import argparse
import csv
import math
import sys
from collections import defaultdict

csv.field_size_limit(sys.maxsize)

QRELS_DEFAULT = "qrels_final.csv"
QUERIES_DEFAULT = "queries_final.csv"
TEST_IDS_DEFAULT = "test_query_ids.txt"


def read_trec(path, top_k=20):
    """Read TREC format -> {qid: [(docid, rank), ...]} limited to top_k."""
    by_qid = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split()
            if len(parts) != 6:
                continue
            qid, _, docid, rank, score, _ = parts
            try:
                rank = int(rank)
            except ValueError:
                continue
            if rank <= top_k:
                by_qid[qid].append((docid, rank))
    for qid in by_qid:
        by_qid[qid].sort(key=lambda x: x[1])
    return by_qid


def read_qrels(path):
    qrels = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            qrels[(r["query_id"], r["doc_id"])] = int(r["relevance_label"])
    return qrels


def read_test_ids(path):
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def read_query_meta(path):
    meta = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            meta[r["query_id"]] = {
                "script": r.get("script", ""),
                "service_category": r.get("service_category", ""),
                "specificity": r.get("specificity", ""),
            }
    return meta


def dcg_at_k(rels, k):
    """Discounted cumulative gain at k. rels is list of ints (0/1/2)."""
    dcg = 0.0
    for i, rel in enumerate(rels[:k], start=1):
        dcg += (2 ** rel - 1) / math.log2(i + 1)
    return dcg


def ndcg_at_k(ranked_docids, qrels, qid, k=10):
    rels = [qrels.get((qid, d), 0) for d in ranked_docids[:k]]
    dcg = dcg_at_k(rels, k)
    # ideal: sort all relevant labels descending (from full qrels for this query)
    ideal_rels = sorted(
        [r for (q, _), r in qrels.items() if q == qid], reverse=True
    )
    idcg = dcg_at_k(ideal_rels, k)
    if idcg == 0:
        return 0.0
    return dcg / idcg


def average_precision(ranked_docids, qrels, qid):
    """AP over the retrieved list. Relevant = label > 0."""
    hits = 0
    precisions = []
    n_rel_in_pool = sum(
        1 for (q, _), r in qrels.items() if q == qid and r > 0
    )
    if n_rel_in_pool == 0:
        return None
    for i, d in enumerate(ranked_docids, start=1):
        if qrels.get((qid, d), 0) > 0:
            hits += 1
            precisions.append(hits / i)
    if not precisions:
        return 0.0
    return sum(precisions) / n_rel_in_pool


def reciprocal_rank(ranked_docids, qrels, qid):
    for i, d in enumerate(ranked_docids, start=1):
        if qrels.get((qid, d), 0) > 0:
            return 1.0 / i
    return 0.0


def recall_at_k(ranked_docids, qrels, qid, k):
    n_rel_in_pool = sum(
        1 for (q, _), r in qrels.items() if q == qid and r > 0
    )
    if n_rel_in_pool == 0:
        return None
    hits = sum(
        1 for d in ranked_docids[:k] if qrels.get((qid, d), 0) > 0
    )
    return hits / n_rel_in_pool


def compute_metrics(ranked, qrels, test_ids):
    """ranked: {qid: [(docid, rank), ...]}. Returns per-query metric dicts."""
    per_query = []
    for qid in test_ids:
        docs = [d for d, _ in ranked.get(qid, [])]
        ndcg = ndcg_at_k(docs, qrels, qid, k=10)
        ap = average_precision(docs, qrels, qid)
        rr = reciprocal_rank(docs, qrels, qid)
        r10 = recall_at_k(docs, qrels, qid, 10)
        r20 = recall_at_k(docs, qrels, qid, 20)
        per_query.append({
            "query_id": qid,
            "nDCG@10": ndcg,
            "AP": ap if ap is not None else 0.0,
            "RR": rr,
            "Recall@10": r10 if r10 is not None else 0.0,
            "Recall@20": r20 if r20 is not None else 0.0,
        })
    return per_query


def mean(per_query, key):
    vals = [q[key] for q in per_query]
    return sum(vals) / len(vals) if vals else 0.0


def aggregate(per_query):
    return {
        "nDCG@10": mean(per_query, "nDCG@10"),
        "MAP": mean(per_query, "AP"),
        "MRR": mean(per_query, "RR"),
        "Recall@10": mean(per_query, "Recall@10"),
        "Recall@20": mean(per_query, "Recall@20"),
        "n_queries": len(per_query),
    }


def group_by(per_query, qmeta, field):
    """Group per-query metrics by a field in qmeta (script, service_category, specificity)."""
    groups = defaultdict(list)
    for q in per_query:
        g = qmeta.get(q["query_id"], {}).get(field, "?")
        groups[g].append(q)
    out = {}
    for g, qs in groups.items():
        out[g] = {"metrics": aggregate(qs), "n": len(qs)}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True, help="Path to a TREC result file")
    p.add_argument("--qrels", default=QRELS_DEFAULT)
    p.add_argument("--queries", default=QUERIES_DEFAULT)
    p.add_argument("--test-ids", default=TEST_IDS_DEFAULT)
    p.add_argument("--name", default=None, help="System name for the table")
    p.add_argument("--out-prefix", default="results/eval")
    a = p.parse_args()

    name = a.name or a.results.split("/")[-1].replace(".txt", "")

    print(f"Loading qrels: {a.qrels}")
    qrels = read_qrels(a.qrels)
    print(f"  judgments: {len(qrels)}")
    print(f"Loading test ids: {a.test_ids}")
    test_ids = read_test_ids(a.test_ids)
    print(f"  test queries: {len(test_ids)}")
    print(f"Loading query metadata: {a.queries}")
    qmeta = read_query_meta(a.queries)
    print(f"Loading results: {a.results}")
    ranked = read_trec(a.results, top_k=20)
    print(f"  queries in result file: {len(ranked)}")

    print(f"Computing metrics for {name}...")
    per_query = compute_metrics(ranked, qrels, test_ids)

    overall = aggregate(per_query)
    print(f"\n=== Overall metrics — {name} ===")
    print(f"  nDCG@10:    {overall['nDCG@10']:.4f}")
    print(f"  MAP:        {overall['MAP']:.4f}")
    print(f"  MRR:        {overall['MRR']:.4f}")
    print(f"  Recall@10:  {overall['Recall@10']:.4f}")
    print(f"  Recall@20:  {overall['Recall@20']:.4f}")
    print(f"  n queries:  {overall['n_queries']}")

    # Per-script
    by_script = group_by(per_query, qmeta, "script")
    print(f"\n=== By script — {name} ===")
    for s in sorted(by_script):
        m = by_script[s]["metrics"]
        print(f"  {s:15s} n={by_script[s]['n']:4d}  "
              f"nDCG@10={m['nDCG@10']:.4f}  MAP={m['MAP']:.4f}  MRR={m['MRR']:.4f}")

    # Per-category
    by_cat = group_by(per_query, qmeta, "service_category")
    print(f"\n=== By service_category — {name} ===")
    for c in sorted(by_cat):
        m = by_cat[c]["metrics"]
        print(f"  {c:25s} n={by_cat[c]['n']:4d}  "
              f"nDCG@10={m['nDCG@10']:.4f}  MAP={m['MAP']:.4f}")

    # Per-specificity
    by_spec = group_by(per_query, qmeta, "specificity")
    print(f"\n=== By specificity — {name} ===")
    for sp in sorted(by_spec):
        m = by_spec[sp]["metrics"]
        print(f"  {sp:10s} n={by_spec[sp]['n']:4d}  "
              f"nDCG@10={m['nDCG@10']:.4f}  MAP={m['MAP']:.4f}")

    # Per-query CSV for downstream stats
    out_pq = f"{a.out_prefix}_per_query_{name}.csv"
    with open(out_pq, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["query_id","nDCG@10","AP","RR",
                                           "Recall@10","Recall@20"])
        w.writeheader()
        for q in per_query:
            w.writerow(q)
    print(f"\nWrote per-query metrics: {out_pq}")

    # Summary CSV row
    summary_row = {
        "system": name,
        "nDCG@10": f"{overall['nDCG@10']:.4f}",
        "MAP": f"{overall['MAP']:.4f}",
        "MRR": f"{overall['MRR']:.4f}",
        "Recall@10": f"{overall['Recall@10']:.4f}",
        "Recall@20": f"{overall['Recall@20']:.4f}",
        "n_queries": overall['n_queries'],
    }
    summary_path = "results/evaluation_summary.csv"
    write_header = not __import__("os").path.exists(summary_path)
    with open(summary_path, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(summary_row)
    print(f"Appended to: {summary_path}")


if __name__ == "__main__":
    main()
