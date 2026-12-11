#!/usr/bin/env python3
"""Sample 100 failures (nDCG@10 < 0.2) across systems, stratified by script.

Reads eval_per_query_*.csv files and queries_final.csv, produces
error_analysis_sample.csv with 25 failures per system. Stratified by script
so Romanized is over-sampled.
"""
import argparse
import csv
import random
import sys
from collections import defaultdict

csv.field_size_limit(sys.maxsize)

SYSTEMS = {
    "bm25": "eval_per_query_bm25.csv",
    "semantic": "eval_per_query_semantic.csv",
    "fixed_hybrid": "eval_per_query_fixed_hybrid.csv",
    "tuned_linear": "eval_per_query_tuned_linear.csv",
}

METRIC = "nDCG@10"
THRESHOLD = 0.2
N_PER_SYSTEM = 25
SEED = 42


def read_per_query(path):
    with open(path, encoding="utf-8-sig") as f:
        return {r["query_id"]: float(r[METRIC]) for r in csv.DictReader(f)}


def read_query_meta(path):
    meta = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            meta[r["query_id"]] = {
                "query_text": r["query_text"],
                "script": r["script"],
                "service_category": r["service_category"],
                "specificity": r["specificity"],
            }
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="results")
    p.add_argument("--queries", default="queries_final.csv")
    p.add_argument("--qrels", default="qrels_final.csv")
    p.add_argument("--output", default="error_analysis_sample.csv")
    a = p.parse_args()

    meta = read_query_meta(a.queries)
    rng = random.Random(SEED)

    rows = []
    for sys_name, fname in SYSTEMS.items():
        metrics = read_per_query(f"{a.results_dir}/{fname}")
        failures = [(q, s) for q, s in metrics.items() if s < THRESHOLD]

        # Stratify by script: take as many Romanized failures as possible,
        # then fill with other scripts.
        by_script = defaultdict(list)
        for q, s in failures:
            by_script[meta.get(q, {}).get("script", "?")].append((q, s))

        picked = []
        # Target: 10 Romanized, 5 Devanagari, 5 Latin, 5 Mixed (or as close as possible)
        for script, target in [("Romanized", 10), ("Devanagari", 5),
                               ("Latin", 5), ("Mixed", 5)]:
            pool = by_script.get(script, [])
            rng.shuffle(pool)
            picked.extend(pool[:target])

        # Fill remaining from any script
        remaining = N_PER_SYSTEM - len(picked)
        if remaining > 0:
            all_rest = [(q, s) for q, s in failures if (q, s) not in picked]
            rng.shuffle(all_rest)
            picked.extend(all_rest[:remaining])

        # Trim to N_PER_SYSTEM
        picked = picked[:N_PER_SYSTEM]

        for q, score in picked:
            m = meta.get(q, {})
            rows.append({
                "system": sys_name,
                "query_id": q,
                "query_text": m.get("query_text", ""),
                "script": m.get("script", ""),
                "service_category": m.get("service_category", ""),
                "specificity": m.get("specificity", ""),
                "ndcg10": f"{score:.4f}",
                "top1_doc": "",
                "top1_relevant": "",
                "top10_relevant_count": "",
                "primary_mode": "",
                "secondary_mode": "",
                "rationale": "",
            })

    with open(a.output, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} failures to {a.output}")
    by_sys = defaultdict(int)
    for r in rows:
        by_sys[r["system"]] += 1
    print("Per system:")
    for s, c in sorted(by_sys.items()):
        print(f"  {s}: {c}")


if __name__ == "__main__":
    main()
