#!/usr/bin/env python3
"""Paired bootstrap, Cliff's delta, and FDR correction for system comparisons.

Reads per-query metric CSVs (one row per query, columns: query_id, nDCG@10,
AP, RR, Recall@10, Recall@20) and computes:
  - Mean difference between two systems
  - Paired bootstrap 95% CI on the difference
  - Bootstrap p-value
  - Cliff's delta effect size
  - Benjamini-Hochberg FDR correction across all pairwise comparisons

Usage:
    python3 code/stats.py --systems system1 system2 system3 ...
The script looks for eval_per_query_<system>.csv in results/ and compares
every pair.
"""
import argparse
import csv
import math
import os
import random
import sys
from itertools import combinations

csv.field_size_limit(sys.maxsize)

METRICS = ["nDCG@10", "AP", "RR", "Recall@10", "Recall@20"]
N_BOOT = 1000
SEED = 42


def read_per_query(path):
    """Returns {query_id: {metric: value}}."""
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            qid = r["query_id"]
            out[qid] = {m: float(r[m]) for m in METRICS if m in r}
    return out


def paired_bootstrap(sys_a, sys_b, metric, n_boot=N_BOOT, seed=SEED):
    """Paired bootstrap over common query_ids.
    Returns (mean_diff, ci_low, ci_high, p_value)."""
    common = sorted(set(sys_a) & set(sys_b))
    if len(common) < 5:
        return None
    diffs = [sys_a[q][metric] - sys_b[q][metric] for q in common]
    n = len(diffs)
    observed_mean = sum(diffs) / n

    rng = random.Random(seed)
    boot_means = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    boot_means.sort()
    ci_low = boot_means[int(0.025 * n_boot)]
    ci_high = boot_means[int(0.975 * n_boot)]
    # Two-sided p: fraction of bootstrap samples whose mean is on the
    # opposite side of zero from the observed mean, doubled.
    if observed_mean == 0:
        p = 1.0
    else:
        if observed_mean > 0:
            count = sum(1 for b in boot_means if b <= 0)
        else:
            count = sum(1 for b in boot_means if b >= 0)
        p = min(1.0, 2 * count / n_boot)
    return observed_mean, ci_low, ci_high, p


def cliffs_delta(sys_a, sys_b, metric):
    """Cliff's delta: P(A>B) - P(A<B). Range [-1, 1]."""
    common = sorted(set(sys_a) & set(sys_b))
    a = [sys_a[q][metric] for q in common]
    b = [sys_b[q][metric] for q in common]
    n = len(a)
    if n == 0:
        return 0.0
    greater = 0
    less = 0
    for i in range(n):
        for j in range(n):
            if a[i] > b[j]:
                greater += 1
            elif a[i] < b[j]:
                less += 1
    return (greater - less) / (n * n)


def interpret_delta(d):
    """Interpretation of Cliff's delta."""
    ad = abs(d)
    if ad < 0.147:
        return "negligible"
    elif ad < 0.33:
        return "small"
    elif ad < 0.474:
        return "medium"
    else:
        return "large"


def fdr_bh(p_values):
    """Benjamini-Hochberg FDR correction.
    Returns list of adjusted p-values in the same order as input."""
    n = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * n
    prev = 1.0
    for rank, (idx, p) in enumerate(reversed(indexed), start=1):
        adj = min(prev, p * n / (n - rank + 1))
        adjusted[idx] = adj
        prev = adj
    return adjusted


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--systems", nargs="+", required=True,
                   help="System names, e.g. bm25 semantic tuned_linear adaptive_v2")
    p.add_argument("--metric", default="nDCG@10", choices=METRICS)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--output", default="results/statistics_summary.csv")
    a = p.parse_args()

    # Load per-query metrics for each system
    systems = {}
    for s in a.systems:
        path = os.path.join(a.results_dir, f"eval_per_query_{s}.csv")
        if not os.path.exists(path):
            print(f"WARNING: {path} not found, skipping {s}")
            continue
        systems[s] = read_per_query(path)
        print(f"Loaded {s}: {len(systems[s])} queries")

    if len(systems) < 2:
        print("Need at least 2 systems")
        sys.exit(1)

    metric = a.metric
    print(f"\n=== Paired bootstrap + Cliff's delta (metric={metric}) ===\n")

    # All pairwise comparisons
    results = []
    for s1, s2 in combinations(sorted(systems.keys()), 2):
        bs = paired_bootstrap(systems[s1], systems[s2], metric)
        if bs is None:
            continue
        mean_diff, ci_low, ci_high, p_val = bs
        delta = cliffs_delta(systems[s1], systems[s2], metric)
        results.append({
            "system_a": s1,
            "system_b": s2,
            "metric": metric,
            "mean_diff": mean_diff,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "p_value": p_val,
            "cliffs_delta": delta,
            "delta_interpretation": interpret_delta(delta),
        })

    # FDR correction across all p-values
    p_values = [r["p_value"] for r in results]
    adjusted = fdr_bh(p_values)
    for r, adj in zip(results, adjusted):
        r["p_adjusted"] = adj
        r["significant_after_fdr"] = adj < 0.05

    # Print table
    print(f"{'A':18s} {'B':18s} {'diff':>8s} {'95% CI':>20s} {'p':>7s} {'p_FDR':>7s} {'delta':>7s} {'interpret':>10s} {'sig':>5s}")
    for r in results:
        ci = f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]"
        print(f"{r['system_a']:18s} {r['system_b']:18s} {r['mean_diff']:+8.4f} {ci:>20s} "
              f"{r['p_value']:7.4f} {r['p_adjusted']:7.4f} {r['cliffs_delta']:+7.3f} "
              f"{r['delta_interpretation']:>10s} {'YES' if r['significant_after_fdr'] else 'no':>5s}")

    # Write CSV
    with open(a.output, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "system_a", "system_b", "metric", "mean_diff", "ci_low", "ci_high",
            "p_value", "p_adjusted", "cliffs_delta", "delta_interpretation",
            "significant_after_fdr",
        ])
        w.writeheader()
        w.writerows(results)
    print(f"\nWrote {a.output} ({len(results)} comparisons)")


if __name__ == "__main__":
    main()
