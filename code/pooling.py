import csv
import sys
csv.field_size_limit(__import__('sys').maxsize)
from collections import defaultdict

BM25 = "results/bm25_results.txt"
SEMANTIC = "results/semantic_results.txt"
OUTPUT = "pooled_pairs.csv"

# Load top-10 from BM25
bm25_by_query = defaultdict(list)
with open(BM25) as f:
    for line in f:
        parts = line.strip().split()
        qid, _, doc_id, rank, score, _ = parts
        if int(rank) <= 20:
            bm25_by_query[qid].append(doc_id)


# Load top-10 from semantic
sem_by_query = defaultdict(list)
with open(SEMANTIC) as f:
    for line in f:
        parts = line.strip().split()
        qid, _, doc_id, rank, score, _ = parts
        if int(rank) <= 20:
            sem_by_query[qid].append(doc_id)

# Pool
all_queries = sorted(set(bm25_by_query.keys()) | set(sem_by_query.keys()))
rows = []
for qid in all_queries:
    bm25_docs = bm25_by_query.get(qid, [])
    sem_docs = sem_by_query.get(qid, [])
    bm25_rank = {d: i+1 for i, d in enumerate(bm25_docs)}
    sem_rank = {d: i+1 for i, d in enumerate(sem_docs)}
    union = set(bm25_rank) | set(sem_rank)
    for doc in sorted(union, key=lambda d: (bm25_rank.get(d, 999), sem_rank.get(d, 999))):
        rows.append({
            "query_id": qid,
            "doc_id": doc,
            "bm25_rank": bm25_rank.get(doc, ""),
            "semantic_rank": sem_rank.get(doc, ""),
        })

with open(OUTPUT, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["query_id", "doc_id", "bm25_rank", "semantic_rank"])
    writer.writeheader()
    writer.writerows(rows)

print(f"Total pooled pairs: {len(rows)}")
print(f"Queries covered: {len(all_queries)}")
print(f"Average pool size: {len(rows) / len(all_queries):.2f}")