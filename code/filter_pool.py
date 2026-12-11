import csv
import sys
csv.field_size_limit(__import__('sys').maxsize)

POOL = "pooled_pairs.csv"
CORPUS = "corpus_full.csv"
OUTPUT = "pooled_pairs_annotated.csv"

# Load annotated doc IDs
annotated_ids = set()
with open(CORPUS, encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        if row["is_annotated"].lower() == "true":
            annotated_ids.add(row["doc_id"])

# Filter pool
with open(POOL, encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))

filtered = [r for r in rows if r["doc_id"] in annotated_ids]

with open(OUTPUT, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(filtered)

print(f"Pool before filter: {len(rows)}")
print(f"Pool after filter: {len(filtered)}")
print(f"Removed (distractors): {len(rows) - len(filtered)}")