#!/usr/bin/env python3
"""BM25 baseline for the frozen Nepali e-government benchmark."""
import argparse, csv, random, re, time
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
import sys
csv.field_size_limit(sys.maxsize)

SEED = 42
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", flags=re.UNICODE)

def tokenize(text: str):
    return TOKEN_PATTERN.findall(text.casefold())

def read_csv(path, id_col, text_cols):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or id_col not in rows[0]:
        raise ValueError(f"Missing required column {id_col!r} in {path}")
    if len({r[id_col] for r in rows}) != len(rows):
        raise ValueError(f"Duplicate IDs in {path}")
    for col in text_cols:
        if col not in rows[0]:
            raise ValueError(f"Missing required column {col!r} in {path}")
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--corpus", default="corpus_full.csv")
    p.add_argument("--queries", default="queries_final.csv")
    p.add_argument("--output", default="results/bm25_results.txt")
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--k1", type=float, default=1.2)
    p.add_argument("--b", type=float, default=0.75)
    a=p.parse_args()
    random.seed(SEED); np.random.seed(SEED)
    start=time.perf_counter()
    docs=read_csv(a.corpus,"doc_id",["title","official_text"])
    queries=read_csv(a.queries,"query_id",["query_text"])
    if len(docs)<169 or len(queries)!=288:
        raise ValueError(f"Expected 169 docs and 288 queries; found {len(docs)} and {len(queries)}")
    tokenized=[tokenize(f"{d['title']} {d['official_text']}") for d in docs]
    bm25=BM25Okapi(tokenized,k1=a.k1,b=a.b)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",encoding="utf-8",newline="\n") as f:
        for q in queries:
            scores=bm25.get_scores(tokenize(q["query_text"]))
            order=sorted(range(len(docs)),key=lambda i:(-float(scores[i]),docs[i]["doc_id"]))[:a.top_k]
            for rank,i in enumerate(order,1):
                f.write(f"{q['query_id']} Q0 {docs[i]['doc_id']} {rank} {float(scores[i]):.8f} bm25\n")
    elapsed=time.perf_counter()-start
    print(f"BM25_RUNTIME_SECONDS={elapsed:.6f}")
    print(f"OUTPUT={out} LINES={len(queries)*a.top_k}")
if __name__=="__main__": main()
