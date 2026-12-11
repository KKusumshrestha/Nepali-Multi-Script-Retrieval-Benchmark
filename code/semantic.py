#!/usr/bin/env python3
"""Dense retrieval baseline using intfloat/multilingual-e5-large."""
import argparse, csv, os, random, time
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
import sys
csv.field_size_limit(sys.maxsize)

SEED=42
MODEL_NAME="intfloat/multilingual-e5-large"

def read_csv(path,id_col,text_cols):
    with open(path,encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    if not rows or id_col not in rows[0]: raise ValueError(f"Missing {id_col!r} in {path}")
    if len({r[id_col] for r in rows})!=len(rows): raise ValueError(f"Duplicate IDs in {path}")
    for c in text_cols:
        if c not in rows[0]: raise ValueError(f"Missing {c!r} in {path}")
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--corpus", default="corpus_full.csv")
    p.add_argument("--queries",default="queries_final.csv")
    p.add_argument("--output",default="results/semantic_results.txt")
    p.add_argument("--model",default=MODEL_NAME)
    p.add_argument("--top-k",type=int,default=20)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--max-seq-length",type=int,default=512)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    a=p.parse_args()
    os.environ["PYTHONHASHSEED"]=str(SEED)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    torch.use_deterministic_algorithms(True,warn_only=True)
    start=time.perf_counter()
    docs=read_csv(a.corpus,"doc_id",["title","official_text"])
    queries=read_csv(a.queries,"query_id",["query_text"])
    if len(docs)<169 or len(queries)!=288:
        raise ValueError(f"Expected 169 docs and 288 queries; found {len(docs)} and {len(queries)}")
    model=SentenceTransformer(a.model,device=a.device)
    model.max_seq_length=a.max_seq_length
    passages=["passage: "+d["title"]+"\n"+d["official_text"] for d in docs]
    qtexts=["query: "+q["query_text"] for q in queries]
    dvec=model.encode(passages,batch_size=a.batch_size,convert_to_numpy=True,normalize_embeddings=True,show_progress_bar=True)
    qvec=model.encode(qtexts,batch_size=a.batch_size,convert_to_numpy=True,normalize_embeddings=True,show_progress_bar=True)
    sims=qvec @ dvec.T
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",encoding="utf-8",newline="\n") as f:
        for qi,q in enumerate(queries):
            order=sorted(range(len(docs)),key=lambda i:(-float(sims[qi,i]),docs[i]["doc_id"]))[:a.top_k]
            for rank,i in enumerate(order,1):
                f.write(f"{q['query_id']} Q0 {docs[i]['doc_id']} {rank} {float(sims[qi,i]):.8f} semantic\n")
    elapsed=time.perf_counter()-start
    print(f"SEMANTIC_RUNTIME_SECONDS={elapsed:.6f}")
    print(f"DEVICE={a.device} MODEL={a.model} OUTPUT={out} LINES={len(queries)*a.top_k}")
if __name__=="__main__": main()
