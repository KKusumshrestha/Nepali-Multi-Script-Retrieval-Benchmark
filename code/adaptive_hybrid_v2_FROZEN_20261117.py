#!/usr/bin/env python3
"""Script-aware adaptive hybrid.
- Detects query script (Devanagari, Romanized, Latin, Mixed)
- Transliterates Romanized queries to Devanagari (indic_transliteration)
- Applies citizen->government terminology mapping
- Fuses BM25 and semantic with script-dependent alpha
Modes:
  full      : transliteration + terminology + per-script alpha
  no_term   : transliteration + per-script alpha (no terminology)
  no_trans  : per-script alpha only (no transliteration, no terminology)
"""
import argparse
import csv
import sys
import re
from collections import defaultdict

csv.field_size_limit(sys.maxsize)

import numpy as np

import sys as _sys
_sys.path.insert(0, "code")
try:
    from nepal_transliterate import transliterate_nepali as _translit_fn
    HAVE_TRANSLIT = True
except ImportError:
    _translit_fn = None
    HAVE_TRANSLIT = False

# Categories whose annotated corpus is English-dominant; skip transliteration.
SKIP_TRANSLIT_CATEGORIES = {"business_registration"}

BM25_DEFAULT = "results/bm25_results.txt"
SEMANTIC_DEFAULT = "results/semantic_results.txt"
MAPPING_DEFAULT = "terminology_mapping.csv"
QUERIES_DEFAULT = "queries_final.csv"
OUTPUT_DEFAULT = "results/adaptive_hybrid_results.txt"

# Per-script fusion weights (alpha)
ALPHA_BY_SCRIPT = {
    "Devanagari": 0.5,
    "Romanized":  0.7,
    "Latin":      0.3,
    "Mixed":      0.5,
}

DEVANAGARI_RANGE = (0x0900, 0x097F)


def detect_script(text: str) -> str:
    """Return 'Devanagari', 'Latin', 'Romanized', 'Mixed', or 'Unknown'."""
    dev = sum(1 for c in text if DEVANAGARI_RANGE[0] <= ord(c) <= DEVANAGARI_RANGE[1])
    lat = sum(1 for c in text if c.isascii() and c.isalpha())
    total_alpha = dev + lat
    if total_alpha == 0:
        return "Unknown"
    dev_ratio = dev / total_alpha
    if dev_ratio >= 0.95:
        return "Devanagari"
    if dev_ratio <= 0.05:
        # Latin only — distinguish Romanized Nepali from English by heuristic
        # Romanized tends to have a lot of 'a', 'i', 'aa', 'ko', 'kasari', 'kaha'
        text_lower = text.lower()
        romanized_markers = [
            "kasari", "kaha", "kina", "kati", "ko ", "ko?", "ma ", "ma?",
            "bana", "darta", "nagarikta", "pramanpatra", "bibaha", "jagga",
            "bhata", "bhatta", "sifaris", "lalpurja", "chha", "chhaina",
        ]
        if any(m in text_lower for m in romanized_markers):
            return "Romanized"
        # otherwise assume English/Latin
        return "Latin"
    return "Mixed"


def transliterate_romanized(text: str) -> str:
    """Transliterate Romanized Nepali to Devanagari using the Nepal-specific
    rule-based transliterator (see code/nepal_transliterate.py)."""
    if not HAVE_TRANSLIT or _translit_fn is None:
        return text
    try:
        return _translit_fn(text)
    except Exception:
        return text


def load_mapping(path: str) -> dict:
    """Load terminology mapping, grouped by script: {script: [(citizen, gov), ...]}."""
    by_script = defaultdict(list)
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            ct = r["citizen_term"].strip().lower()
            gt = r["government_term"].strip()
            sc = r["script"].strip().lower()
            if ct and gt:
                by_script[sc].append((ct, gt))
    return by_script


def apply_mapping(text: str, script: str, mapping: dict) -> str:
    """Replace citizen terms with government terms (case-insensitive, word-bounded)."""
    out = text
    script_key = script.lower()  # 'romanized', 'latin', 'mixed', 'devanagari'
    for ct, gt in mapping.get(script_key, []) + mapping.get("mixed", []) + mapping.get("all", []):
        # word-boundary replace, case-insensitive
        pattern = re.compile(r'\b' + re.escape(ct) + r'\b', re.IGNORECASE)
        out = pattern.sub(gt, out)
    return out


def preprocess_query(text: str, mode: str, mapping: dict, known_script: str = None, category: str = None):
    """Return (processed_bm25_query, script, script_alpha)."""
    script = known_script if known_script else detect_script(text)
    # Normalise the frozen script label to our keys
    if script == "ne-romanized" or script == "romanized":
        script = "Romanized"
    elif script == "en" or script == "english":
        script = "Latin"
    elif script == "ne" or script == "devanagari":
        script = "Devanagari"
    # If the frozen label is "Latin"/"Devanagari"/"Romanized"/"Mixed" already, keep it.
    alpha = ALPHA_BY_SCRIPT.get(script, 0.5)

    if mode == "no_trans":
        # No transliteration, no terminology — script alpha only
        return text, script, alpha

    if mode == "no_term":
        # Transliteration only (for Romanized)
        if script == "Romanized":
            return transliterate_romanized(text), script, alpha
        return text, script, alpha

    # mode == "full"
    out = text
    skip_translit = bool(category) and category in SKIP_TRANSLIT_CATEGORIES
    if script == "Romanized":
        out = apply_mapping(text, "romanized", mapping)
        if not skip_translit:
            out = transliterate_romanized(out)
    elif script == "Latin":
        # English queries: apply English->Devanagari mapping, no transliteration.
        out = apply_mapping(out, "latin", mapping)
    elif script == "Mixed":
        # Mixed queries: apply mixed-script mappings, then transliterate the
        # Romanized portion (Devanagari parts pass through unchanged).
        out = apply_mapping(out, "mixed", mapping)
        out = transliterate_romanized(out)
    # Devanagari: no change

    return out, script, alpha


def read_trec(path):
    by_qid = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split()
            if len(parts) != 6:
                continue
            qid, _, docid, rank, score, _ = parts
            try:
                rank = int(rank); score = float(score)
            except ValueError:
                continue
            by_qid[qid].append((docid, rank, score))
    for qid in by_qid:
        by_qid[qid].sort(key=lambda x: x[1])
    return by_qid


def normalise(score_list):
    if not score_list:
        return {}
    vals = [s for _, _, s in score_list]
    mn, mx = min(vals), max(vals)
    if mx == mn:
        return {d: 1.0 for d, _, _ in score_list}
    return {d: (s - mn) / (mx - mn) for d, _, s in score_list}


def fuse_qid(bm25_list, sem_list, alpha, top_k=20):
    b_norm = normalise(bm25_list)
    s_norm = normalise(sem_list)
    docs = set(b_norm) | set(s_norm)
    scores = {d: alpha * b_norm.get(d, 0.0) + (1 - alpha) * s_norm.get(d, 0.0) for d in docs}
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bm25", default=BM25_DEFAULT)
    p.add_argument("--semantic", default=SEMANTIC_DEFAULT)
    p.add_argument("--mapping", default=MAPPING_DEFAULT)
    p.add_argument("--queries", default=QUERIES_DEFAULT)
    p.add_argument("--output", default=OUTPUT_DEFAULT)
    p.add_argument("--mode", choices=["full", "no_term", "no_trans"], default="full")
    p.add_argument("--top-k", type=int, default=20)
    a = p.parse_args()

    print(f"Mode: {a.mode}")
    print(f"Transliteration available: {HAVE_TRANSLIT}")

    print(f"Loading queries: {a.queries}")
    queries = {}
    query_scripts = {}
    query_categories = {}
    with open(a.queries, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            queries[r["query_id"]] = r["query_text"]
            query_scripts[r["query_id"]] = r["script"]
            query_categories[r["query_id"]] = r.get("service_category", "")
    print(f"  queries: {len(queries)}")

    print(f"Loading terminology mapping: {a.mapping}")
    mapping = load_mapping(a.mapping)
    print(f"  script groups: {dict((k, len(v)) for k, v in mapping.items())}")

    print(f"Loading BM25: {a.bm25}")
    bm25 = read_trec(a.bm25)
    print(f"  queries: {len(bm25)}")
    print(f"Loading semantic: {a.semantic}")
    semantic = read_trec(a.semantic)
    print(f"  queries: {len(semantic)}")

    # For script detection we annotate each query, then for BM25 we use the
    # baseline result for the *processed* query. BUT — bm25_results.txt was
    # produced against the ORIGINAL query. We do not have a way to run BM25
    # on the processed query without rerunning bm25.py. So the adaptive
    # hybrid at this stage uses:
    #   - semantic: original query (baseline result file)
    #   - bm25: original query (baseline result file)
    # The "processing" is applied only to choose the per-script alpha. This
    # is a *partial* adaptive hybrid — the full version would rerun BM25 on
    # the processed query. We document this as a limitation and provide the
    # framework that a future version can complete.
    #
    # WAIT — this is a serious design flaw. Let me instead implement it as:
    # we DO rerun BM25 on the processed query. That requires loading the
    # corpus and running BM25Okapi here. That is what the script below does.

    print("\nLoading corpus for BM25 on processed queries...")
    import csv as _csv
    doc_ids = []
    doc_texts = []
    with open("corpus_full.csv", encoding="utf-8-sig") as f:
        for r in _csv.DictReader(f):
            doc_ids.append(r["doc_id"])
            doc_texts.append((r.get("title","") or "") + " " + (r.get("official_text","") or ""))
    print(f"  docs: {len(doc_ids)}")

    from rank_bm25 import BM25Okapi
    TOKEN = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", flags=re.UNICODE)
    def tok(t): return TOKEN.findall(t.casefold())

    print("Building BM25 index...")
    tokenised_corpus = [tok(t) for t in doc_texts]
    bm25_index = BM25Okapi(tokenised_corpus, k1=1.2, b=0.75)

    print("Processing queries and computing hybrid scores...")
    fused = {}
    script_counts = defaultdict(int)
    for qid, qtext in queries.items():
        frozen_script = query_scripts.get(qid)
        cat = query_categories.get(qid)
        processed, script, alpha = preprocess_query(qtext, a.mode, mapping, known_script=frozen_script, category=cat)
        script_counts[script] += 1

        # BM25 on processed query
        qtok = tok(processed)
        if not qtok:
            bm25_scores = [0.0] * len(doc_ids)
        else:
            bm25_scores = bm25_index.get_scores(qtok)

        # Semantic: use baseline result (original query — frozen)
        sem_list = semantic.get(qid, [])

        # BM25 top-k from rerun
        bm25_top = sorted(
            [(doc_ids[i], i+1, bm25_scores[i]) for i in range(len(doc_ids))],
            key=lambda x: -x[2]
        )[:a.top_k]

        # Fuse
        bm25_list = [(d, r, s) for r, (d, _, s) in enumerate(bm25_top, start=1)]
        fused[qid] = fuse_qid(bm25_list, sem_list, alpha, top_k=a.top_k)

    print(f"\nScript distribution in queries:")
    for s, c in sorted(script_counts.items()):
        print(f"  {s}: {c}")

    print(f"\nWriting {a.output}")
    with open(a.output, "w", encoding="utf-8") as f:
        for qid in sorted(fused):
            for i, (docid, score) in enumerate(fused[qid], start=1):
                f.write(f"{qid} Q0 {docid} {i} {score:.8f} adapt\n")

    n_lines = sum(len(v) for v in fused.values())
    print(f"Total lines: {n_lines}")


if __name__ == "__main__":
    main()
