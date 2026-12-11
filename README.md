# Multi-Script Information Retrieval for Nepali E-Government
**A Multi-Script Benchmark and Comparative Evaluation of Lexical, Semantic, and Hybrid Search**

## Overview
This repository contains the complete codebase, frozen benchmark artefacts, and evaluation results for my MSc Data Science dissertation (STW7048CEM) at Softwarica College of IT & E-Commerce / Coventry University.

Citizens searching for official Nepal Government information often express the same need in Devanagari, English, or informal Romanized Nepali. This project constructs a multi-script benchmark of 906 documents and 288 queries, and evaluates five retrieval systems: BM25, multilingual E5, fixed Reciprocal Rank Fusion (RRF), validation-tuned linear fusion, and a script-aware adaptive hybrid.

## ⚖️ Ethical Compliance and Licensing
Because this research directly addresses the ethical, legal, and social implications of releasing a multi-script retrieval benchmark (RQ2), strict ethical guidelines were followed:
*   **No Personal Data:** The corpus consists entirely of publicly accessible government information. No personal citizen records, application histories, or personally identifiable information (PII) are included.
*   **Robots.txt Compliance:** The crawler strictly respected `robots.txt` rules (RFC 9309 default-allow semantics).
*   **Licensing:** This dataset and associated code are released under a **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)** License. You are free to use and adapt this for academic research, but **commercial use is strictly prohibited**. 
*   **Provenance:** All frozen artefacts are secured via SHA-256 digests to ensure reproducibility (see `hashes.txt`).

## 📂 Repository Structure
*   **`/code`**: Python scripts for the retrieval pipeline. Includes data preprocessing, script detection, the Nepal-specific transliterator, BM25, Semantic E5, fusion methods, and statistical evaluation.
*   **`/results`**: CSV files containing the evaluation metrics (nDCG@10, MAP, MRR, Recall), per-script ablations, statistical significance testing (FDR-corrected), and failure taxonomy classifications.
*   **`corpus_full.csv`**: The frozen benchmark containing 906 documents (169 annotated information units, 737 distractors).
*   **`queries_final.csv`**: The 288 citizen-style queries (96 Devanagari, 72 Latin, 96 Romanized, 24 Mixed).
*   **`qrels_final_FROZEN.csv`**: The 2,934 graded relevance judgements (intra-rater Krippendorff's α = 0.9700).
*   **`terminology_mapping_FROZEN.csv`**: The 39-row citizen-to-government terminology mapping table.

## 🛠️ Installation and Setup
To reproduce the experiments, ensure you have Python 3.13 installed. Install the required dependencies using:
```bash
pip install -r requirements.txt
