# Week3-Odisha-Schemes-RAG

A multilingual Retrieval-Augmented Generation (RAG) system built for querying **35 official Government of Odisha welfare scheme documents** in **English, Hindi, and Odia** on a single NVIDIA T4 GPU .

## Project Structure

```text
├── notebooks/
│   ├── 01_ingestion_and_evaluation.ipynb   # PDF parsing, Qdrant indexing & MRR benchmark
│   └── 02_chat_demo_app.ipynb              # Hybrid retrieval, reranking & FastAPI SSE chat UI
├── data/
│   ├── golden_set.csv                      # 50-question trilingual evaluation dataset
│   └── ingestion_manifest.json             # Chunk counts & indexing timings
├── requirements.txt
└── README.md
```

## Tech Stack

- **PDF Extraction:** `PyMuPDF` (font-size & bold-flag heading detection with 1-indexed page citations)
- **Embeddings & Reranking:** `BAAI/bge-m3` (dense + sparse hybrid search) & `BAAI/bge-reranker-v2-m3`
- **Vector Store:** Local `Qdrant` with Reciprocal Rank Fusion (`Fusion.RRF`)
- **Generator LLM:** `Qwen/Qwen2.5-3B-Instruct` (FP16)
- **Backend & UI:** `FastAPI` with Server-Sent Events (`SSE`) streaming

## Benchmark Results

Evaluated on 50 queries (`33` in-scope across MAMATA, SUBHADRA, and Mission Shakti Loan + `17` out-of-scope refusal queries):

| Chunking Strategy | Hit@5 | MRR | English Hit@5 | Hindi/Odia Hit@5 | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `odisha_fixed` | 87.88% | 0.5652 | 85.00% | 92.31% | 2,837 ms |
| `odisha_heading` | 81.82% | 0.5540 | 95.00% | 61.54% | 1,999 ms |
| **`odisha_contextual`** | **84.85%** | **0.6424** | **85.00%** | **84.62%** | **2,370 ms** |

- **Winning Strategy:** `odisha_contextual` (Anthropic-style contextual retrieval) achieved the highest **MRR (`0.6424`)** and balanced cross-lingual accuracy.
- **Refusal Guardrail:** A cross-encoder threshold of **`0.68`** blocks **17/17 (100%)** out-of-scope queries while passing **32/33 (97%)** in-scope queries.

## Quickstart (Kaggle T4 GPU)

1. **Offline Indexing (`01_ingestion_and_evaluation.ipynb`):** Attach the 35 Odisha scheme PDFs and `data/golden_set.csv`, run all cells to build the Qdrant index, and export `qdrant_odisha` as a Kaggle Dataset.
2. **Live Chat App (`02_chat_demo_app.ipynb`):** Attach the exported Qdrant dataset, run all cells to copy the index into `/kaggle/working/`, and open the printed Cloudflare tunnel URL for the live SSE interface.
