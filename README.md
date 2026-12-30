# Pecca — Verifiable Document RAG with Cross-Reference Hop Expansion

Pecca is a lightweight, modular RAG backend built with **FastAPI**, **LangGraph**, and **PyMuPDF** for complex documents (legal contracts, MSAs, financial reports, policies) where missing a linked clause or misreading a number can lead to costly mistakes.

## Key Features

- **Structured Offline Ingestion (`ingest.py`)**: Extracts page text, renders page PNGs for visual retrieval, and builds a regex-based `anchor_index` mapping sections, clauses, notes, and schedules to exact page and character offsets.
- **Budgeted Cross-Reference Hop Expansion (`hops.py`)**: Detects outgoing citations (e.g., *"except as set forth in Schedule B"*, *"subject to Section 12.3"*), deduplicates across retrieved pages, scores candidates using query match + parent score + consensus + legal override signals, and slices only the relevant section within a global token cap.
- **Pluggable Retriever Interface (`retriever.py`)**: Ships with a fast local `BM25Retriever` behind `BaseRetriever` so visual multi-vector retrievers (e.g., ColQwen2) can be swapped in without modifying the orchestration graph.
- **LangGraph Orchestration (`graph.py`)**: 6-node stateful pipeline with conditional routing for hop expansion and verification outcomes.
- **Deterministic Python Verifier (`verifier.py`)**: Independently validates every extracted claim without relying on another LLM:
  - Exact / fuzzy quote-existence check (`rapidfuzz`)
  - Number, sign/parentheses, unit, and period checks
  - Safe AST-based arithmetic formula verification (no `eval()`)
  - Bounding-box coordinate lookup (`PyMuPDF`) for UI PDF highlighting
- **Actionable Decision Gate**: Outputs `VERIFIED`, `VERIFIED_WITH_LINKED_EXCEPTIONS`, or `HOLD_FOR_HUMAN_REVIEW` with exact failure reasons.

## Architecture Flow

```text
PDF Upload -> PyMuPDF (Text + PNGs) -> anchor_index (Section/Note/Schedule Map)

Query -> [1. Retrieve Pages]
            -> (refs found?) -> [2. Expand & Rank Hops (global budget)]
            -> [3. LLM Structured Claims]
            -> [4. Deterministic Python Verifier + BBox]
            -> [5. VERIFIED | VERIFIED_WITH_LINKED_EXCEPTIONS | HOLD_FOR_HUMAN_REVIEW]
```

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env   # Add GEMINI/OPENAI/GROQ API key (optional: demo mode works without a key)

# Optional: generate a 4-page sample legal MSA PDF
python create_sample_pdf.py

# Start FastAPI server
uvicorn main:app --reload
```

Open Swagger UI at `http://127.0.0.1:8000/docs` and test:
1. `POST /ingest` — upload `data/uploads/sample_msa.pdf` (with optional `doc_id=sample_msa`)
2. `POST /query` — ask: `"Can we terminate the contract early during Year 1 without paying a penalty?"`
3. `GET /documents` — list indexed documents
4. `GET /health` — liveness check

## Project Structure

```text
Pecca/
├── ingest.py              # PDF parsing, PNG rendering, anchor_index builder
├── hops.py                # Outgoing ref detection, weighted hop scorer, section slicer
├── retriever.py           # BaseRetriever interface + BM25Retriever
├── state.py               # Pydantic claim schemas + LangGraph RAGState
├── verifier.py            # Quote, numeric/unit, safe AST math, and BBox verification
├── graph.py               # LangGraph pipeline + conditional routing + LLM adapter
├── main.py                # FastAPI endpoints
└── create_sample_pdf.py   # Sample 4-page legal contract generator
```

## Roadmap

- Swap `BM25Retriever` with a ColQwen2 multi-vector visual page retriever for scanned/table-heavy PDFs.
- Add a lightweight React/Next.js PDF viewer rendering verified bounding-box highlights.
- Add an automated evaluation harness comparing vanilla chunk RAG vs Pecca on cross-referenced QA.
