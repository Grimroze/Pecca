"""Step 7: FastAPI endpoints (/health, /documents, /ingest, /query)."""

import re
import shutil
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from graph import build_graph
from ingest import ingest_document, load_indexed_document
from retriever import BM25Retriever

UPLOAD_DIR = Path("data/uploads")
INDEX_DIR = Path("data/indices")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
INDEX_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Pecca - Verifiable Document RAG",
    description="Citation-grounded RAG with cross-reference hop expansion and deterministic Python verification.",
    version="0.1.0",
)

# Shared retriever + compiled LangGraph pipeline.
retriever = BM25Retriever()
rag_graph = build_graph(retriever)


def _sanitize_doc_id(raw_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_\-]", "_", raw_id.strip()).strip("_")
    return cleaned or "document"


def _ensure_retriever_loaded(doc_id: str) -> dict:
    doc_data = load_indexed_document(doc_id, base_dir=str(INDEX_DIR))
    try:
        retriever.search(doc_id, "test", top_k=1)
    except KeyError:
        retriever.index(doc_id, doc_data["pages"])
    return doc_data


class QueryRequest(BaseModel):
    doc_id: str = Field(..., description="Document ID returned from /ingest")
    question: str = Field(..., min_length=3, description="User question about the document")
    top_k: int = Field(default=3, ge=1, le=10)
    max_hops: int = Field(default=3, ge=0, le=8)


@app.get("/health")
def health() -> dict:
    """GET /health - basic liveness check."""
    return {"status": "ok", "service": "pecca"}


@app.get("/documents")
def list_documents() -> dict:
    """GET /documents - list all ingested document IDs."""
    doc_ids = sorted([p.name for p in INDEX_DIR.iterdir() if p.is_dir() and (p / "meta.json").exists()])
    return {"documents": doc_ids}


@app.post("/ingest")
async def ingest(
    file: UploadFile = File(...),
    doc_id: str | None = Form(default=None),
) -> dict:
    """POST /ingest - upload a PDF and run offline indexing."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    final_doc_id = _sanitize_doc_id(doc_id or Path(file.filename).stem)
    pdf_path = UPLOAD_DIR / f"{final_doc_id}.pdf"

    with pdf_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    summary = ingest_document(str(pdf_path), doc_id=final_doc_id, base_dir=str(INDEX_DIR))
    doc_data = load_indexed_document(final_doc_id, base_dir=str(INDEX_DIR))
    retriever.index(final_doc_id, doc_data["pages"])

    return {
        **summary,
        "anchor_keys_sample": list(doc_data["anchor_index"].keys())[:15],
    }


@app.post("/query")
def query(req: QueryRequest) -> dict:
    """POST /query - run the LangGraph verify pipeline and return structured JSON."""
    try:
        doc_data = _ensure_retriever_loaded(req.doc_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    result = rag_graph.invoke({
        "doc_id": req.doc_id,
        "pdf_path": doc_data["meta"]["pdf_path"],
        "query": req.question,
        "top_k": req.top_k,
        "max_hops": req.max_hops,
        "pages_by_num": doc_data["pages_by_num"],
        "anchor_index": doc_data["anchor_index"],
    })

    extracted = result.get("extracted", {})
    verification = result.get("verification", {})

    return {
        "doc_id": req.doc_id,
        "question": req.question,
        "status": result.get("status"),
        "reasons": result.get("reasons", []),
        "answer": extracted.get("answer"),
        "formula": extracted.get("formula"),
        "final_value": extracted.get("final_value"),
        "formula_check": verification.get("formula_check"),
        "primary_pages": [
            {"page_num": p["page_num"], "score": p["score"]}
            for p in result.get("top_pages", [])
        ],
        "expanded_refs": [
            {
                "label": r["label"],
                "title": r["title"],
                "start_page": r["start_page"],
                "triggered_by_pages": r["triggered_by_pages"],
                "hop_score": r["hop_score"],
                "legal_signal": r["legal_signal"],
                "citation_context": r["citation_context"],
            }
            for r in result.get("expanded_refs", [])
        ],
        "verified_claims": verification.get("claims", []),
    }
