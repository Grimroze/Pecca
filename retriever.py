"""Step 3: Pluggable page retriever (MVP: BM25, upgradeable to visual ColQwen2)."""

import re
from abc import ABC, abstractmethod

from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BaseRetriever(ABC):
    """Common interface so we can swap BM25 <-> ColQwen2 without touching graph.py."""

    @abstractmethod
    def index(self, doc_id: str, pages: list[dict], image_paths: list[str] | None = None) -> None:
        pass

    @abstractmethod
    def search(self, doc_id: str, query: str, top_k: int = 3) -> list[dict]:
        pass


class BM25Retriever(BaseRetriever):
    """Fast local CPU retriever for MVP wiring and testing."""

    def __init__(self) -> None:
        self._indices: dict[str, tuple[BM25Okapi, list[dict]]] = {}

    def index(self, doc_id: str, pages: list[dict], image_paths: list[str] | None = None) -> None:
        corpus = [_tokenize(p.get("text", "")) for p in pages]
        bm25 = BM25Okapi(corpus)
        self._indices[doc_id] = (bm25, pages)

    def search(self, doc_id: str, query: str, top_k: int = 3) -> list[dict]:
        if doc_id not in self._indices:
            raise KeyError(f"Document '{doc_id}' is not loaded in BM25Retriever.")

        bm25, pages = self._indices[doc_id]
        query_tokens = _tokenize(query)
        raw_scores = bm25.get_scores(query_tokens)

        max_score = float(max(raw_scores)) if len(raw_scores) > 0 else 0.0
        scored = []
        for page, score in zip(pages, raw_scores):
            norm_score = (float(score) / max_score) if max_score > 0 else 0.0
            scored.append({
                "page_num": page["page_num"],
                "text": page["text"],
                "raw_score": round(float(score), 4),
                "score": round(norm_score, 4),
            })

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]
