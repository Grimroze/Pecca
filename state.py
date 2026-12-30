"""Step 4: Shared LangGraph state & structured claim schemas."""

from typing import TypedDict

from pydantic import BaseModel, Field


class Claim(BaseModel):
    """Single verifiable claim produced by the LLM."""

    label: str = Field(..., description="Short name for the claim, e.g., 'early_exit_fee'")
    statement: str = Field(..., description="Plain-English claim statement")
    source_page: int = Field(..., description="1-indexed page number where the quote appears")
    exact_quote: str = Field(..., description="Verbatim snippet copied from the source page")
    value: float | None = Field(default=None, description="Numeric value if claim contains a number")
    unit: str | None = Field(default=None, description="Unit/currency, e.g., '%', 'Cr', 'USD', 'days'")
    period: str | None = Field(default=None, description="Time period if relevant, e.g., 'Year 1', 'FY2025'")
    unit_quote: str | None = Field(default=None, description="Snippet confirming the unit/currency if separate")


class ExtractedAnswer(BaseModel):
    """Structured LLM output containing answer, atomic claims, and optional formula."""

    answer: str = Field(..., description="Direct answer grounded strictly in provided context")
    claims: list[Claim] = Field(default_factory=list, description="Atomic verifiable claims")
    formula: str | None = Field(default=None, description="Optional arithmetic formula like '412 + 65'")
    final_value: float | None = Field(default=None, description="Expected numeric result of formula")


class RAGState(TypedDict, total=False):
    """Shared state dictionary passed across all LangGraph nodes."""

    doc_id: str
    pdf_path: str
    query: str
    top_k: int
    max_hops: int

    # Loaded document data
    pages_by_num: dict[int, str]
    anchor_index: dict[str, dict]

    # Stage 1 & Stage 2 outputs
    top_pages: list[dict]
    has_outgoing_refs: bool
    expanded_refs: list[dict]
    context_text: str

    # Stage 3 outputs
    extracted: dict
    verification: dict
    status: str
    reasons: list[str]
