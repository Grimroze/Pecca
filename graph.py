"""Step 6: LangGraph pipeline with conditional routing."""

import json
import os
import re

from dotenv import load_dotenv
from langgraph.graph import END, StateGraph

from hops import expand_and_rank_hops, extract_references
from retriever import BaseRetriever
from state import ExtractedAnswer, RAGState
from verifier import verify_all_claims

load_dotenv()


def _format_context(top_pages: list[dict], expanded_refs: list[dict]) -> str:
    """Assemble retrieved primary pages and linked sections with explicit provenance."""
    parts: list[str] = []

    for page in top_pages:
        parts.append(
            f"[PRIMARY PAGE {page['page_num']} | score={page.get('score', 0)}]\n"
            f"{page.get('text', '').strip()}"
        )

    for ref in expanded_refs:
        parents = ", ".join(str(p) for p in ref["triggered_by_pages"])
        parts.append(
            f"[LINKED SECTION: {ref['label']} {ref['title']} | "
            f"page={ref['start_page']} | hop_score={ref['hop_score']} | "
            f"referenced_by_page={parents} | cue=\"{ref['citation_context']}\"]\n"
            f"{ref['content']}"
        )

    return "\n\n---\n\n".join(parts)


def _call_llm_structured(query: str, context_text: str) -> dict:
    """Call configured LLM provider to produce strict ExtractedAnswer JSON."""
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    api_key = os.getenv("LLM_API_KEY", "").strip()

    system_prompt = (
        "You are a strict document verification assistant. "
        "Answer the question ONLY using the provided context. "
        "For every important fact, include an atomic claim with its exact 1-indexed source_page "
        "and a verbatim exact_quote copied word-for-word from the text. "
        "If the context contains linked sections/exceptions/schedules that modify the answer, "
        "include claims from BOTH the primary section and the linked exception."
    )
    user_prompt = f"QUESTION:\n{query}\n\nCONTEXT:\n{context_text}"

    # Fallback demo extractor if no API key is configured yet.
    if provider != "ollama" and (not api_key or api_key == "your_api_key_here"):
        return _demo_fallback_extract(query, context_text)

    if provider == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=os.getenv("LLM_MODEL", "gemini-3.5-flash-lite"),
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=ExtractedAnswer,
            ),
        )
        parsed = ExtractedAnswer.model_validate_json(response.text)
        return parsed.model_dump()

    if provider in {"openai", "groq", "ollama"}:
        from openai import OpenAI

        kwargs = {"api_key": api_key or "ollama"}
        if provider == "groq":
            kwargs["base_url"] = "https://api.groq.com/openai/v1"
        elif provider == "ollama":
            kwargs["base_url"] = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        client = OpenAI(**kwargs)
        default_models = {
            "openai": "gpt-4o-mini",
            "groq": "llama-3.3-70b-versatile",
            "ollama": "qwen2.5-coder:7b",
        }
        model = os.getenv("LLM_MODEL", default_models[provider])

        schema_hint = json.dumps(ExtractedAnswer.model_json_schema())
        resp = client.chat.completions.create(
            model=model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": f"{system_prompt}\nReturn JSON matching schema: {schema_hint}"},
                {"role": "user", "content": user_prompt},
            ],
        )
        parsed = ExtractedAnswer.model_validate_json(resp.choices[0].message.content)
        return parsed.model_dump()

    raise ValueError(f"Unsupported LLM_PROVIDER: '{provider}'. Use 'gemini', 'openai', 'groq', or 'ollama'.")


def _demo_fallback_extract(query: str, context_text: str) -> dict:
    """Offline fallback when LLM_API_KEY is not set (extracts top matching lines as quotes)."""
    q_words = set(re.findall(r"[a-z0-9]{3,}", query.lower()))
    sections = context_text.split("\n\n---\n\n")
    claims: list[dict] = []

    for sec in sections:
        page_match = re.search(r"PAGE\s+(\d+)|page=(\d+)", sec)
        if not page_match:
            continue
        page_num = int(page_match.group(1) or page_match.group(2))
        lines = [ln.strip() for ln in sec.splitlines()[1:] if len(ln.strip()) > 20]
        if not lines:
            continue

        best_line = max(
            lines,
            key=lambda ln: len(q_words & set(re.findall(r"[a-z0-9]{3,}", ln.lower()))),
        )
        num_match = re.search(r"\b(\d+(?:\.\d+)?)\s*(%|days?|months?|years?|Cr|USD|INR)?\b", best_line, re.I)
        value = float(num_match.group(1)) if num_match else None
        unit = num_match.group(2) if (num_match and num_match.group(2)) else None

        claims.append({
            "label": f"page_{page_num}_evidence",
            "statement": best_line,
            "source_page": page_num,
            "exact_quote": best_line[:180],
            "value": value,
            "unit": unit,
            "period": None,
            "unit_quote": None,
        })

    answer = (
        "[DEMO MODE - no LLM_API_KEY set] Relevant evidence extracted directly from "
        f"{len(claims)} retrieved/linked section(s). Set LLM_API_KEY in .env for full synthesis."
    )
    return ExtractedAnswer(answer=answer, claims=claims[:3]).model_dump()


def build_graph(retriever: BaseRetriever):
    """Compile and return the LangGraph app bound to a pluggable retriever."""

    def retrieve_pages_node(state: RAGState) -> dict:
        top_pages = retriever.search(
            doc_id=state["doc_id"],
            query=state["query"],
            top_k=state.get("top_k", 3),
        )
        has_refs = any(extract_references(p.get("text", "")) for p in top_pages)
        return {
            "top_pages": top_pages,
            "has_outgoing_refs": has_refs,
            "expanded_refs": [],
        }

    def should_expand_hops(state: RAGState) -> str:
        if state.get("has_outgoing_refs") and state.get("max_hops", 3) > 0:
            return "expand_hops"
        return "extract_claims"

    def expand_hops_node(state: RAGState) -> dict:
        expanded = expand_and_rank_hops(
            query=state["query"],
            top_pages=state["top_pages"],
            anchor_index=state["anchor_index"],
            pages_by_num=state["pages_by_num"],
            max_refs=state.get("max_hops", 3),
        )
        return {"expanded_refs": expanded}

    def extract_claims_node(state: RAGState) -> dict:
        context_text = _format_context(
            top_pages=state.get("top_pages", []),
            expanded_refs=state.get("expanded_refs", []),
        )
        extracted = _call_llm_structured(state["query"], context_text)
        return {
            "context_text": context_text,
            "extracted": extracted,
        }

    def verify_claims_node(state: RAGState) -> dict:
        verification = verify_all_claims(
            extracted=state["extracted"],
            pages_by_num=state["pages_by_num"],
            pdf_path=state["pdf_path"],
        )
        return {"verification": verification}

    def route_after_verification(state: RAGState) -> str:
        if state["verification"].get("all_passed"):
            return "finalize_verified"
        return "finalize_flagged"

    def finalize_verified_node(state: RAGState) -> dict:
        # Also flag for human review if a high-signal legal exception (like 'notwithstanding') was expanded.
        override_refs = [r for r in state.get("expanded_refs", []) if r.get("legal_signal", 0) >= 1.0]
        if override_refs:
            labels = ", ".join(r["label"] for r in override_refs)
            return {
                "status": "VERIFIED_WITH_LINKED_EXCEPTIONS",
                "reasons": [f"Cross-referenced override/exception clause(s) included: {labels}"],
            }
        return {"status": "VERIFIED", "reasons": []}

    def finalize_flagged_node(state: RAGState) -> dict:
        return {
            "status": "HOLD_FOR_HUMAN_REVIEW",
            "reasons": state["verification"].get("reasons", ["Verification failed."]),
        }

    builder = StateGraph(RAGState)
    builder.add_node("retrieve_pages", retrieve_pages_node)
    builder.add_node("expand_hops", expand_hops_node)
    builder.add_node("extract_claims", extract_claims_node)
    builder.add_node("verify_claims", verify_claims_node)
    builder.add_node("finalize_verified", finalize_verified_node)
    builder.add_node("finalize_flagged", finalize_flagged_node)

    builder.set_entry_point("retrieve_pages")
    builder.add_conditional_edges(
        "retrieve_pages",
        should_expand_hops,
        {"expand_hops": "expand_hops", "extract_claims": "extract_claims"},
    )
    builder.add_edge("expand_hops", "extract_claims")
    builder.add_edge("extract_claims", "verify_claims")
    builder.add_conditional_edges(
        "verify_claims",
        route_after_verification,
        {"finalize_verified": "finalize_verified", "finalize_flagged": "finalize_flagged"},
    )
    builder.add_edge("finalize_verified", END)
    builder.add_edge("finalize_flagged", END)

    return builder.compile()
