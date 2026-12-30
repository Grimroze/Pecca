"""Step 2: Extract outgoing clause/note references and rank expanded hops."""

import re

from ingest import normalize_anchor_key, slice_anchor_text


# Outgoing cross-reference patterns inside body text.
REF_PATTERNS = [
    re.compile(r"(?i)\b(section\s+\d+(?:\.\d+)*)\b"),
    re.compile(r"(?i)\b(clause\s+\d+(?:\.\d+)*)\b"),
    re.compile(r"(?i)\b(article\s+(?:\d+|[IVXLCDM]+))\b"),
    re.compile(r"(?i)\b(note\s+\d{1,3})\b"),
    re.compile(r"(?i)\b(schedule\s+[A-Z0-9]+)\b"),
    re.compile(r"(?i)\b(appendix\s+[A-Z0-9]+)\b"),
    re.compile(r"(?i)\b(exhibit\s+[A-Z0-9]+)\b"),
]

HIGH_SIGNAL_CUES = [
    "notwithstanding",
    "subject to",
    "except as",
    "provided that",
    "excluding",
    "amended by",
    "superseded by",
    "override",
    "penalty",
    "fee",
    "liability",
]

MEDIUM_SIGNAL_CUES = [
    "as defined in",
    "in accordance with",
    "pursuant to",
    "refer to",
    "see ",
]

BOILERPLATE_TITLES = [
    "notices",
    "counterparts",
    "severability",
    "entire agreement",
    "table of contents",
    "governing law",
]

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "of", "to",
    "for", "and", "or", "by", "with", "can", "we", "this", "that", "what",
    "does", "do", "any", "as", "at", "be", "from", "it", "if",
}


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in STOPWORDS and len(w) > 1}


def extract_references(page_text: str) -> list[dict]:
    """Find outgoing references (e.g., 'except as set forth in Schedule B') with context."""
    refs: list[dict] = []
    seen_spans: set[tuple[int, int]] = set()

    for pattern in REF_PATTERNS:
        for match in pattern.finditer(page_text):
            span = (match.start(), match.end())
            if span in seen_spans:
                continue
            seen_spans.add(span)

            raw_label = match.group(1).strip()
            key = normalize_anchor_key(raw_label)

            # Grab surrounding text (~60 chars before & after) to detect legal cues.
            ctx_start = max(0, match.start() - 60)
            ctx_end = min(len(page_text), match.end() + 60)
            context_snippet = re.sub(r"\s+", " ", page_text[ctx_start:ctx_end]).strip()

            refs.append({
                "key": key,
                "label": raw_label,
                "context_snippet": context_snippet,
            })

    return refs


def compute_legal_signal(context_snippet: str, title: str, query: str = "") -> float:
    """Score override/exception cues ('subject to', 'notwithstanding') vs boilerplate."""
    ctx_lower = context_snippet.lower()
    title_lower = title.lower()
    query_lower = query.lower()

    # Penalize boilerplate sections unless the user explicitly asks about them.
    for bp in BOILERPLATE_TITLES:
        if bp in title_lower and bp not in query_lower:
            return 0.0

    for cue in HIGH_SIGNAL_CUES:
        if cue in ctx_lower:
            return 1.0

    for cue in MEDIUM_SIGNAL_CUES:
        if cue in ctx_lower:
            return 0.55

    return 0.25


def _query_match_score(query: str, anchor: dict) -> float:
    """Lightweight keyword overlap score between user query and anchor title + preview."""
    q_tokens = _tokenize(query)
    if not q_tokens:
        return 0.0

    target_text = f"{anchor.get('label', '')} {anchor.get('title', '')} {anchor.get('preview', '')}"
    t_tokens = _tokenize(target_text)
    if not t_tokens:
        return 0.0

    overlap = q_tokens & t_tokens
    return len(overlap) / len(q_tokens)


def score_candidate_ref(
    query: str,
    candidate_key: str,
    anchor: dict,
    parent_score: float,
    in_link_count: int,
    legal_signal: float,
) -> float:
    """Weighted score combining query match, parent score, consensus, and legal signal."""
    q_match = _query_match_score(query, anchor)
    # Normalize parent_score gently to [0, 1] range.
    p_norm = min(1.0, max(0.0, parent_score))
    consensus = min(1.0, in_link_count / 2.0)

    final_score = (
        0.45 * q_match
        + 0.25 * p_norm
        + 0.15 * consensus
        + 0.15 * legal_signal
    )
    return round(final_score, 4)


def expand_and_rank_hops(
    query: str,
    top_pages: list[dict],
    anchor_index: dict[str, dict],
    pages_by_num: dict[int, str],
    max_refs: int = 3,
    max_tokens: int = 1800,
) -> list[dict]:
    """Deduplicate, rank, and slice referenced sections within a global budget."""
    primary_page_nums = {p["page_num"] for p in top_pages}

    # Aggregate candidate refs across all top pages (deduplicating by anchor key).
    candidates: dict[str, dict] = {}
    for page in top_pages:
        p_num = page["page_num"]
        p_score = float(page.get("score", 0.5))
        p_text = page.get("text") or pages_by_num.get(p_num, "")

        for ref in extract_references(p_text):
            key = ref["key"]
            if key not in anchor_index:
                continue

            anchor = anchor_index[key]
            # Skip headings already present on any retrieved primary page.
            if anchor["start_page"] in primary_page_nums:
                continue

            sig = compute_legal_signal(ref["context_snippet"], anchor.get("title", ""), query)

            if key not in candidates:
                candidates[key] = {
                    "key": key,
                    "anchor": anchor,
                    "triggered_by_pages": [p_num],
                    "best_parent_score": p_score,
                    "best_legal_signal": sig,
                    "context_snippet": ref["context_snippet"],
                }
            else:
                entry = candidates[key]
                if p_num not in entry["triggered_by_pages"]:
                    entry["triggered_by_pages"].append(p_num)
                if p_score > entry["best_parent_score"]:
                    entry["best_parent_score"] = p_score
                if sig > entry["best_legal_signal"]:
                    entry["best_legal_signal"] = sig
                    entry["context_snippet"] = ref["context_snippet"]

    # Score every unique candidate.
    ranked: list[dict] = []
    for key, entry in candidates.items():
        score = score_candidate_ref(
            query=query,
            candidate_key=key,
            anchor=entry["anchor"],
            parent_score=entry["best_parent_score"],
            in_link_count=len(entry["triggered_by_pages"]),
            legal_signal=entry["best_legal_signal"],
        )
        ranked.append({
            **entry,
            "hop_score": score,
        })

    ranked.sort(key=lambda item: item["hop_score"], reverse=True)

    # Apply global budget (max_refs AND approximate token cap).
    selected: list[dict] = []
    used_tokens = 0
    for item in ranked:
        if len(selected) >= max_refs:
            break

        anchor = item["anchor"]
        content = slice_anchor_text(anchor, pages_by_num)
        approx_tokens = max(1, len(content) // 4)

        if used_tokens + approx_tokens > max_tokens and selected:
            break

        used_tokens += approx_tokens
        selected.append({
            "key": item["key"],
            "label": anchor["label"],
            "title": anchor["title"],
            "start_page": anchor["start_page"],
            "end_page": anchor["end_page"],
            "triggered_by_pages": item["triggered_by_pages"],
            "citation_context": item["context_snippet"],
            "legal_signal": item["best_legal_signal"],
            "hop_score": item["hop_score"],
            "approx_tokens": approx_tokens,
            "content": content,
        })

    return selected
