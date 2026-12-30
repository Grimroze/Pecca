"""Step 5: Deterministic Python verifier + PDF bounding-box highlighter."""

import ast
import operator
import re

import fitz  # PyMuPDF
from rapidfuzz import fuzz


# Safe arithmetic operators for formula verification (never use raw eval).
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace so minor PDF line-breaks don't break checks."""
    return re.sub(r"\s+", " ", text or "").strip().lower()


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right)))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_safe_eval(node.operand)))
    raise ValueError("Unsupported expression in formula.")


def verify_quote_exists(exact_quote: str, page_text: str, fuzzy_threshold: int = 88) -> dict:
    """Check exact/fuzzy substring match of the LLM quote against source page text."""
    norm_quote = _normalize_text(exact_quote)
    norm_page = _normalize_text(page_text)

    if not norm_quote:
        return {"passed": False, "match_type": "empty", "score": 0.0}

    if norm_quote in norm_page:
        return {"passed": True, "match_type": "exact", "score": 100.0}

    score = float(fuzz.partial_ratio(norm_quote, norm_page))
    return {
        "passed": score >= fuzzy_threshold,
        "match_type": "fuzzy" if score >= fuzzy_threshold else "missing",
        "score": round(score, 2),
    }


def _format_number_variants(value: float) -> set[str]:
    """Generate common textual forms of a number (e.g., 412, 412.0, 1,200)."""
    variants = {str(value)}
    if float(value).is_integer():
        int_val = int(value)
        variants.add(str(int_val))
        variants.add(f"{int_val:,}")
    else:
        variants.add(f"{value:,.2f}")
        variants.add(f"{value:.2f}")
        variants.add(f"{value:.1f}")
    return variants


def verify_number_and_unit(claim: dict, page_text: str) -> dict:
    """Check numeric presence, sign/parentheses, unit, and period if claim has a number."""
    value = claim.get("value")
    if value is None:
        return {"applicable": False, "passed": True, "issues": []}

    issues: list[str] = []
    quote = claim.get("exact_quote") or ""
    unit = (claim.get("unit") or "").strip()
    unit_quote = claim.get("unit_quote") or ""
    period = (claim.get("period") or "").strip()

    # 1. Check that the absolute numeric value appears in the exact quote.
    abs_val = abs(float(value))
    variants = _format_number_variants(abs_val)
    quote_norm = _normalize_text(quote)

    number_found = any(v.lower() in quote_norm for v in variants)
    if not number_found:
        issues.append(f"Number '{value}' not found in exact_quote.")

    # 2. Accounting sign check: (412) in parentheses means -412.
    if number_found and float(value) > 0:
        for v in variants:
            if f"({v.lower()})" in quote_norm:
                issues.append(f"Sign mismatch: '({v})' appears in parentheses (negative), got positive {value}.")
                break

    # 3. Optional unit check (in exact_quote, unit_quote, or full page text).
    if unit:
        unit_haystack = _normalize_text(f"{quote} {unit_quote} {page_text}")
        if unit.lower() not in unit_haystack:
            issues.append(f"Unit '{unit}' not found on page {claim.get('source_page')}.")

    # 4. Optional period check (in exact_quote or full page text).
    if period:
        period_haystack = _normalize_text(f"{quote} {page_text}")
        if period.lower() not in period_haystack:
            issues.append(f"Period '{period}' not found on page {claim.get('source_page')}.")

    return {
        "applicable": True,
        "passed": len(issues) == 0,
        "issues": issues,
    }


def verify_formula(formula: str | None, claimed_value: float | None) -> dict:
    """Safely evaluate arithmetic formula using AST and compare with claimed final value."""
    if not formula or claimed_value is None:
        return {"applicable": False, "passed": True, "computed": None, "issues": []}

    try:
        tree = ast.parse(formula.strip(), mode="eval")
        computed = _safe_eval(tree.body)
        passed = abs(computed - float(claimed_value)) < 1e-4
        issues = [] if passed else [
            f"Math mismatch: '{formula}' evaluates to {computed}, LLM claimed {claimed_value}."
        ]
        return {
            "applicable": True,
            "passed": passed,
            "computed": round(computed, 4),
            "issues": issues,
        }
    except Exception as exc:
        return {
            "applicable": True,
            "passed": False,
            "computed": None,
            "issues": [f"Could not evaluate formula '{formula}': {exc}"],
        }


def find_quote_bbox(pdf_path: str, page_num: int, exact_quote: str) -> list[list[float]]:
    """Locate bounding boxes [x0, y0, x1, y1] of the quote on the PDF page using PyMuPDF."""
    if not pdf_path or not exact_quote:
        return []

    doc = fitz.open(pdf_path)
    try:
        if page_num < 1 or page_num > len(doc):
            return []
        page = doc[page_num - 1]
        rects = page.search_for(exact_quote.strip())
        # Fallback: try searching the first 8 words if the quote spans weird spacing.
        if not rects:
            short_quote = " ".join(exact_quote.strip().split()[:8])
            if len(short_quote) >= 10:
                rects = page.search_for(short_quote)
        return [[round(r.x0, 2), round(r.y0, 2), round(r.x1, 2), round(r.y1, 2)] for r in rects]
    finally:
        doc.close()


def verify_all_claims(extracted: dict, pages_by_num: dict[int, str], pdf_path: str) -> dict:
    """Run all deterministic checks and return pass/fail report with failure reasons."""
    claims = extracted.get("claims", [])
    verified_claims: list[dict] = []
    reasons: list[str] = []

    if not claims:
        reasons.append("No verifiable claims were extracted.")

    for claim in claims:
        page_num = claim.get("source_page")
        page_text = pages_by_num.get(page_num, "")
        quote = claim.get("exact_quote", "")

        quote_res = verify_quote_exists(quote, page_text)
        num_res = verify_number_and_unit(claim, page_text)
        bboxes = find_quote_bbox(pdf_path, page_num, quote) if quote_res["passed"] else []

        claim_passed = quote_res["passed"] and num_res["passed"]
        claim_issues = list(num_res["issues"])
        if not quote_res["passed"]:
            claim_issues.append(
                f"Quote for '{claim.get('label')}' not found on page {page_num} (score={quote_res['score']})."
            )

        reasons.extend(claim_issues)
        verified_claims.append({
            **claim,
            "quote_check": quote_res,
            "numeric_check": num_res,
            "bboxes": bboxes,
            "passed": claim_passed,
            "issues": claim_issues,
        })

    formula_res = verify_formula(extracted.get("formula"), extracted.get("final_value"))
    reasons.extend(formula_res["issues"])

    all_passed = bool(claims) and all(c["passed"] for c in verified_claims) and formula_res["passed"]

    return {
        "all_passed": all_passed,
        "claims": verified_claims,
        "formula_check": formula_res,
        "reasons": reasons,
    }
