"""Step 1: Parse PDF pages, render images, and build the anchor_index."""

import json
import re
from pathlib import Path

import fitz  # PyMuPDF


# Heading patterns that mark the start of a section, clause, note, or schedule.
# Group 1 = label (e.g., "Section 8.1"), Group 2 = optional title on the same line.
ANCHOR_PATTERNS = [
    re.compile(r"(?im)^[ \t]*(section\s+\d+(?:\.\d+)*)[ \t]*[:.\-\u2013\u2014]?[ \t]*([^\n]{0,80})$"),
    re.compile(r"(?im)^[ \t]*(clause\s+\d+(?:\.\d+)*)[ \t]*[:.\-\u2013\u2014]?[ \t]*([^\n]{0,80})$"),
    re.compile(r"(?im)^[ \t]*(article\s+(?:\d+|[IVXLCDM]+))[ \t]*[:.\-\u2013\u2014]?[ \t]*([^\n]{0,80})$"),
    re.compile(r"(?im)^[ \t]*(note\s+\d{1,3})[ \t]*[:.\-\u2013\u2014]?[ \t]*([^\n]{0,80})$"),
    re.compile(r"(?im)^[ \t]*(schedule\s+[A-Z0-9]+)[ \t]*[:.\-\u2013\u2014]?[ \t]*([^\n]{0,80})$"),
    re.compile(r"(?im)^[ \t]*(appendix\s+[A-Z0-9]+)[ \t]*[:.\-\u2013\u2014]?[ \t]*([^\n]{0,80})$"),
    re.compile(r"(?im)^[ \t]*(exhibit\s+[A-Z0-9]+)[ \t]*[:.\-\u2013\u2014]?[ \t]*([^\n]{0,80})$"),
]


def extract_pages_text(pdf_path: str) -> list[dict]:
    """Extract raw text per page using PyMuPDF (1-indexed page numbers)."""
    doc = fitz.open(pdf_path)
    pages: list[dict] = []
    try:
        for idx, page in enumerate(doc, start=1):
            pages.append({
                "page_num": idx,
                "text": page.get_text("text") or "",
            })
    finally:
        doc.close()
    return pages


def render_page_images(pdf_path: str, output_dir: str, dpi: int = 150) -> list[str]:
    """Render each PDF page to a PNG image for future visual retrieval."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    image_paths: list[str] = []
    try:
        for idx, page in enumerate(doc, start=1):
            pix = page.get_pixmap(dpi=dpi)
            img_file = out_path / f"page_{idx}.png"
            pix.save(str(img_file))
            image_paths.append(str(img_file))
    finally:
        doc.close()
    return image_paths


def normalize_anchor_key(raw_label: str) -> str:
    """Normalize labels like 'Note 19.' or 'Section  4.2' into 'note_19' / 'section_4.2'."""
    cleaned = raw_label.strip().lower()
    cleaned = re.sub(r"[:.\-\u2013\u2014]+$", "", cleaned)
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned


def build_anchor_index(pages: list[dict]) -> dict[str, dict]:
    """Scan page text with regex to map headings/clauses to page & char offsets."""
    found: list[dict] = []

    for page in pages:
        page_num = page["page_num"]
        text = page["text"]
        seen_starts: set[int] = set()

        for pattern in ANCHOR_PATTERNS:
            for match in pattern.finditer(text):
                start_char = match.start()
                if start_char in seen_starts:
                    continue

                raw_label = match.group(1).strip()
                title = (match.group(2) or "").strip()

                # Skip obvious Table of Contents lines like "Section 1.1 .... 4"
                if "...." in title or ". . ." in title:
                    continue

                seen_starts.add(start_char)
                found.append({
                    "key": normalize_anchor_key(raw_label),
                    "label": raw_label,
                    "title": title,
                    "start_page": page_num,
                    "start_char": start_char,
                    "heading_end_char": match.end(),
                })

    found.sort(key=lambda item: (item["start_page"], item["start_char"]))

    page_lengths = {p["page_num"]: len(p["text"]) for p in pages}
    pages_by_num = {p["page_num"]: p["text"] for p in pages}

    anchors: dict[str, dict] = {}
    for i, item in enumerate(found):
        key = item["key"]
        if key in anchors:
            continue

        if i + 1 < len(found):
            next_item = found[i + 1]
            end_page = next_item["start_page"]
            end_char = next_item["start_char"]
        else:
            last_page = item["start_page"]
            end_page = last_page
            end_char = page_lengths[last_page]

        page_text = pages_by_num[item["start_page"]]
        snippet_start = item["heading_end_char"]
        preview = re.sub(r"\s+", " ", page_text[snippet_start : snippet_start + 220].strip())

        anchors[key] = {
            "label": item["label"],
            "title": item["title"],
            "start_page": item["start_page"],
            "end_page": end_page,
            "start_char": item["start_char"],
            "end_char": end_char,
            "preview": preview,
        }

    return anchors


def slice_anchor_text(anchor: dict, pages_by_num: dict[int, str], max_chars: int = 2500) -> str:
    """Slice just the text belonging to one anchor (works across multiple pages)."""
    start_page = anchor["start_page"]
    end_page = anchor["end_page"]
    start_char = anchor["start_char"]
    end_char = anchor["end_char"]

    if start_page == end_page:
        text = pages_by_num.get(start_page, "")
        return text[start_char:end_char].strip()[:max_chars]

    parts: list[str] = []
    for p_num in range(start_page, end_page + 1):
        p_text = pages_by_num.get(p_num, "")
        if p_num == start_page:
            parts.append(p_text[start_char:])
        elif p_num == end_page:
            parts.append(p_text[:end_char])
        else:
            parts.append(p_text)

    return "\n".join(parts).strip()[:max_chars]


def load_indexed_document(doc_id: str, base_dir: str = "data/indices") -> dict:
    """Load persisted metadata, pages, and anchor_index for a document."""
    doc_dir = Path(base_dir) / doc_id
    if not doc_dir.exists():
        raise FileNotFoundError(f"Document '{doc_id}' is not indexed.")

    meta = json.loads((doc_dir / "meta.json").read_text(encoding="utf-8"))
    pages = json.loads((doc_dir / "pages.json").read_text(encoding="utf-8"))
    anchor_index = json.loads((doc_dir / "anchor_index.json").read_text(encoding="utf-8"))

    return {
        "meta": meta,
        "pages": pages,
        "pages_by_num": {p["page_num"]: p["text"] for p in pages},
        "anchor_index": anchor_index,
    }


def ingest_document(pdf_path: str, doc_id: str, base_dir: str = "data/indices") -> dict:
    """Run full offline ingestion and persist parsed data + anchor_index."""
    doc_dir = Path(base_dir) / doc_id
    doc_dir.mkdir(parents=True, exist_ok=True)

    pages = extract_pages_text(pdf_path)
    image_paths = render_page_images(pdf_path, str(doc_dir / "pages"))
    anchor_index = build_anchor_index(pages)

    meta = {
        "doc_id": doc_id,
        "pdf_path": str(Path(pdf_path).resolve()),
        "total_pages": len(pages),
        "images_rendered": len(image_paths),
        "anchors_found": len(anchor_index),
        "index_dir": str(doc_dir.resolve()),
    }

    (doc_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (doc_dir / "pages.json").write_text(
        json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (doc_dir / "anchor_index.json").write_text(
        json.dumps(anchor_index, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return meta
