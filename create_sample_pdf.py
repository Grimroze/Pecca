"""Helper script to generate a realistic 4-page sample legal MSA PDF for local testing."""

from pathlib import Path

import fitz  # PyMuPDF


PAGES_CONTENT = [
    (
        "MASTER SERVICES AGREEMENT (MSA)\n"
        "Agreement ID: ACME-2025-001 | Effective Date: January 1, 2025\n\n"
        "Section 1.1 Definitions\n"
        "\"Services\" means the cloud analytics services described in the applicable Order Form. "
        "\"Agreement\" means this Master Services Agreement together with all Schedules and Exhibits.\n\n"
        "Section 1.2 Term\n"
        "The initial term of this Agreement is 24 months starting from the Effective Date."
    ),
    (
        "Section 8.1 Termination for Convenience\n"
        "Either party may terminate this Agreement without cause upon 30 days prior written notice "
        "pursuant to Section 18, except as set forth in Schedule B and subject to Section 12.3.\n\n"
        "Section 8.2 Termination for Cause\n"
        "Either party may terminate immediately if a material breach remains uncured for 15 days."
    ),
    (
        "Section 12.3 Limitation of Liability\n"
        "Notwithstanding anything to the contrary in this Agreement, each party's aggregate liability "
        "shall not exceed USD 250000 in any 12 month period, excluding early exit fees owed under Schedule B.\n\n"
        "Section 18 Notices\n"
        "All legal notices must be sent by registered mail to the corporate headquarters address."
    ),
    (
        "Schedule B Early Termination Fees\n"
        "If Customer terminates this Agreement for convenience under Section 8.1 during Year 1, "
        "Customer shall pay an early termination penalty equal to 15% of the remaining annual contract value.\n"
        "For termination during Year 2, no early termination fee applies."
    ),
]


def build_sample_pdf(output_path: str = "data/uploads/sample_msa.pdf") -> str:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = fitz.open()
    for text in PAGES_CONTENT:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 60, 545, 760), text, fontsize=11, lineheight=1.4)

    doc.save(str(out))
    doc.close()
    return str(out)


if __name__ == "__main__":
    path = build_sample_pdf()
    print(f"Sample legal MSA PDF created at: {path}")
