"""
Generates a clean, deterministic 3-page SEC 10-K style PDF (evals/sample_10k_filing.pdf)
with selectable text and vector-drawn financial tables verified against pdfplumber.
"""

from pathlib import Path
from typing import List


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _text_block(lines: List[str], start_x: int = 50, start_y: int = 750, leading: int = 16, size: int = 11) -> str:
    ops = [f"BT /F1 {size} Tf {start_x} {start_y} Td {leading} TL"]
    for idx, line in enumerate(lines):
        if idx == 0:
            ops.append(f"({_esc(line)}) Tj")
        else:
            ops.append(f"T* ({_esc(line)}) Tj")
    ops.append("ET")
    return "\n".join(ops)


def _table_ops(rows: List[List[str]], x0: int = 50, y_top: int = 620, col_widths: List[int] = None, row_h: int = 24) -> str:
    if col_widths is None:
        col_widths = [180, 100, 100, 110]
    total_w = sum(col_widths)
    total_h = row_h * len(rows)
    ops = ["0.5 w"]

    # Grid lines
    for r in range(len(rows) + 1):
        y = y_top - r * row_h
        ops.append(f"{x0} {y} m {x0 + total_w} {y} l S")

    cx = x0
    for w in col_widths:
        ops.append(f"{cx} {y_top} m {cx} {y_top - total_h} l S")
        cx += w
    ops.append(f"{x0 + total_w} {y_top} m {x0 + total_w} {y_top - total_h} l S")

    # Cell text
    for r_idx, row in enumerate(rows):
        cx = x0 + 6
        cy = y_top - r_idx * row_h - 16
        for c_idx, cell in enumerate(row):
            ops.append(f"BT /F1 10 Tf {cx} {cy} Td ({_esc(cell)}) Tj ET")
            cx += col_widths[c_idx]

    return "\n".join(ops)


def build_pdf(output_path: Path) -> None:
    page1_stream = "\n".join([
        _text_block([
            "APEX CLOUD SYSTEMS INC. - FORM 10-K (FISCAL YEAR 2025)",
            "Item 1. Business Overview & Executive Summary",
            "Apex Cloud Systems Inc. is headquartered in Austin, Texas and provides enterprise GPU clusters,",
            "managed vector databases, and AI orchestration infrastructure across North America and Europe.",
            "Consolidated FY2025 revenue reached $842.0 million, increasing from $680.0 million in FY2024.",
            "Cash and short-term marketable securities totaled $215.4 million at December 31, 2025.",
            "Total long-term debt stood at $140.0 million, while consolidated R&D spending totaled $118.0 million.",
            "Total full-time headcount reached 2,450 employees at year-end, up from 2,100 in FY2024.",
        ], start_y=750),
    ])

    page2_stream = "\n".join([
        _text_block([
            "Item 7. Management Discussion of Segment Financial Performance (FY2024 vs FY2025)",
            "The table below summarizes revenue (in $ millions) and FY2025 operating margin by segment.",
        ], start_y=750),
        _table_ops(
            [
                ["Business Segment", "FY24 Rev ($M)", "FY25 Rev ($M)", "FY25 Op Margin"],
                ["Cloud Compute & GPU", "310.0", "448.0", "28.5%"],
                ["Managed Data Platform", "220.0", "264.0", "34.0%"],
                ["Professional Services", "150.0", "130.0", "11.2%"],
            ],
            y_top=685,
        ),
        _text_block([
            "Consolidated operating expenses in FY2025 were $495.0 million versus $425.0 million in FY2024.",
            "International revenue accounted for 32.0% of FY2025 consolidated revenue ($269.44 million).",
            "Capital expenditures rose to $96.0 million in FY2025, compared to $72.0 million in FY2024.",
        ], start_y=540),
    ])

    page3_stream = "\n".join([
        _text_block([
            "Item 8. Corporate Ownership, Acquisitions & Reliability Operations",
            "Apex Cloud Systems Inc. owns Helios Compute LLC (incorporated in Delaware).",
            "Apex Cloud Systems Inc. acquired VectorMesh Analytics Ltd. in March 2025 for $62.5 million in cash.",
            "Apex Cloud Systems Inc. partnered with Borealis Grid Corp for renewable power procurement.",
            "Helios Compute LLC handles North American colocation capacity and wholesale power contracts.",
            "Managed Data Platform maintains a 99.99% uptime SLA across three availability zones.",
            "Migrating the metadata index to NVMe-backed storage nodes cut P99 query latency from 142 ms to 38 ms.",
            "Annual SOC 2 Type II and ISO 27001 compliance audits completed with zero critical findings.",
        ], start_y=750),
    ])

    page_streams = [page1_stream, page2_stream, page3_stream]
    objects: List[str] = []

    # 1: Catalog, 2: Pages, 3: Font
    page_ids = [4 + i * 2 for i in range(len(page_streams))]
    objects.append("1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"2 0 obj << /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >> endobj")
    objects.append("3 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj")

    for i, stream_data in enumerate(page_streams):
        p_id = 4 + i * 2
        c_id = p_id + 1
        stream_bytes = stream_data.encode("latin-1")
        objects.append(
            f"{p_id} 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {c_id} 0 R >> endobj"
        )
        objects.append(
            f"{c_id} 0 obj << /Length {len(stream_bytes)} >> stream\n{stream_data}\nendstream endobj"
        )

    pdf_parts = ["%PDF-1.4\n"]
    offsets = [0]
    for obj in objects:
        offsets.append(sum(len(p.encode("latin-1")) for p in pdf_parts))
        pdf_parts.append(obj + "\n")

    xref_pos = sum(len(p.encode("latin-1")) for p in pdf_parts)
    pdf_parts.append(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf_parts.append(f"{off:010d} 00000 n \n")
    pdf_parts.append(f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n")

    output_path.write_bytes("".join(pdf_parts).encode("latin-1"))


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "sample_10k_filing.pdf"
    build_pdf(out)
    print(f"Generated {out} ({out.stat().st_size} bytes)")
