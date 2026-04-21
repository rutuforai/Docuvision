"""
table_extractor.py

Uses Camelot to extract tables from PDFs that have actual grid structure.
Falls back gracefully if Camelot or Ghostscript isn't available.

Note: Camelot needs Ghostscript installed on the system. On Windows this is
a bit annoying - see https://ghostscript.com/releases/gsdnld.html
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import List

from loguru import logger

from app.schemas import LineItem, ExtractedField


def extract_tables_with_camelot(pdf_bytes: bytes) -> List[LineItem]:
    """
    Tries lattice mode first (for PDFs with visible grid lines), then stream mode.
    Raises on failure so the caller can fall back to heuristic extraction.
    """
    import camelot  # type: ignore
    import warnings

    line_items: List[LineItem] = []

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tables = camelot.read_pdf(tmp_path, pages="all", flavor="lattice")
            if not tables:
                tables = camelot.read_pdf(tmp_path, pages="all", flavor="stream")

        for table in tables:
            df = table.df
            if df.empty or len(df) < 2:
                continue

            for _, row in df.iterrows():
                desc = str(row.iloc[0]).strip()
                amt = str(row.iloc[-1]).strip()

                if not desc or "description" in desc.lower() or "total" in desc.lower():
                    continue
                if not amt or not any(c.isdigit() for c in amt):
                    continue

                line_items.append(LineItem(
                    description=ExtractedField(value=desc, confidence=0.85),
                    quantity=ExtractedField(),
                    unit_price=ExtractedField(),
                    total=ExtractedField(value=amt, confidence=0.85),
                ))

        logger.info("Camelot extracted %d line items", len(line_items))
    except Exception as e:
        logger.warning("Camelot extraction failed: %s", e)
        raise
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return line_items
