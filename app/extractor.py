"""
extractor.py

Takes layout tokens from layout.py and tries to pull out the fields we care about.
Two passes: first a key-value scan over the layout tokens, then a regex sweep over
the full text for anything we missed. spaCy as a last resort for vendor/date.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from app.layout import LayoutResult, LayoutToken
from app.schemas import (
    DocumentType,
    ExtractedField,
    ExtractionResult,
    LineItem,
)

logger = logging.getLogger(__name__)

_nlp: Optional[Any] = None


def _get_nlp() -> Optional[Any]:
    global _nlp
    if _nlp is None:
        try:
            import spacy  # type: ignore
            _nlp = spacy.load("en_core_web_sm")
        except Exception as exc:
            logger.warning("spaCy not available (%s), NER fallback disabled", exc)
    return _nlp


# currency amounts - handles $1,234.56 / 1234 / 1.234,56 etc
_AMOUNT_RE = re.compile(
    r"[\$€£¥₹]?\s*\d{1,3}(?:[,\s]\d{3})*(?:[.,]\d{1,2})?|\d+(?:\.\d{1,2})?",
    re.IGNORECASE,
)

_DATE_RE = re.compile(
    r"""
    (?:
        (?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|
           Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|
           Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|
           Nov(?:ember)?|Dec(?:ember)?)
        [\s,.-]+\d{1,2}[\s,.-]+\d{2,4}
    )
    |(?:\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4})
    |(?:\d{4}[/.\-]\d{1,2}[/.\-]\d{1,2})
    """,
    re.IGNORECASE | re.VERBOSE,
)

_INVOICE_NUM_RE = re.compile(
    r"(?:INV|PO|REF|ORD|ORDER|INVOICE)[\s#\-]*([A-Z0-9\-/]+)",
    re.IGNORECASE,
)

# key alias maps - lowercase, no trailing colon
_VENDOR_KEYS = {"vendor", "company", "from", "billed by", "seller", "supplier", "issued by", "bill from"}
_DATE_KEYS = {"date", "invoice date", "issued", "issue date", "dated", "document date"}
_DUE_DATE_KEYS = {"due date", "due", "payment due", "pay by", "due by"}
_TOTAL_KEYS = {"total", "grand total", "amount due", "balance due", "total amount", "net amount", "amount payable"}
_SUBTOTAL_KEYS = {"subtotal", "sub total", "sub-total", "net"}
_TAX_KEYS = {"tax", "vat", "gst", "hst", "sales tax", "tax amount"}
_INVOICE_NUM_KEYS = {"invoice #", "invoice no", "invoice number", "inv #", "reference", "ref #", "po number", "order number"}
_CURRENCY_KEYS = {"currency"}


def _norm_key(text: str) -> str:
    return text.lower().strip().rstrip(":").strip()


def _nearby_value(tokens: List[LayoutToken], key_idx: int, max_dist: int = 10) -> Optional[LayoutToken]:
    """find the nearest value token on the same line as the key"""
    key = tokens[key_idx]
    key_y = (key.bbox[1] + key.bbox[3]) / 2

    for j in range(key_idx + 1, min(key_idx + max_dist + 1, len(tokens))):
        cand = tokens[j]
        cand_y = (cand.bbox[1] + cand.bbox[3]) / 2
        if abs(cand_y - key_y) < 0.03:
            return cand
    return None


_DOC_TYPE_SIGNALS: Dict[DocumentType, List[str]] = {
    DocumentType.INVOICE: ["invoice", "inv", "bill"],
    DocumentType.RECEIPT: ["receipt", "thank you for your purchase"],
    DocumentType.PURCHASE_ORDER: ["purchase order", "p.o.", "po #"],
    DocumentType.CONTRACT: ["agreement", "contract", "terms and conditions"],
}


def detect_document_type(full_text: str) -> DocumentType:
    text_lower = full_text.lower()
    for doc_type, signals in _DOC_TYPE_SIGNALS.items():
        if any(sig in text_lower for sig in signals):
            return doc_type
    return DocumentType.UNKNOWN


def _first_amount(text: str) -> Optional[str]:
    m = _AMOUNT_RE.search(text)
    return m.group(0).strip() if m else None


def _first_date(text: str) -> Optional[str]:
    m = _DATE_RE.search(text)
    return m.group(0).strip() if m else None


def _spacy_fallback(full_text: str, field: str) -> Optional[Tuple[str, float]]:
    nlp = _get_nlp()
    if nlp is None:
        return None

    doc = nlp(full_text[:5000])
    if field == "vendor":
        orgs = [e.text.strip() for e in doc.ents if e.label_ == "ORG"]
        return (orgs[0], 0.55) if orgs else None
    if field in ("date", "due_date"):
        dates = [e.text.strip() for e in doc.ents if e.label_ == "DATE"]
        return (dates[0], 0.55) if dates else None
    return None


def _make_field(value: Optional[str], confidence: float, bbox=None, source=None) -> ExtractedField:
    return ExtractedField(
        value=value,
        confidence=round(confidence, 4),
        bounding_box=bbox,
        source=source or "heuristic",
    )


def extract_entities(
    layout_result: LayoutResult,
    full_text: str,
    document_id: str,
    filename: str,
    page_count: int,
    processing_time_ms: float,
    ocr_confidence: float,
    progress_callback=None,
) -> ExtractionResult:
    if progress_callback:
        progress_callback("extraction")

    tokens = layout_result.tokens
    warnings: List[str] = []

    from app.config import settings
    from app.llm_extractor import llm_extractor

    fields: Dict[str, Optional[ExtractedField]] = {
        "vendor": None, "date": None, "due_date": None,
        "invoice_number": None, "subtotal": None, "tax": None,
        "total": None, "currency": None,
    }

    pipeline_metadata = {
        "fields_filled_by_llm": 0,
        "llm_tokens_used": 0,
        "llm_cost_usd": 0.0,
        "detected_language": None,
    }

    # pass 1: walk layout tokens looking for key->value pairs
    for i, token in enumerate(tokens):
        if token.label not in ("key", "other", "header"):
            continue

        nk = _norm_key(token.text)
        paired = _nearby_value(tokens, i)
        val_text = paired.text if paired else None
        val_conf = (
            (token.confidence + paired.confidence) / 2 if paired
            else token.confidence * 0.7
        )
        val_bbox = list(paired.bbox) if paired else None

        if nk in _VENDOR_KEYS and fields["vendor"] is None:
            if val_text:
                fields["vendor"] = _make_field(val_text, val_conf, val_bbox)

        elif nk in _DATE_KEYS and fields["date"] is None:
            raw = val_text or ""
            parsed = _first_date(raw) or raw
            if parsed:
                fields["date"] = _make_field(parsed, val_conf, val_bbox)

        elif nk in _DUE_DATE_KEYS and fields["due_date"] is None:
            raw = val_text or ""
            parsed = _first_date(raw) or raw
            if parsed:
                fields["due_date"] = _make_field(parsed, val_conf, val_bbox)

        elif nk in _TOTAL_KEYS and fields["total"] is None:
            raw = val_text or ""
            amount = _first_amount(raw) or raw
            if amount:
                fields["total"] = _make_field(amount, val_conf, val_bbox)

        elif nk in _SUBTOTAL_KEYS and fields["subtotal"] is None:
            raw = val_text or ""
            amount = _first_amount(raw) or raw
            if amount:
                fields["subtotal"] = _make_field(amount, val_conf, val_bbox)

        elif nk in _TAX_KEYS and fields["tax"] is None:
            raw = val_text or ""
            amount = _first_amount(raw) or raw
            if amount:
                fields["tax"] = _make_field(amount, val_conf, val_bbox)

        elif nk in _INVOICE_NUM_KEYS and fields["invoice_number"] is None:
            if val_text:
                fields["invoice_number"] = _make_field(val_text, val_conf, val_bbox)

        elif nk in _CURRENCY_KEYS and fields["currency"] is None:
            if val_text:
                fields["currency"] = _make_field(val_text, val_conf, val_bbox)

    # pass 2: regex over full text for anything we missed
    if fields["invoice_number"] is None:
        m = _INVOICE_NUM_RE.search(full_text)
        if m:
            fields["invoice_number"] = _make_field(m.group(1), 0.65)

    if fields["date"] is None:
        parsed = _first_date(full_text)
        if parsed:
            fields["date"] = _make_field(parsed, 0.60)

    if fields["total"] is None:
        amounts = _AMOUNT_RE.findall(full_text)
        if amounts:
            try:
                best = max(amounts, key=lambda a: float(a.replace(",", "").replace("$", "").strip()))
                fields["total"] = _make_field(best.strip(), 0.50)
                warnings.append("total picked by max-amount heuristic - double check this")
            except ValueError:
                pass

    # spaCy fallback for vendor/date
    for fname in ("vendor", "date"):
        if fields[fname] is None:
            result = _spacy_fallback(full_text, fname)
            if result:
                val, conf = result
                fields[fname] = _make_field(val, conf)
                warnings.append(f"{fname} came from spaCy NER - low confidence")

    line_items = _extract_line_items(tokens, warnings)
    doc_type = detect_document_type(full_text)

    # LLM fallback for anything still missing or low confidence
    if llm_extractor.is_available() and settings.llm_fallback_enabled:
        for fname, field in fields.items():
            if not field or field.confidence < settings.low_confidence_threshold:
                try:
                    llm_field, tokens_used, cost = llm_extractor.extract_field(fname, full_text[:3000])
                    if llm_field:
                        fields[fname] = llm_field
                        pipeline_metadata["fields_filled_by_llm"] += 1
                        pipeline_metadata["llm_tokens_used"] += tokens_used
                        pipeline_metadata["llm_cost_usd"] += cost
                        warnings.append(f"LLM fallback used for {fname}")
                except Exception as e:
                    logger.warning("LLM failed for %s: %s", fname, e)

    return ExtractionResult(
        pipeline_metadata=pipeline_metadata,
        document_id=document_id,
        filename=filename,
        document_type=doc_type,
        page_count=page_count,
        vendor=fields["vendor"] or ExtractedField(),
        date=fields["date"] or ExtractedField(),
        due_date=fields["due_date"] or ExtractedField(),
        invoice_number=fields["invoice_number"] or ExtractedField(),
        subtotal=fields["subtotal"] or ExtractedField(),
        tax=fields["tax"] or ExtractedField(),
        total=fields["total"] or ExtractedField(),
        currency=fields["currency"] or ExtractedField(),
        line_items=line_items,
        ocr_confidence=round(ocr_confidence, 4),
        layout_model_used=layout_result.model_used,
        processing_time_ms=round(processing_time_ms, 2),
        raw_text=full_text[:8000],
        warnings=warnings,
    )


def _extract_line_items(tokens: List[LayoutToken], warnings: List[str]) -> List[LineItem]:
    """
    Very rough heuristic - group tokens by horizontal line, look for lines
    that have both a description and an amount. Not perfect but good enough
    for most invoices. For proper table extraction use table_extractor.py.
    """
    line_items: List[LineItem] = []

    lines: Dict[int, List[LayoutToken]] = {}
    for tok in tokens:
        y_bucket = int(((tok.bbox[1] + tok.bbox[3]) / 2) * 100)
        lines.setdefault(y_bucket, []).append(tok)

    for bucket in sorted(lines.keys()):
        line_toks = sorted(lines[bucket], key=lambda t: t.bbox[0])
        line_text = " ".join(t.text for t in line_toks)

        if len(line_toks) < 2:
            continue
        amount = _first_amount(line_text)
        if amount is None:
            continue

        desc = " ".join(t.text for t in line_toks[:-1] if not _AMOUNT_RE.search(t.text))
        if not desc:
            continue

        conf = float(sum(t.confidence for t in line_toks) / len(line_toks))
        line_items.append(
            LineItem(
                description=_make_field(desc.strip(), conf),
                quantity=ExtractedField(),
                unit_price=ExtractedField(),
                total=_make_field(amount, conf),
            )
        )

    return line_items[:50]
