"""
layout.py

LayoutLMv3-based layout understanding. Classifies OCR tokens into semantic
regions (header, key, value, other) so the extractor can find key->value pairs.

Falls back to simple heuristics if the model isn't available or confidence is low.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

from app.ocr import OCRResult, OCRToken

logger = logging.getLogger(__name__)

CONFIDENCE_THRESHOLD = 0.6

_layoutlm_processor: Optional[Any] = None
_layoutlm_model: Optional[Any] = None
MODEL_NAME = "microsoft/layoutlmv3-base"


def get_layoutlm() -> Tuple[Optional[Any], Optional[Any]]:
    """lazy-load LayoutLMv3, returns (None, None) if not available"""
    global _layoutlm_processor, _layoutlm_model
    if _layoutlm_processor is None:
        try:
            from transformers import AutoProcessor, LayoutLMv3ForTokenClassification  # type: ignore

            logger.info("Loading LayoutLMv3 from '%s'...", MODEL_NAME)
            _layoutlm_processor = AutoProcessor.from_pretrained(MODEL_NAME, apply_ocr=False)
            _layoutlm_model = LayoutLMv3ForTokenClassification.from_pretrained(MODEL_NAME)
            _layoutlm_model.eval()
            logger.info("LayoutLMv3 loaded")
        except Exception as exc:
            logger.warning("LayoutLMv3 not available (%s), falling back to heuristics", exc)
            _layoutlm_processor = None
            _layoutlm_model = None

    return _layoutlm_processor, _layoutlm_model


@dataclass
class LayoutToken:
    text: str
    bbox: Tuple[float, float, float, float]  # normalised [x0,y0,x1,y1]
    confidence: float
    label: str = "other"
    page: int = 0


@dataclass
class LayoutResult:
    tokens: List[LayoutToken] = field(default_factory=list)
    model_used: str = "heuristic"
    mean_confidence: float = 0.0


def _normalise_bbox(flat: Tuple[float, float, float, float], img_w: int, img_h: int) -> List[int]:
    x0, y0, x1, y1 = flat
    return [
        int(x0 / img_w * 1000),
        int(y0 / img_h * 1000),
        int(x1 / img_w * 1000),
        int(y1 / img_h * 1000),
    ]


def _norm_bbox_to_float(bbox_1000: List[int]) -> Tuple[float, float, float, float]:
    return (bbox_1000[0] / 1000, bbox_1000[1] / 1000, bbox_1000[2] / 1000, bbox_1000[3] / 1000)


@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def _layoutlm_infer(
    processor: Any,
    model: Any,
    image: Image.Image,
    words: List[str],
    boxes: List[List[int]],
) -> List[Tuple[str, str, float]]:
    import torch
    import torch.nn.functional as F

    if not words:
        return []

    encoding = processor(
        image, words, boxes=boxes,
        return_tensors="pt", truncation=True,
        padding="max_length", max_length=512,
    )

    with torch.no_grad():
        outputs = model(**encoding)

    logits = outputs.logits
    probs = F.softmax(logits, dim=-1)
    pred_ids = logits.argmax(dim=-1)[0]
    pred_confs = probs[0].max(dim=-1).values

    id2label: Dict[int, str] = model.config.id2label
    results: List[Tuple[str, str, float]] = []

    word_ids = encoding.word_ids(batch_index=0)
    seen: set = set()
    for tok_idx, word_idx in enumerate(word_ids):
        if word_idx is None or word_idx in seen:
            continue
        seen.add(word_idx)
        label = id2label.get(pred_ids[tok_idx].item(), "other")
        conf = float(pred_confs[tok_idx].item())
        results.append((words[word_idx], label, conf))

    return results


_KEY_KEYWORDS = {
    "invoice", "date", "due", "total", "subtotal", "tax", "vendor",
    "bill", "from", "to", "amount", "paid", "balance", "number",
    "no", "ref", "reference", "po", "order",
}


def _heuristic_layout(ocr_result: OCRResult) -> LayoutResult:
    """
    Simple rule-based fallback. Top 15% of page = header, known keywords = key,
    token to the right of a key = value. Good enough for most structured invoices.
    """
    layout_tokens: List[LayoutToken] = []

    pages: Dict[int, List[OCRToken]] = {}
    for tok in ocr_result.tokens:
        pages.setdefault(tok.page, []).append(tok)

    for page_idx, page_tokens in pages.items():
        if not page_tokens:
            continue

        max_y1 = max(t.flat_bbox[3] for t in page_tokens) or 1

        for tok in page_tokens:
            x0, y0, x1, y1 = tok.flat_bbox
            rel_y = y0 / max_y1
            word_lower = tok.text.lower().rstrip(":").strip()

            if rel_y < 0.15:
                label = "header"
            elif word_lower in _KEY_KEYWORDS:
                label = "key"
            else:
                label = "other"

            norm = (x0 / 1000, y0 / 1000, x1 / 1000, y1 / 1000)
            layout_tokens.append(LayoutToken(
                text=tok.text,
                bbox=norm,
                confidence=tok.confidence,
                label=label,
                page=page_idx,
            ))

    # second pass: token to the right of a key on the same line -> value
    for i, lt in enumerate(layout_tokens):
        if lt.label != "key":
            continue
        key_y_mid = (lt.bbox[1] + lt.bbox[3]) / 2
        for j in range(i + 1, len(layout_tokens)):
            cand = layout_tokens[j]
            cand_y_mid = (cand.bbox[1] + cand.bbox[3]) / 2
            if abs(cand_y_mid - key_y_mid) < 0.02 and cand.bbox[0] > lt.bbox[2]:
                cand.label = "value"
                break

    mean_conf = float(np.mean([lt.confidence for lt in layout_tokens])) if layout_tokens else 0.0
    return LayoutResult(tokens=layout_tokens, model_used="heuristic", mean_confidence=mean_conf)


def analyse_layout(
    ocr_result: OCRResult,
    page_images: Optional[List[Image.Image]] = None,
    progress_callback=None,
) -> LayoutResult:
    """
    Try LayoutLMv3 first, fall back to heuristics if:
    - model not available
    - mean confidence below threshold
    - any exception during inference
    """
    if progress_callback:
        progress_callback("layout")

    processor, model = get_layoutlm()

    if processor is not None and model is not None and page_images:
        try:
            result = _run_layoutlmv3(processor, model, ocr_result, page_images)
            if result.mean_confidence >= CONFIDENCE_THRESHOLD:
                logger.info("LayoutLMv3 done, mean_conf=%.2f", result.mean_confidence)
                return result
            else:
                logger.warning(
                    "LayoutLMv3 confidence %.2f below threshold %.2f, using heuristics",
                    result.mean_confidence, CONFIDENCE_THRESHOLD,
                )
        except Exception as exc:
            logger.error("LayoutLMv3 inference failed: %s, using heuristics", exc)

    return _heuristic_layout(ocr_result)


def _run_layoutlmv3(
    processor: Any,
    model: Any,
    ocr_result: OCRResult,
    page_images: List[Image.Image],
) -> LayoutResult:
    layout_tokens: List[LayoutToken] = []
    all_confs: List[float] = []

    pages: Dict[int, List[OCRToken]] = {}
    for tok in ocr_result.tokens:
        pages.setdefault(tok.page, []).append(tok)

    for page_idx, img in enumerate(page_images):
        page_tokens = pages.get(page_idx, [])
        if not page_tokens:
            continue

        words = [t.text for t in page_tokens]
        boxes = [_normalise_bbox(t.flat_bbox, img.width, img.height) for t in page_tokens]
        predictions = _layoutlm_infer(processor, model, img, words, boxes)

        for (word, label, conf), box_1000 in zip(predictions, boxes):
            all_confs.append(conf)
            layout_tokens.append(LayoutToken(
                text=word,
                bbox=_norm_bbox_to_float(box_1000),
                confidence=conf,
                label=label,
                page=page_idx,
            ))

    mean_conf = float(np.mean(all_confs)) if all_confs else 0.0
    return LayoutResult(tokens=layout_tokens, model_used="layoutlmv3", mean_confidence=mean_conf)
