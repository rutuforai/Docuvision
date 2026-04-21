"""
ocr.py

PDF -> images -> PaddleOCR -> token list.

Depends on PyMuPDF for rasterisation and PaddleOCR for text detection/recognition.
Output feeds into layout.py for LayoutLMv3 tagging.
"""

import io
import os
import time
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
from paddleocr import PaddleOCR
import fitz  # pymupdf

from app.config import settings
from app.utils import (
    logger,
    preprocess_image,
    pil_to_numpy,
    resize_if_needed,
    clean_text,
    average_confidence,
    retry,
)


@dataclass
class OCRToken:
    text: str
    bbox: List[List[float]]       # 4-point polygon from paddle
    bbox_flat: List[float]        # [x0, y0, x1, y1]
    confidence: float
    page: int

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "bbox": self.bbox,
            "bbox_flat": self.bbox_flat,
            "confidence": round(self.confidence, 4),
            "page": self.page,
        }


@dataclass
class PageOCRResult:
    page_number: int
    image: Optional[Image.Image]
    tokens: List[OCRToken] = field(default_factory=list)
    raw_text: str = ""
    avg_confidence: float = 0.0
    width: int = 0
    height: int = 0
    processing_ms: float = 0.0


@dataclass
class DocumentOCRResult:
    filepath: str
    total_pages: int
    processed_pages: int
    page_results: List[PageOCRResult] = field(default_factory=list)
    all_tokens: List[OCRToken] = field(default_factory=list)
    full_text: str = ""
    avg_confidence: float = 0.0
    total_ms: float = 0.0
    warnings: List[str] = field(default_factory=list)


class OCREngine:
    """
    Singleton around PaddleOCR. Initialising it is slow (model download on first run)
    so we keep one instance alive for the whole process lifetime.
    """

    _instance: Optional["OCREngine"] = None

    def __init__(self):
        logger.info("Starting PaddleOCR engine...")
        self._ocr = PaddleOCR(
            use_angle_cls=settings.OCR_USE_ANGLE_CLS,
            lang=settings.OCR_LANG,
            use_gpu=settings.OCR_USE_GPU,
            det_db_thresh=settings.OCR_DET_DB_THRESH,
            rec_score_thresh=settings.OCR_REC_THRESH,
            show_log=settings.DEBUG,
        )
        logger.info("PaddleOCR ready")

    @classmethod
    def get_instance(cls) -> "OCREngine":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @retry(exceptions=(RuntimeError, Exception))
    def run_on_image(self, image: Image.Image, page_number: int = 0) -> PageOCRResult:
        start = time.perf_counter()

        image = preprocess_image(image)
        image = resize_if_needed(image)
        width, height = image.size
        img_array = pil_to_numpy(image)

        raw_results = self._ocr.ocr(img_array, cls=settings.OCR_USE_ANGLE_CLS)

        tokens: List[OCRToken] = []
        text_lines: List[str] = []
        confidences: List[float] = []

        if raw_results and raw_results[0]:
            for line in raw_results[0]:
                bbox_4pts, (text, conf) = line

                if conf < settings.OCR_MIN_CONFIDENCE:
                    logger.debug("page %d: dropping '%s' (conf=%.3f)", page_number, text, conf)
                    continue

                text = clean_text(text)
                if not text:
                    continue

                bbox_flat = _flatten_bbox(bbox_4pts)
                tokens.append(OCRToken(
                    text=text,
                    bbox=bbox_4pts,
                    bbox_flat=bbox_flat,
                    confidence=float(conf),
                    page=page_number,
                ))
                text_lines.append(text)
                confidences.append(conf)

        elapsed_ms = (time.perf_counter() - start) * 1_000
        avg_conf = average_confidence(confidences)

        logger.info("page %d: %d tokens, avg_conf=%.3f, %.0fms", page_number, len(tokens), avg_conf, elapsed_ms)

        return PageOCRResult(
            page_number=page_number,
            image=image,
            tokens=tokens,
            raw_text="\n".join(text_lines),
            avg_confidence=avg_conf,
            width=width,
            height=height,
            processing_ms=elapsed_ms,
        )


def pdf_to_images(filepath: str) -> Tuple[List[Image.Image], int]:
    """rasterise each page of a PDF to PIL images using PyMuPDF"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"PDF not found: {filepath}")

    try:
        doc = fitz.open(filepath)
    except Exception as e:
        raise ValueError(f"couldn't open PDF '{filepath}': {e}")

    total_pages = len(doc)
    pages_to_process = min(total_pages, settings.PDF_MAX_PAGES)
    images: List[Image.Image] = []

    scale = settings.PDF_DPI / 72.0
    matrix = fitz.Matrix(scale, scale)

    logger.info("PDF has %d pages, rendering first %d at %d DPI", total_pages, pages_to_process, settings.PDF_DPI)

    for page_idx in range(pages_to_process):
        page = doc[page_idx]
        pixmap = page.get_pixmap(matrix=matrix, alpha=False)
        img_bytes = pixmap.tobytes("ppm")
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        images.append(pil_img)

    doc.close()
    return images, total_pages


def run_ocr_pipeline(filepath: str) -> DocumentOCRResult:
    """main entry point - takes a PDF path, returns all tokens + full text"""
    pipeline_start = time.perf_counter()
    warnings: List[str] = []

    try:
        images, total_pages = pdf_to_images(filepath)
    except (FileNotFoundError, ValueError) as e:
        logger.error("PDF rasterisation failed: %s", e)
        raise

    engine = OCREngine.get_instance()
    page_results: List[PageOCRResult] = []
    all_tokens: List[OCRToken] = []

    for page_idx, page_image in enumerate(images):
        try:
            result = engine.run_on_image(page_image, page_number=page_idx)
            page_results.append(result)
            all_tokens.extend(result.tokens)
        except Exception as e:
            msg = f"OCR failed on page {page_idx}: {e}"
            logger.warning(msg)
            warnings.append(msg)
            page_results.append(PageOCRResult(page_number=page_idx, image=None))

    full_text = "\n\n".join(p.raw_text for p in page_results if p.raw_text)
    avg_confidence = average_confidence([t.confidence for t in all_tokens])
    total_ms = (time.perf_counter() - pipeline_start) * 1_000

    logger.info(
        "OCR done: %d tokens across %d pages, avg_conf=%.3f, total=%.0fms",
        len(all_tokens), len(page_results), avg_confidence, total_ms,
    )

    return DocumentOCRResult(
        filepath=filepath,
        total_pages=total_pages,
        processed_pages=len(page_results),
        page_results=page_results,
        all_tokens=all_tokens,
        full_text=full_text,
        avg_confidence=avg_confidence,
        total_ms=total_ms,
        warnings=warnings,
    )


def _flatten_bbox(bbox_4pts: List[List[float]]) -> List[float]:
    """paddle gives 4 corner points, we want [min_x, min_y, max_x, max_y]"""
    xs = [pt[0] for pt in bbox_4pts]
    ys = [pt[1] for pt in bbox_4pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def get_page_dimensions(page_result: PageOCRResult) -> Tuple[int, int]:
    if page_result.image:
        return page_result.image.size
    if page_result.width and page_result.height:
        return page_result.width, page_result.height
    return 1, 1


def tokens_to_words_and_boxes(
    tokens: List[OCRToken],
    page_width: int,
    page_height: int,
) -> Tuple[List[str], List[List[int]]]:
    """convert tokens to the (words, boxes) format LayoutLMv3 expects, boxes in [0,1000]"""
    from app.utils import normalise_bbox

    words: List[str] = []
    boxes: List[List[int]] = []

    for token in tokens:
        words.append(token.text)
        boxes.append(normalise_bbox(token.bbox_flat, page_width, page_height))

    return words, boxes
