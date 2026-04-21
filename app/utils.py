"""
utils.py - shared helpers used across the app

logging setup, retry decorator, image preprocessing, bbox normalisation,
text cleaning, file helpers. nothing fancy.
"""

import os
import re
import uuid
import time
import logging
import logging.handlers
import functools
import traceback
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple, TypeVar

import numpy as np
from PIL import Image, ImageEnhance

from app.config import settings

F = TypeVar("F", bound=Callable[..., Any])


def setup_logging() -> logging.Logger:
    logger = logging.getLogger("docuvision")
    logger.setLevel(getattr(logging, settings.LOG_LEVEL, logging.INFO))
    formatter = logging.Formatter(settings.LOG_FORMAT)

    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        if settings.LOG_FILE:
            log_path = Path(settings.LOG_FILE)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.handlers.RotatingFileHandler(
                log_path, maxBytes=10 * 1024 * 1024, backupCount=5
            )
            fh.setFormatter(formatter)
            logger.addHandler(fh)

    return logger


logger = setup_logging()


def retry(
    max_attempts: int = None,
    delay: float = None,
    exceptions: Tuple[type, ...] = (Exception,),
    on_failure: Optional[Callable] = None,
) -> Callable[[F], F]:
    """
    Retry decorator with exponential backoff.
    Defaults to settings.MAX_RETRIES and settings.RETRY_DELAY_SEC.
    """
    _max = max_attempts or settings.MAX_RETRIES
    _delay = delay or settings.RETRY_DELAY_SEC

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exc: Optional[Exception] = None
            for attempt in range(1, _max + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    last_exc = exc
                    wait = _delay * (2 ** (attempt - 1))
                    logger.warning(
                        "%s failed (attempt %d/%d): %s. retrying in %.1fs",
                        func.__name__, attempt, _max, exc, wait,
                    )
                    if on_failure:
                        try:
                            on_failure(attempt, exc)
                        except Exception:
                            pass
                    if attempt < _max:
                        time.sleep(wait)

            logger.error("%s exhausted all %d attempts. last error: %s", func.__name__, _max, last_exc)
            raise last_exc

        return wrapper  # type: ignore
    return decorator


def validate_pdf_file(filename: str, file_size_bytes: int) -> Tuple[bool, str]:
    ext = Path(filename).suffix.lower()
    if ext not in settings.ALLOWED_EXTENSIONS:
        return False, f"invalid file type '{ext}', only {settings.ALLOWED_EXTENSIONS} accepted"
    if file_size_bytes > settings.max_file_bytes:
        size_mb = file_size_bytes / (1024 * 1024)
        return False, f"file too large ({size_mb:.1f} MB), max is {settings.MAX_FILE_SIZE_MB} MB"
    if file_size_bytes == 0:
        return False, "file is empty"
    return True, ""


def generate_document_id() -> str:
    return str(uuid.uuid4())


class Timer:
    """simple context manager for timing blocks of code"""

    def __init__(self):
        self._start: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed_ms = (time.perf_counter() - self._start) * 1_000

    def __float__(self) -> float:
        return self.elapsed_ms


def preprocess_image(image: Image.Image, enhance_contrast: bool = None) -> Image.Image:
    _enhance = enhance_contrast if enhance_contrast is not None else settings.PDF_ENHANCE_CONTRAST

    if image.mode != "RGB":
        image = image.convert("RGB")

    if _enhance:
        image = ImageEnhance.Contrast(image).enhance(1.5)
        image = ImageEnhance.Sharpness(image).enhance(2.0)

    return image


def pil_to_numpy(image: Image.Image) -> np.ndarray:
    return np.array(image, dtype=np.uint8)


def numpy_to_pil(array: np.ndarray) -> Image.Image:
    return Image.fromarray(array.astype(np.uint8))


def resize_if_needed(image: Image.Image, max_width: int = 2000, max_height: int = 2800) -> Image.Image:
    w, h = image.size
    if w <= max_width and h <= max_height:
        return image
    ratio = min(max_width / w, max_height / h)
    new_size = (int(w * ratio), int(h * ratio))
    return image.resize(new_size, Image.LANCZOS)


def normalise_bbox(bbox: List[float], page_width: int, page_height: int) -> List[int]:
    """normalise pixel bbox to LayoutLMv3's [0, 1000] range"""
    x0, y0, x1, y1 = bbox
    return [
        int(min(max(x0 / page_width * 1000, 0), 1000)),
        int(min(max(y0 / page_height * 1000, 0), 1000)),
        int(min(max(x1 / page_width * 1000, 0), 1000)),
        int(min(max(y1 / page_height * 1000, 0), 1000)),
    ]


def merge_bboxes(bboxes: List[List[float]]) -> List[float]:
    if not bboxes:
        return [0, 0, 0, 0]
    return [
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    ]


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"[^\x20-\x7E\n]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_currency_value(text: str) -> Optional[str]:
    pattern = r"[\$\£\€\₹]?\s?(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?)"
    match = re.search(pattern, text)
    if match:
        return match.group(1).replace(",", "")
    return None


def extract_date(text: str) -> Optional[str]:
    import datetime

    patterns = [
        (r"(\d{4})-(\d{2})-(\d{2})", "%Y-%m-%d"),
        (r"(\d{2})/(\d{2})/(\d{4})", "%d/%m/%Y"),
        (r"(\d{2})/(\d{2})/(\d{4})", "%m/%d/%Y"),
        (r"([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})", "%B %d %Y"),
        (r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", "%d %B %Y"),
    ]

    for pat, fmt in patterns:
        match = re.search(pat, text)
        if match:
            try:
                raw = " ".join(match.groups())
                dt = datetime.datetime.strptime(raw, fmt)
                return dt.strftime("%Y-%m-%d")
            except ValueError:
                continue

    return None


def safe_json_value(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def save_upload_to_temp(file_bytes: bytes, original_filename: str) -> str:
    doc_id = generate_document_id()
    ext = Path(original_filename).suffix.lower()
    filepath = os.path.join(settings.UPLOAD_DIR, f"{doc_id}{ext}")
    with open(filepath, "wb") as f:
        f.write(file_bytes)
    logger.debug("saved upload to %s (%.1f KB)", filepath, len(file_bytes) / 1024)
    return filepath


def cleanup_temp_file(filepath: str) -> None:
    try:
        if os.path.exists(filepath):
            os.remove(filepath)
    except OSError as e:
        logger.warning("couldn't delete temp file %s: %s", filepath, e)


def average_confidence(confidences: List[float]) -> float:
    if not confidences:
        return 0.0
    return round(sum(confidences) / len(confidences), 4)
