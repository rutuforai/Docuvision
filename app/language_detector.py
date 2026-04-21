"""
language_detector.py

Detects the language of extracted text and maps it to PaddleOCR language codes.
Optional - if langdetect isn't installed the app still works fine, just defaults to English.
"""

from __future__ import annotations

from loguru import logger

LANG_MAPPING = {
    "en": "en",
    "fr": "fr",
    "de": "de",
    "es": "es",
    "zh-cn": "ch",
    "zh-tw": "ch",
    "ja": "japan",
    "ko": "korean",
    "ar": "arabic",
    "ru": "ru",
    "pt": "pt",
    "it": "it",
    "nl": "nl",
}


class LanguageDetector:
    def __init__(self):
        self._available = False
        try:
            from langdetect import DetectorFactory
            DetectorFactory.seed = 42  # reproducible results
            self._available = True
        except ImportError:
            logger.debug("langdetect not installed, language detection disabled")

    def is_available(self) -> bool:
        return self._available

    def detect_language(self, text: str, min_length: int = 20) -> str | None:
        if not self._available or len(text.strip()) < min_length:
            return None
        try:
            from langdetect import detect
            return detect(text)
        except Exception:
            return None

    def get_paddleocr_lang(self, lang_code: str) -> str:
        return LANG_MAPPING.get(lang_code, "en")


language_detector = LanguageDetector()
