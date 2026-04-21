"""
normalize.py

Image preprocessing before OCR - deskew, denoise, binarise.
Handles the kind of degraded scans you get from old invoices or bad scanners.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
from loguru import logger


def _deskew(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.bitwise_not(gray)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]

    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) == 0:
        return image

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if abs(angle) < 0.5:
        return image

    logger.debug("deskewing by %.2f degrees", angle)
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    m = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _binarize_and_denoise(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, None, h=10, searchWindowSize=21, templateWindowSize=7)
    binarized = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    closed = cv2.morphologyEx(binarized, cv2.MORPH_CLOSE, kernel)
    return cv2.cvtColor(closed, cv2.COLOR_GRAY2BGR)


def normalize_image(pil_img: Image.Image) -> Image.Image:
    """deskew -> denoise -> binarise. returns the original if anything goes wrong"""
    try:
        cv_img = np.array(pil_img)
        if len(cv_img.shape) == 3 and cv_img.shape[2] == 3:
            cv_img = cv_img[:, :, ::-1]

        cv_img = _deskew(cv_img)
        cv_img = _binarize_and_denoise(cv_img)
        return Image.fromarray(cv_img[:, :, ::-1])
    except Exception as e:
        logger.warning("image normalisation failed (%s), using raw image", e)
        return pil_img
