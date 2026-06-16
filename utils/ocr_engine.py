"""
EasyOCR wrapper for optional license plate and signage text extraction.
"""

import cv2
import numpy as np

from utils.config import Config
from utils.logger import setup_logger

logger = setup_logger("traffic_safety.ocr")


class OCREngine:
    """Lazy-loaded EasyOCR engine for text detection in traffic scenes."""

    def __init__(self, languages: list[str] | None = None):
        self.languages = languages or Config.OCR_LANGUAGES
        self._reader = None
        self.enabled = Config.OCR_ENABLED

    def _load_reader(self):
        """Initialize EasyOCR reader on first use."""
        if self._reader is None and self.enabled:
            try:
                import easyocr
                self._reader = easyocr.Reader(self.languages, gpu=False, verbose=False)
                logger.info("EasyOCR reader initialized with languages: %s", self.languages)
            except Exception as exc:
                logger.warning("EasyOCR initialization failed: %s", exc)
                self.enabled = False

    def extract_text(self, frame: np.ndarray) -> list[dict]:
        """
        Extract text regions from a traffic scene frame.

        Args:
            frame: BGR image array.

        Returns:
            List of detected text with bounding boxes and confidence.
        """
        if not self.enabled:
            return []

        self._load_reader()
        if self._reader is None:
            return []

        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self._reader.readtext(rgb)

            texts = []
            for bbox, text, confidence in results:
                if confidence < 0.3:
                    continue
                texts.append({
                    "text": text.strip(),
                    "confidence": round(float(confidence), 3),
                    "bbox": bbox,
                })

            logger.info("OCR extracted %d text regions", len(texts))
            return texts

        except Exception as exc:
            logger.warning("OCR extraction failed: %s", exc)
            return []
