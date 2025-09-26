"""OCR utilities and semantic concept extraction."""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable, List

from PIL import Image

try:
    import pytesseract
except ImportError:  # pragma: no cover - optional dependency
    pytesseract = None  # type: ignore

LOGGER = logging.getLogger(__name__)


def run_ocr(frame: Image.Image, language: str = "eng") -> str:
    """Run OCR on the provided frame with safe fallbacks."""
    if pytesseract is None:
        LOGGER.warning("pytesseract is not available; returning empty OCR text")
        return ""
    return pytesseract.image_to_string(frame, lang=language)


class SemanticParser:
    """Map OCR text to high-level semantic tags."""

    CORE_MAPPINGS = {
        r"anticipation|wind[-\s]?up|prepare": "anticipation",
        r"smear|speed|blur": "smear",
        r"impact|hit|strike": "impact",
        r"recoil|follow[-\s]?through": "recoil",
        r"recover|idle": "recovery",
        r"3/?4 house|cottage|roof": "three_quarter_house",
        r"iso(metric)? cube": "isometric_cube",
        r"iso(metric)? house": "isometric_house",
        r"rim light|edge light": "rim_light",
        r"bounce light|bounce": "bounce_light",
        r"top light|overhead": "top_light",
        r"hit spark|vfx|spark": "hit_vfx",
    }

    def __init__(self, extra_rules: Iterable[tuple[str, str]] | None = None) -> None:
        self._compiled = [
            (re.compile(pattern, flags=re.IGNORECASE), tag)
            for pattern, tag in self.CORE_MAPPINGS.items()
        ]
        if extra_rules:
            for pattern, tag in extra_rules:
                self._compiled.append((re.compile(pattern, flags=re.IGNORECASE), tag))

    def parse(self, text: str) -> List[str]:
        matches: List[str] = []
        for pattern, tag in self._compiled:
            if pattern.search(text):
                matches.append(tag)
        if not matches and text.strip():
            matches.append("general_note")
        return matches

    def parse_file(self, frame_path: Path, language: str = "eng") -> List[str]:
        image = Image.open(frame_path)
        text = run_ocr(image, language=language)
        return self.parse(text)
