"""OCR engine interface, so engines can be swapped or mocked."""

from typing import Protocol

from PIL import Image

from ..schemas import OCRResult


class OCREngine(Protocol):
    def run(self, image: Image.Image) -> OCRResult: ...
