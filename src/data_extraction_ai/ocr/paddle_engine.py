"""PaddleOCR wrapper. paddleocr is imported lazily on first use."""

import numpy as np
from PIL import Image

from ..logging_config import get_logger
from ..schemas import OCRResult, OCRWord

log = get_logger(__name__)


class PaddleOCREngine:
    def __init__(self, lang: str = "en", use_gpu: bool = False):
        self.lang = lang
        self.use_gpu = use_gpu
        self._ocr = None

    def _load(self):
        if self._ocr is None:
            try:
                from paddleocr import PaddleOCR
            except ImportError as e:
                raise RuntimeError(
                    "paddleocr is not installed. Run: pip install -r requirements-ml.txt"
                ) from e
            log.info("Loading PaddleOCR (lang=%s, gpu=%s)", self.lang, self.use_gpu)
            self._ocr = PaddleOCR(lang=self.lang, use_gpu=self.use_gpu, show_log=False)
        return self._ocr

    def run(self, image: Image.Image) -> OCRResult:
        raw = self._load().ocr(np.array(image.convert("RGB")), cls=True)
        words: list[OCRWord] = []
        for line in (raw[0] if raw and raw[0] else []):
            box, (text, conf) = line
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            words.append(
                OCRWord(text=text, confidence=float(conf), bbox=[min(xs), min(ys), max(xs), max(ys)])
            )
        return OCRResult(words=words)
