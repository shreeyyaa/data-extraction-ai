"""PaddleOCR 3.x wrapper. paddleocr is imported lazily on first use.

Returns one `OCRWord` per recognised text LINE (PaddleOCR's unit), in PaddleOCR's own order,
with an axis-aligned box in pixels of the image that was passed in.
"""

import numpy as np
from PIL import Image

from ..logging_config import get_logger
from ..schemas import OCRResult, OCRWord

log = get_logger(__name__)


def parse_result(result) -> list[OCRWord]:
    """One PaddleOCR 3.x result (dict-like, or with `.json['res']`) -> OCRWord list, order kept."""
    data = result
    js = getattr(result, "json", None)
    if isinstance(js, dict) and "res" in js:
        data = js["res"]
    texts = list(data["rec_texts"])
    scores = list(data["rec_scores"])
    polys = list(data["rec_polys"])
    if not len(texts) == len(scores) == len(polys):
        raise ValueError("PaddleOCR returned rec_texts / rec_scores / rec_polys of different lengths")
    words = []
    for text, score, poly in zip(texts, scores, polys):
        xs = [float(p[0]) for p in poly]
        ys = [float(p[1]) for p in poly]
        words.append(OCRWord(text=str(text), confidence=float(score), bbox=[min(xs), min(ys), max(xs), max(ys)]))
    return words


class PaddleOCREngine:
    def __init__(self, lang: str = "en", use_gpu: bool = False, ocr_version: str | None = "PP-OCRv5"):
        self.lang = lang
        self.use_gpu = use_gpu
        self.ocr_version = ocr_version
        self._ocr = None

    def _load(self):
        if self._ocr is None:
            try:
                from paddleocr import PaddleOCR
            except ImportError as e:
                raise RuntimeError(
                    "paddleocr is not installed. Run: pip install -r requirements-ml.txt"
                ) from e
            log.info("Loading PaddleOCR (lang=%s, version=%s, gpu=%s)", self.lang, self.ocr_version, self.use_gpu)
            self._ocr = PaddleOCR(
                lang=self.lang,
                ocr_version=self.ocr_version,
                device="gpu:0" if self.use_gpu else "cpu",
                # these would rotate or warp the page, so boxes would no longer match the input image
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
            )
        return self._ocr

    def run(self, image: Image.Image) -> OCRResult:
        bgr = np.ascontiguousarray(np.array(image.convert("RGB"))[:, :, ::-1])  # arrays are read as BGR
        results = self._load().predict(bgr)
        return OCRResult(words=[w for r in results for w in parse_result(r)])
