"""Pure-Python preprocessing for layout models: OCR lines -> words, character offsets and boxes.

No torch / transformers here, so it is fully unit-testable.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from ..schemas import OCRResult

PREPROCESSING_FILE = "deai_preprocessing.json"
BOX_GRANULARITIES = ("line", "word")


@dataclass(frozen=True)
class PreprocessingConfig:
    """How the model was TRAINED. It ships inside the model directory; nothing is guessed."""

    box_granularity: str  # "line": every word gets its OCR line box; "word": line box split by characters
    max_length: int = 512

    @classmethod
    def load(cls, model_dir: Path) -> "PreprocessingConfig":
        path = Path(model_dir) / PREPROCESSING_FILE
        if not path.is_file():
            raise FileNotFoundError(
                f"{PREPROCESSING_FILE} is missing from {model_dir}. It records how the training data was "
                'prepared, e.g. {"box_granularity": "line", "max_length": 512}. See docs/LAYOUTLMV3_INFERENCE.md.'
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        unknown = set(data) - {"box_granularity", "max_length"}
        if unknown:
            raise ValueError(f"{PREPROCESSING_FILE}: unknown keys {sorted(unknown)}")
        if data.get("box_granularity") not in BOX_GRANULARITIES:
            raise ValueError(f"{PREPROCESSING_FILE}: box_granularity must be one of {BOX_GRANULARITIES}")
        max_length = data.get("max_length", 512)
        if type(max_length) is not int or not 8 <= max_length <= 512:
            raise ValueError(f"{PREPROCESSING_FILE}: max_length must be an integer from 8 to 512")
        return cls(data["box_granularity"], max_length)


@dataclass(frozen=True)
class LayoutWord:
    text: str
    start: int  # character offsets into OCRResult.text
    end: int
    box: tuple[float, float, float, float]  # pixels: x0, y0, x1, y1


def words_from_ocr(ocr: OCRResult, box_granularity: str) -> list[LayoutWord]:
    """Split OCR lines on whitespace, keeping OCR order. Offsets match `ocr.text` exactly."""
    out: list[LayoutWord] = []
    line_start = 0
    for line in ocr.words:
        x0, y0, x1, y1 = line.bbox
        n = len(line.text)
        for m in re.finditer(r"\S+", line.text):
            if box_granularity == "word":
                box = (x0 + (x1 - x0) * m.start() / n, y0, x0 + (x1 - x0) * m.end() / n, y1)
            else:
                box = (x0, y0, x1, y1)
            out.append(LayoutWord(m.group(), line_start + m.start(), line_start + m.end(), box))
        line_start += n + 1  # OCRResult.text joins lines with "\n"
    return out


def normalize_box(box: tuple[float, float, float, float], width: int, height: int) -> list[int]:
    """Pixel box -> LayoutLM's 0..1000 grid, clamped to the page."""
    if width <= 0 or height <= 0:
        raise ValueError("image has no size")

    def scale(v: float, size: int) -> int:
        return max(0, min(1000, int(1000 * v / size)))

    x0, y0, x1, y1 = box
    left, right = sorted((scale(x0, width), scale(x1, width)))
    top, bottom = sorted((scale(y0, height), scale(y1, height)))
    return [left, top, right, bottom]
