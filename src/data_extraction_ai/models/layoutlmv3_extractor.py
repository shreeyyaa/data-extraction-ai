"""LayoutLMv3 token-classification adapter (page image + words + boxes -> entities).

Loads only from a local directory. Label names come from the checkpoint's id2label.
"""

import contextlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..logging_config import get_logger
from ..schemas import Entity, OCRResult
from .common import require_local_dir, resolve_device
from .decoding import decode_bio
from .layout import LayoutWord, PreprocessingConfig, normalize_box, words_from_ocr

log = get_logger(__name__)

# each entry is a group of alternatives, at least one of which must exist in the model directory
REQUIRED_FILES = [
    ("config.json",),
    ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json"),
    ("preprocessor_config.json", "processor_config.json"),
    ("tokenizer_config.json",),
    ("tokenizer.json", "vocab.json"),
]


def check_model_files(model_dir: Path) -> None:
    missing = [" or ".join(g) for g in REQUIRED_FILES if not any((model_dir / f).is_file() for f in g)]
    if missing:
        raise FileNotFoundError(f"LayoutLMv3 model directory {model_dir} is missing: {', '.join(missing)}")


def check_labels(id2label: dict) -> list[str]:
    """Ordered label names; rejects checkpoints saved without real BIO names."""
    labels = [id2label[k] for k in sorted(id2label, key=int)]
    if all(l.startswith("LABEL_") for l in labels):
        raise ValueError("The checkpoint has no real label names (LABEL_0, ...): save id2label in config.json.")
    bad = [l for l in labels if l != "O" and not l.startswith(("B-", "I-"))]
    if "O" not in labels or bad:
        raise ValueError(f"Expected BIO labels with an 'O' tag; unexpected: {bad or 'no O'}")
    return labels


class LayoutLMv3EntityExtractor:
    needs_layout = True  # the pipeline must pass the page image and OCR result

    def __init__(self, model_dir: Path, device: str = "auto"):
        self.model_dir = require_local_dir(model_dir)
        check_model_files(self.model_dir)
        self.preprocessing = PreprocessingConfig.load(self.model_dir)
        self.device = device
        self._model = None
        self._processor = None

    def label_names(self) -> list[str]:
        """Labels the checkpoint declares in config.json (read without loading the weights)."""
        config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        return list(config.get("id2label", {}).values())

    def load(self) -> "LayoutLMv3EntityExtractor":
        from transformers import AutoModelForTokenClassification, LayoutLMv3Processor

        dev = resolve_device(self.device)
        log.info("Loading LayoutLMv3 from %s on %s", self.model_dir, dev)
        # apply_ocr=False: words and boxes come from our PaddleOCR, never from Tesseract
        self._processor = LayoutLMv3Processor.from_pretrained(self.model_dir, local_files_only=True, apply_ocr=False)
        model = AutoModelForTokenClassification.from_pretrained(self.model_dir, local_files_only=True)
        check_labels(model.config.id2label)
        self._model = model.to(dev).eval()
        self.device = dev
        return self

    def extract(self, text: str) -> list[Entity]:
        raise RuntimeError(
            "LayoutLMv3 needs the page image and OCR boxes, but this caller passed text only."
        )

    def extract_from_layout(self, image: Image.Image, ocr: OCRResult) -> list[Entity]:
        words = words_from_ocr(ocr, self.preprocessing.box_granularity)
        if not words:
            return []
        if self._model is None:
            self.load()
        labels, scores = self._predict_words(image.convert("RGB"), words)
        return decode_bio(ocr.text, [(w.start, w.end) for w in words], labels, scores)

    def _predict_words(self, image: Image.Image, words: list[LayoutWord]) -> tuple[list[str], list[float]]:
        """One label and probability per word, taken from the word's first sub-token."""
        boxes = [normalize_box(w.box, image.width, image.height) for w in words]
        enc = self._processor(
            image, [w.text for w in words], boxes=boxes, truncation=True,
            max_length=self.preprocessing.max_length, return_tensors="pt",
        )
        word_ids = enc.word_ids(0)
        inputs = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in enc.items()}
        try:
            import torch

            guard = torch.no_grad()
        except ImportError:  # unit tests use a fake model without torch
            guard = contextlib.nullcontext()
        with guard:
            logits = self._model(**inputs).logits[0]
        if hasattr(logits, "detach"):
            logits = logits.detach().float().cpu().numpy()
        logits = np.asarray(logits, dtype=np.float64)
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)

        id2label = {int(k): v for k, v in self._model.config.id2label.items()}
        labels = ["O"] * len(words)
        scores = [0.0] * len(words)
        seen: set[int] = set()
        for position, wid in enumerate(word_ids):
            if wid is None or wid in seen:
                continue
            seen.add(wid)
            best = int(probs[position].argmax())
            labels[wid], scores[wid] = id2label[best], float(probs[position][best])
        if len(seen) < len(words):
            log.warning("Truncated at %d sub-tokens: %d of %d words were not classified",
                        self.preprocessing.max_length, len(words) - len(seen), len(words))
        return labels, scores
