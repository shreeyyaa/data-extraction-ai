"""BERT document classifier (sequence classification).

Loads a fine-tuned checkpoint from a local directory (e.g. produced on Kaggle T4).
Label names come from the checkpoint's config (id2label).
"""

from pathlib import Path

from ..logging_config import get_logger
from ..schemas import Classification
from .common import require_local_dir, resolve_device

log = get_logger(__name__)


class DocumentClassifier:
    def __init__(self, model_dir: Path, device: str = "auto", max_length: int = 512):
        self.model_dir = require_local_dir(model_dir)
        self.device = device
        self.max_length = max_length
        self._model = None
        self._tokenizer = None

    def load(self) -> "DocumentClassifier":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        dev = resolve_device(self.device)
        log.info("Loading classifier from %s on %s", self.model_dir, dev)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
        self._model = (
            AutoModelForSequenceClassification.from_pretrained(self.model_dir, local_files_only=True)
            .to(dev)
            .eval()
        )
        self.device = dev
        return self

    def predict(self, text: str) -> Classification:
        import torch

        if self._model is None:
            self.load()
        enc = self._tokenizer(
            text, truncation=True, max_length=self.max_length, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self._model(**enc).logits, dim=-1)[0]
        idx = int(probs.argmax())
        return Classification(label=self._model.config.id2label[idx], score=float(probs[idx]))
