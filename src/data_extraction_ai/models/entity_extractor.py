"""BERT token-classification entity extractor (BIO tagging).

Loads a fine-tuned checkpoint from a local directory. Label names come from id2label.
"""

from pathlib import Path

from ..logging_config import get_logger
from ..schemas import Entity
from .common import require_local_dir, resolve_device
from .decoding import decode_bio

log = get_logger(__name__)


class EntityExtractor:
    def __init__(self, model_dir: Path, device: str = "auto", max_length: int = 512):
        self.model_dir = require_local_dir(model_dir)
        self.device = device
        self.max_length = max_length
        self._model = None
        self._tokenizer = None

    def load(self) -> "EntityExtractor":
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        dev = resolve_device(self.device)
        log.info("Loading NER model from %s on %s", self.model_dir, dev)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
        self._model = (
            AutoModelForTokenClassification.from_pretrained(self.model_dir, local_files_only=True)
            .to(dev)
            .eval()
        )
        self.device = dev
        return self

    def extract(self, text: str) -> list[Entity]:
        import torch

        if self._model is None:
            self.load()
        enc = self._tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = [tuple(o) for o in enc.pop("offset_mapping")[0].tolist()]
        with torch.no_grad():
            logits = self._model(**enc.to(self.device)).logits
        probs = torch.softmax(logits, dim=-1)[0]
        scores, ids = probs.max(dim=-1)
        id2label = self._model.config.id2label
        labels = [id2label[int(i)] for i in ids]
        return decode_bio(text, offsets, labels, scores.tolist())
