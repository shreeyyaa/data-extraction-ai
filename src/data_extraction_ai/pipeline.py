"""End-to-end pipeline: image -> OCR -> classification -> entity extraction."""

from PIL import Image

from .config import Settings
from .logging_config import get_logger
from .models import DocumentClassifier, EntityExtractor
from .models.factory import load_entity_extractor
from .ocr import OCREngine, PaddleOCREngine
from .schemas import Entity, ExtractionResult, OCRResult

log = get_logger(__name__)


class ModelsNotLoadedError(RuntimeError):
    """Raised when extraction is requested but no fine-tuned model is configured."""


class ExtractionPipeline:
    def __init__(
        self,
        ocr: OCREngine,
        classifier: DocumentClassifier | None = None,
        extractor: EntityExtractor | None = None,
    ):
        self.ocr = ocr
        self.classifier = classifier
        self.extractor = extractor

    @classmethod
    def from_settings(cls, s: Settings) -> "ExtractionPipeline":
        """Builds the pipeline. Models are only constructed if a local path is configured;
        weights themselves load lazily on first prediction."""
        classifier = (
            DocumentClassifier(s.classifier_path, s.device, s.max_length) if s.classifier_path else None
        )
        extractor = load_entity_extractor(s.ner_path, s.device, s.max_length) if s.ner_path else None
        return cls(PaddleOCREngine(s.ocr_lang, s.ocr_use_gpu, s.ocr_version), classifier, extractor)

    @property
    def has_models(self) -> bool:
        return self.classifier is not None or self.extractor is not None

    def extract_entities(self, image: Image.Image, ocr: OCRResult) -> list[Entity]:
        """Layout models get the page image and OCR boxes; text models get the joined text."""
        if self.extractor is None or not ocr.text:
            return []
        if getattr(self.extractor, "needs_layout", False):
            return self.extractor.extract_from_layout(image, ocr)
        return self.extractor.extract(ocr.text)

    def run(self, image: Image.Image) -> ExtractionResult:
        if not self.has_models:
            raise ModelsNotLoadedError(
                "No fine-tuned models configured. Set DEAI_CLASSIFIER_PATH / DEAI_NER_PATH."
            )
        ocr = self.ocr.run(image)
        text = ocr.text
        log.info("OCR produced %d characters", len(text))
        return ExtractionResult(
            text=text,
            document_type=self.classifier.predict(text) if self.classifier and text else None,
            entities=self.extract_entities(image, ocr),
        )
