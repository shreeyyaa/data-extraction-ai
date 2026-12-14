"""End-to-end pipeline: image -> OCR -> classification -> entity extraction."""

from PIL import Image

from .config import Settings
from .logging_config import get_logger
from .models import DocumentClassifier, EntityExtractor
from .ocr import OCREngine, PaddleOCREngine
from .schemas import ExtractionResult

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
        extractor = EntityExtractor(s.ner_path, s.device, s.max_length) if s.ner_path else None
        return cls(PaddleOCREngine(s.ocr_lang, s.ocr_use_gpu), classifier, extractor)

    @property
    def has_models(self) -> bool:
        return self.classifier is not None or self.extractor is not None

    def run(self, image: Image.Image) -> ExtractionResult:
        if not self.has_models:
            raise ModelsNotLoadedError(
                "No fine-tuned models configured. Set DEAI_CLASSIFIER_PATH / DEAI_NER_PATH."
            )
        text = self.ocr.run(image).text
        log.info("OCR produced %d characters", len(text))
        return ExtractionResult(
            text=text,
            document_type=self.classifier.predict(text) if self.classifier and text else None,
            entities=self.extractor.extract(text) if self.extractor and text else [],
        )
