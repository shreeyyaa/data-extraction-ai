import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from data_extraction_ai.api import create_app
from data_extraction_ai.config import Settings
from data_extraction_ai.pipeline import ExtractionPipeline
from data_extraction_ai.schemas import Classification, Entity, OCRResult, OCRWord


class FakeOCR:
    def run(self, image):
        return OCRResult(words=[OCRWord(text="Invoice 2024", confidence=0.99, bbox=[0, 0, 10, 10])])


class FakeClassifier:
    def predict(self, text):
        return Classification(label="invoice", score=0.9)


class FakeExtractor:
    def extract(self, text):
        return [Entity(label="DATE", text="2024", start=8, end=12, score=0.8)]


@pytest.fixture
def png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), "white").save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def client_no_models():
    app = create_app(Settings(_env_file=None), ExtractionPipeline(ocr=FakeOCR()))
    with TestClient(app) as c:
        yield c


@pytest.fixture
def client_with_models():
    pipe = ExtractionPipeline(FakeOCR(), FakeClassifier(), FakeExtractor())
    app = create_app(Settings(_env_file=None), pipe)
    with TestClient(app) as c:
        yield c
