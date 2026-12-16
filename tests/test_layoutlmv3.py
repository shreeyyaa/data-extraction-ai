"""PaddleOCR 3.x wrapper and LayoutLMv3 adapter tests.

Everything model- or OCR-shaped here is a test double: no real extraction result is produced
or claimed. The fake processor/model exercise the adapter's alignment logic only.
"""

import json
import sys
import types

import numpy as np
import pytest
from PIL import Image

from data_extraction_ai.config import Settings
from data_extraction_ai.models import EntityExtractor
from data_extraction_ai.models import layoutlmv3_extractor as lx
from data_extraction_ai.models.factory import load_entity_extractor
from data_extraction_ai.models.layout import PreprocessingConfig, normalize_box, words_from_ocr
from data_extraction_ai.ocr.paddle_engine import PaddleOCREngine, parse_result
from data_extraction_ai.pipeline import ExtractionPipeline
from data_extraction_ai.schemas import OCRResult, OCRWord

LABELS = ["O", "B-VENDOR_NAME", "I-VENDOR_NAME", "B-TOTAL_AMOUNT", "I-TOTAL_AMOUNT"]


def ocr_result(*lines):
    return OCRResult(words=[OCRWord(text=t, confidence=0.9, bbox=list(b)) for t, b in lines])


SAMPLE = ocr_result(("Acme  Corp", (10, 20, 110, 40)), ("TOTAL 10.00", (10, 100, 120, 120)))


# ----------------------------------------------------------------- PaddleOCR 3.x
def paddle_payload():
    return {"rec_texts": ["second line", "first"], "rec_scores": np.array([0.5, 0.9]),
            "rec_polys": [np.array([[5, 50], [60, 48], [61, 70], [6, 72]]),
                          np.array([[1, 2], [3, 2], [3, 4], [1, 4]])]}


def test_parse_result_keeps_ocr_order_and_boxes_the_polygon():
    words = parse_result(paddle_payload())
    assert [w.text for w in words] == ["second line", "first"]  # never re-sorted
    assert words[0].bbox == [5, 48, 61, 72] and words[1].confidence == 0.9


def test_parse_result_accepts_json_payload_and_rejects_ragged():
    class R(dict):
        json = {"res": {"rec_texts": ["a"], "rec_scores": [1.0], "rec_polys": [[[0, 0], [1, 1]]]}}

    assert parse_result(R())[0].text == "a"
    with pytest.raises(ValueError):
        parse_result({"rec_texts": ["a"], "rec_scores": [], "rec_polys": []})


def test_engine_uses_only_paddleocr_3_arguments(monkeypatch):
    seen = {}

    class FakePaddle:
        def __init__(self, **kw):
            seen["init"] = kw

        def predict(self, array):
            seen["pixel"] = array[0, 0].tolist()
            return [paddle_payload()]

    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=FakePaddle))
    out = PaddleOCREngine(use_gpu=False).run(Image.new("RGB", (4, 4), (10, 20, 30)))
    assert len(out.words) == 2 and seen["pixel"] == [30, 20, 10]  # RGB -> BGR
    kw = seen["init"]
    assert kw["device"] == "cpu" and kw["ocr_version"] == "PP-OCRv5"
    assert not {"use_gpu", "show_log", "use_angle_cls"} & set(kw)  # removed in 3.x
    assert kw["use_doc_unwarping"] is False and kw["use_doc_orientation_classify"] is False


def test_engine_without_paddleocr_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "paddleocr", None)
    with pytest.raises(RuntimeError, match="requirements-ml"):
        PaddleOCREngine().run(Image.new("RGB", (4, 4)))


# ----------------------------------------------------------------- preprocessing
def test_words_keep_order_and_offsets_match_ocr_text():
    words = words_from_ocr(SAMPLE, "line")
    assert [w.text for w in words] == ["Acme", "Corp", "TOTAL", "10.00"]
    assert all(SAMPLE.text[w.start:w.end] == w.text for w in words)
    assert words[0].box == words[1].box == (10, 20, 110, 40)


def test_word_granularity_splits_the_line_box_by_characters():
    words = words_from_ocr(SAMPLE, "word")
    assert words[0].box == (10, 20, 50, 40) and words[1].box == (70, 20, 110, 40)


def test_normalize_box_scales_and_clamps():
    assert normalize_box((0, 0, 595, 841), 595, 841) == [0, 0, 1000, 1000]
    assert normalize_box((-5, 421, 300, 2000), 600, 842) == [0, 500, 500, 1000]
    with pytest.raises(ValueError):
        normalize_box((0, 0, 1, 1), 0, 10)


@pytest.mark.parametrize("data,match", [
    ({"box_granularity": "block"}, "box_granularity"),
    ({"box_granularity": "line", "max_length": 4096}, "max_length"),
    ({"box_granularity": "line", "typo": 1}, "unknown keys"),
])
def test_preprocessing_file_is_validated(tmp_path, data, match):
    (tmp_path / "deai_preprocessing.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match=match):
        PreprocessingConfig.load(tmp_path)


# ----------------------------------------------------------------- model directory
def model_dir(tmp_path, model_type="layoutlmv3", preprocessing=True):
    d = tmp_path / "model"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": model_type}))
    for name in ("model.safetensors", "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json"):
        (d / name).write_bytes(b"test double, not a model")
    if preprocessing:
        (d / "deai_preprocessing.json").write_text('{"box_granularity": "line", "max_length": 16}')
    return d


def test_factory_picks_the_adapter_by_architecture(tmp_path):
    layout = load_entity_extractor(model_dir(tmp_path))
    assert isinstance(layout, lx.LayoutLMv3EntityExtractor) and layout.preprocessing.max_length == 16
    (tmp_path / "b").mkdir()
    assert isinstance(load_entity_extractor(model_dir(tmp_path / "b", "bert")), EntityExtractor)


def test_missing_files_are_listed(tmp_path):
    d = model_dir(tmp_path)
    (d / "model.safetensors").unlink()
    (d / "preprocessor_config.json").unlink()
    with pytest.raises(FileNotFoundError, match="model.safetensors.*preprocessor_config.json"):
        lx.LayoutLMv3EntityExtractor(d)


def test_missing_preprocessing_file_is_refused_not_guessed(tmp_path):
    with pytest.raises(FileNotFoundError, match="deai_preprocessing.json is missing"):
        lx.LayoutLMv3EntityExtractor(model_dir(tmp_path, preprocessing=False))


def test_labels_must_be_real_bio_names():
    assert lx.check_labels({"1": "B-X", "0": "O"}) == ["O", "B-X"]
    with pytest.raises(ValueError, match="no real label names"):
        lx.check_labels({0: "LABEL_0", 1: "LABEL_1"})
    with pytest.raises(ValueError, match="BIO"):
        lx.check_labels({0: "O", 1: "TOTAL"})


def test_configured_path_reaches_the_pipeline(tmp_path):
    s = Settings(_env_file=None, ner_path=model_dir(tmp_path))
    pipe = ExtractionPipeline.from_settings(s)
    assert isinstance(pipe.extractor, lx.LayoutLMv3EntityExtractor) and pipe.ocr.ocr_version == "PP-OCRv5"


# ----------------------------------------------------------------- adapter alignment (fake processor/model)
class Encoding(dict):
    def __init__(self, word_ids):
        super().__init__(input_ids=[word_ids])
        self._word_ids = word_ids

    def word_ids(self, batch=0):
        return self._word_ids


class Processor:
    """Gives every word two sub-tokens, plus special tokens; truncates like the real one."""

    def __call__(self, image, words, boxes, truncation, max_length, return_tensors):
        self.seen = {"words": words, "boxes": boxes, "size": image.size, "max_length": max_length}
        ids = [w for i in range(len(words)) for w in (i, i)]
        return Encoding([None] + ids[: max_length - 2] + [None])


class Model:
    """Predicts `plan[word]` on the first sub-token and junk on the second (must be ignored)."""

    config = types.SimpleNamespace(id2label=dict(enumerate(LABELS)))

    def __init__(self, plan):
        self.plan = plan

    def __call__(self, input_ids):
        rows, seen = [], set()
        for wid in input_ids[0]:
            row = [0.0] * len(LABELS)
            if wid is not None:
                label = "B-TOTAL_AMOUNT" if wid in seen else self.plan.get(wid, "O")
                seen.add(wid)
                row[LABELS.index(label)] = 8.0
            rows.append(row)
        return types.SimpleNamespace(logits=[np.array(rows)])


def adapter(tmp_path, plan, max_length=16):
    d = model_dir(tmp_path)
    (d / "deai_preprocessing.json").write_text(json.dumps({"box_granularity": "line", "max_length": max_length}))
    ex = lx.LayoutLMv3EntityExtractor(d, device="cpu")
    ex._processor, ex._model = Processor(), Model(plan)
    return ex


def test_predictions_map_back_to_words_and_offsets(tmp_path):
    ex = adapter(tmp_path, {0: "B-VENDOR_NAME", 1: "I-VENDOR_NAME", 3: "B-TOTAL_AMOUNT"})
    ents = ex.extract_from_layout(Image.new("RGB", (200, 200)), SAMPLE)
    assert [(e.label, e.text) for e in ents] == [("VENDOR_NAME", "Acme  Corp"), ("TOTAL_AMOUNT", "10.00")]
    assert all(SAMPLE.text[e.start:e.end] == e.text and e.score > 0.99 for e in ents)
    assert ex._processor.seen["words"] == ["Acme", "Corp", "TOTAL", "10.00"]
    assert ex._processor.seen["boxes"][0] == [50, 100, 550, 200] and ex._processor.seen["size"] == (200, 200)


def test_truncated_words_are_not_labelled(tmp_path, caplog):
    ex = adapter(tmp_path, {0: "B-VENDOR_NAME", 3: "B-TOTAL_AMOUNT"}, max_length=8)
    ents = ex.extract_from_layout(Image.new("RGB", (200, 200)), SAMPLE)
    assert [e.label for e in ents] == ["VENDOR_NAME"] and "1 of 4 words" in caplog.text


def test_empty_page_never_loads_the_model(tmp_path):
    ex = lx.LayoutLMv3EntityExtractor(model_dir(tmp_path))
    assert ex.extract_from_layout(Image.new("RGB", (5, 5)), OCRResult()) == []


# ----------------------------------------------------------------- pipeline / API / UI contracts
class FixedOCR:
    def run(self, image):
        return SAMPLE


def test_pipeline_passes_image_and_boxes_to_layout_models(tmp_path):
    pipe = ExtractionPipeline(FixedOCR(), extractor=adapter(tmp_path, {3: "B-TOTAL_AMOUNT"}))
    out = pipe.run(Image.new("RGB", (200, 200)))
    assert out.text == SAMPLE.text and [e.text for e in out.entities] == ["10.00"]
    assert set(out.model_dump()) == {"text", "document_type", "entities"}  # API contract unchanged


def test_text_only_models_still_receive_text():
    class TextModel:
        def extract(self, text):
            self.text = text
            return []

    model = TextModel()
    ExtractionPipeline(FixedOCR(), extractor=model).run(Image.new("RGB", (5, 5)))
    assert model.text == SAMPLE.text


# ----------------------------------------------------------------- workspace runner (ui/service.py)
class PagedOCR:
    """Returns a different result per page and remembers the image it was given."""

    def __init__(self, *results):
        self.results, self.images = list(results), []

    def run(self, image):
        self.images.append(image)
        return self.results[len(self.images) - 1]


def workspace_run(pipe, path):
    from data_extraction_ai.ui import service

    doc = service.inspect_document(str(path), 10)
    return service, list(service.run_extraction(pipe, doc))[-1]


def test_workspace_passes_page_image_and_boxes_to_layoutlmv3(tmp_path):
    Image.new("RGB", (200, 200)).save(tmp_path / "a.png")
    ocr = PagedOCR(SAMPLE)
    ex = adapter(tmp_path, {0: "B-VENDOR_NAME", 1: "I-VENDOR_NAME", 3: "B-TOTAL_AMOUNT"})
    pipe = ExtractionPipeline(ocr, extractor=ex)
    service, final = workspace_run(pipe, tmp_path / "a.png")
    assert final.stages["ner"][0] == service.COMPLETED and not final.errors
    assert ex._processor.seen["size"] == ocr.images[0].size == (200, 200)  # the very image OCR saw
    assert ex._processor.seen["boxes"][0] == [50, 100, 550, 200]
    assert [(e["label"], e["text"], e["page"]) for e in final.entities] == [
        ("VENDOR_NAME", "Acme  Corp", 1), ("TOTAL_AMOUNT", "10.00", 1)]
    # same entities as the API path
    api = ExtractionPipeline(PagedOCR(SAMPLE), extractor=ex).run(Image.new("RGB", (200, 200)))
    assert [{k: v for k, v in e.items() if k != "page"} for e in final.entities] == [
        e.model_dump() for e in api.entities]


def test_workspace_keeps_each_pdf_page_with_its_own_boxes(tmp_path):
    pytest.importorskip("pypdfium2")
    pages = [Image.new("RGB", (100, 140), "white"), Image.new("RGB", (200, 140), "white")]
    pages[0].save(tmp_path / "d.pdf", save_all=True, append_images=pages[1:])
    blank, second = OCRResult(), ocr_result(("TOTAL 7.00", (0, 0, 100, 20)))
    vendor_page = ocr_result(("Acme", (0, 0, 50, 20)))
    for results, expected in (((second, vendor_page), [1, 2]), ((blank, second), [2])):
        sub = tmp_path / str(len(expected))
        sub.mkdir()
        ocr = PagedOCR(*results)
        ex = adapter(sub, {1: "B-TOTAL_AMOUNT", 0: "B-VENDOR_NAME"})
        _, final = workspace_run(ExtractionPipeline(ocr, extractor=ex), tmp_path / "d.pdf")
        assert sorted({e["page"] for e in final.entities}) == expected
        assert ex._processor.seen["size"] == ocr.images[-1].size  # last call used the last page's image


def test_workspace_bert_path_still_receives_text_only(tmp_path):
    class BertLike:
        def __init__(self):
            self.calls = []

        def extract(self, text):  # the existing EntityExtractor signature
            self.calls.append(text)
            return []

    Image.new("RGB", (50, 50)).save(tmp_path / "a.png")
    model = BertLike()
    service, final = workspace_run(ExtractionPipeline(PagedOCR(SAMPLE), extractor=model), tmp_path / "a.png")
    assert model.calls == [SAMPLE.text] and final.stages["ner"][0] == service.COMPLETED
    assert set(service.result_json(service.inspect_document(str(tmp_path / "a.png"), 10), final)) == {
        "document", "status", "document_type", "fields", "entities", "text", "errors"}
