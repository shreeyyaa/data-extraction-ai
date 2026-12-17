"""Workspace UI tests. Fake OCR/model objects stand in for the real backend (test doubles only)."""

import json
import re
from pathlib import Path

import pytest
from PIL import Image

from data_extraction_ai.config import Settings
from data_extraction_ai.pipeline import ExtractionPipeline
from data_extraction_ai.schemas import Classification, Entity, OCRResult, OCRWord
from data_extraction_ai.ui import render, service


class OCR:
    def __init__(self, text="Invoice 77 Total 10.00 USD"):
        self.text, self.calls = text, 0

    def run(self, image):
        self.calls += 1
        words = [OCRWord(text=self.text, confidence=0.9, bbox=[0, 0, 1, 1])] if self.text else []
        return OCRResult(words=words)


class Classifier:
    def predict(self, text):
        return Classification(label="invoice", score=0.91)


class Extractor:
    def extract(self, text):
        def ent(label, value, score):
            i = text.index(value)
            return Entity(label=label, text=value, start=i, end=i + len(value), score=score)

        return [ent("INVOICE_NUMBER", "77", 0.98), ent("TOTAL_AMOUNT", "10.00", 0.87),
                ent("CURRENCY", "USD", 0.75), ent("GSTIN", "Invoice", 0.5)]


class Boom:
    def run(self, image):
        raise RuntimeError("paddleocr is not installed <b>")

    def predict(self, text):
        raise RuntimeError("bad checkpoint")

    extract = predict


def make_image(path: Path, fmt="PNG") -> str:
    Image.new("RGB", (120, 80), "white").save(path, format=fmt)
    return str(path)


def make_pdf(path: Path, pages=2) -> str:
    ims = [Image.new("RGB", (100, 140), "white") for _ in range(pages)]
    ims[0].save(path, format="PDF", save_all=True, append_images=ims[1:])
    return str(path)


def run_all(pipeline, doc):
    """Collect (stage statuses) after each yield, plus the final state."""
    seen, last = [], None
    for st in service.run_extraction(pipeline, doc):
        seen.append({k: v[0] for k, v in st.stages.items()})
        last = st
    return seen, last


# ----------------------------------------------------------------- file validation
def test_accepts_png_jpg_jpeg(tmp_path):
    for name, fmt, kind in (("a.png", "PNG", "PNG"), ("b.jpg", "JPEG", "JPEG"), ("c.JPEG", "JPEG", "JPEG")):
        doc = service.inspect_document(make_image(tmp_path / name, fmt), 10)
        assert (doc.kind, doc.pages, doc.name) == (kind, 1, name)


def test_accepts_multi_page_pdf_and_renders_pages(tmp_path):
    pytest.importorskip("pypdfium2")
    doc = service.inspect_document(make_pdf(tmp_path / "d.pdf", 3), 10)
    assert (doc.kind, doc.pages) == ("PDF", 3)
    assert service.load_page(doc, 2, dpi=72).size == (100, 140)
    with pytest.raises(IndexError):
        service.load_page(doc, 3)


@pytest.mark.parametrize("name,content,match", [
    ("a.txt", b"hello", "Unsupported"),
    ("a.png", b"", "empty"),
    ("a.png", b"not an image", "not a readable image"),
    ("a.pdf", b"%PDF-1.4 broken", "cannot be opened"),
])
def test_rejects_invalid_files(tmp_path, name, content, match):
    if name.endswith(".pdf"):
        pytest.importorskip("pypdfium2")
    p = tmp_path / name
    p.write_bytes(content)
    with pytest.raises(service.DocumentError, match=match):
        service.inspect_document(str(p), 10)


def test_rejects_wrong_content_oversize_and_too_many_pages(tmp_path):
    gif = tmp_path / "x.png"
    Image.new("RGB", (5, 5)).save(gif, format="GIF")
    with pytest.raises(service.DocumentError, match="content is GIF"):
        service.inspect_document(str(gif), 10)
    big = tmp_path / "big.png"
    big.write_bytes(b"0" * (1024 * 1024 + 1))
    with pytest.raises(service.DocumentError, match="1 MB limit"):
        service.inspect_document(str(big), 1)
    pytest.importorskip("pypdfium2")
    with pytest.raises(service.DocumentError, match="limit is"):
        service.inspect_document(make_pdf(tmp_path / "long.pdf", service.MAX_PAGES + 1), 10)


# ----------------------------------------------------------------- staged extraction
@pytest.fixture
def doc(tmp_path):
    return service.inspect_document(make_image(tmp_path / "inv.png"), 10)


def test_stages_progress_in_order_and_match_the_pipeline(doc):
    pipe = ExtractionPipeline(OCR(), Classifier(), Extractor())
    seen, st = run_all(pipe, doc)
    for key in ("input", "ocr", "classifier", "ner"):
        statuses = [s[key] for s in seen]
        assert service.PROCESSING in statuses and statuses[-1] == service.COMPLETED
        assert statuses.index(service.PROCESSING) < statuses.index(service.COMPLETED)
    assert seen[-1]["structured"] == service.COMPLETED and st.done
    # identical output to ExtractionPipeline.run on the same input
    direct = pipe.run(service.load_page(doc, 0))
    assert st.text == direct.text and st.document_type == direct.document_type.model_dump()
    assert [{k: v for k, v in e.items() if k != "page"} for e in st.entities] == [e.model_dump() for e in direct.entities]


def test_without_models_only_ocr_runs_and_nothing_is_invented(doc):
    _, st = run_all(ExtractionPipeline(OCR()), doc)
    assert st.stages["ocr"][0] == service.COMPLETED
    assert st.stages["classifier"] == (service.WAITING, "Not run: model not configured")
    assert st.stages["ner"][0] == st.stages["structured"][0] == service.WAITING
    out = service.result_json(doc, st)
    assert out["document_type"] is None and out["entities"] == []
    assert all(v is None for v in out["fields"].values())


def test_ocr_failure_stops_the_run(doc):
    _, st = run_all(ExtractionPipeline(Boom(), Classifier(), Extractor()), doc)
    assert st.stages["ocr"][0] == service.FAILED and st.stages["classifier"][0] == service.WAITING
    assert st.done and "paddleocr is not installed" in st.errors[0]


def test_classifier_failure_does_not_hide_entities(doc):
    _, st = run_all(ExtractionPipeline(OCR(), Boom(), Extractor()), doc)
    assert st.stages["classifier"][0] == service.FAILED and st.stages["ner"][0] == service.COMPLETED
    assert st.stages["structured"][0] == service.COMPLETED and st.document_type is None


def test_blank_page_does_not_call_models(doc):
    _, st = run_all(ExtractionPipeline(OCR(""), Boom(), Boom()), doc)
    assert not st.errors and st.stages["ner"] == (service.WAITING, "Not run: no text found")


def test_pdf_runs_ocr_on_every_page(tmp_path):
    pytest.importorskip("pypdfium2")
    d = service.inspect_document(make_pdf(tmp_path / "d.pdf", 2), 10)
    ocr = OCR()
    _, st = run_all(ExtractionPipeline(ocr, Classifier(), Extractor()), d)
    assert ocr.calls == 2 and len(st.pages) == 2
    assert {e["page"] for e in st.entities} == {1, 2}
    assert service.extracted_fields(st.entities)["total_amount"]["others"] == 1


# ----------------------------------------------------------------- results and editing
def test_fields_confidence_and_edits(doc):
    _, st = run_all(ExtractionPipeline(OCR(), Classifier(), Extractor()), doc)
    fields = service.extracted_fields(st.entities)
    assert fields["invoice_number"]["value"] == "77" and fields["vendor_name"] is None
    values = [fields[f[1]]["value"] if fields[f[1]] else "" for f in service.FIELDS]
    values[[f[1] for f in service.FIELDS].index("total_amount")] = "12.00"
    values[[f[1] for f in service.FIELDS].index("vendor_name")] = "Typed Ltd"
    edited = service.apply_edits(fields, values)
    assert edited["total_amount"] == {"value": "12.00", "confidence": None, "page": 1, "others": 0, "edited": True}
    assert edited["vendor_name"]["edited"] and edited["vendor_name"]["confidence"] is None
    assert edited["invoice_number"]["confidence"] == 0.98 and not edited["invoice_number"]["edited"]
    assert render.field_info(edited["total_amount"], True) == "Edited by you"
    assert render.field_info(edited["invoice_number"], True) == "Confidence 98.0%"
    assert render.field_info(None, True) == "Not found"
    out = service.result_json(doc, st, edited)
    assert out["fields"]["total_amount"]["value"] == "12.00"
    assert out["entities"][1]["text"] == "10.00"  # raw model output is never rewritten


def test_html_is_escaped():
    assert "<b>" not in render.notice("error", ["<b>x</b>"])
    assert "<script>" not in render.doc_meta("<script>.png", "PNG", 1, 0)
    html = render.pipeline({"ocr": (service.FAILED, "<img onerror=1>")})
    assert "<img onerror" not in html and "Failed" in html


def test_header_reports_real_model_status():
    off = service.model_status(ExtractionPipeline(OCR()))
    assert off == {"ocr": True, "classifier": False, "ner": False}
    assert "Not configured" in render.header(off) and "Dashboard" not in render.header(off)


# ----------------------------------------------------------------- Gradio handlers
@pytest.fixture
def ui():
    pytest.importorskip("gradio")
    from data_extraction_ai.ui.app import build_ui

    def build(pipeline):
        demo = build_ui(pipeline, Settings(_env_file=None))
        fns = {}
        for f in demo.fns.values():
            if f.fn is not None:
                fns.setdefault(f.fn.__name__, f.fn)
        return demo, fns

    return build


def _state():
    return {"docs": {}, "selected": None, "page": 0, "zoom": 100, "results": {}}


def test_ui_layout_is_the_workspace(ui):
    demo, _ = ui(ExtractionPipeline(OCR()))
    text = json.dumps(demo.get_config_file(), default=str)
    for needed in ("Start Extraction", "Clear workspace", "Browse Files", "Raw OCR Text", "Structured JSON",
                   "Copy JSON", "Download JSON", "Invoice Number", "Total Amount", "AI Processing Pipeline"):
        assert needed in text
    assert "Dashboard" not in text


def test_ui_upload_extract_edit_download_and_reset(ui, tmp_path):
    demo, fns = ui(ExtractionPipeline(OCR(), Classifier(), Extractor()))
    state = _state()
    fns["add_files"]([make_image(tmp_path / "inv.png")], state)
    assert state["selected"] and len(state["docs"]) == 1

    outputs = list(fns["extract"](state))
    assert len(outputs) > 3  # real intermediate stage updates were streamed
    final = outputs[-1]
    state, pipeline_html, _, doctype, others, raw, payload, copy_btn, download, *fields = final
    data = json.loads(payload)
    assert data["fields"]["total_amount"]["value"] == "10.00" and "invoice" in doctype and "GSTIN" in others
    assert raw == "Invoice 77 Total 10.00 USD" and copy_btn["interactive"]
    saved = Path(download["value"])
    assert saved.name == "inv.extraction.json" and json.loads(saved.read_text(encoding="utf-8")) == data
    values = [f["value"] for f in fields]

    values[0] = "88"
    state, payload, download, *_ = fns["edit"](state, *values)
    assert json.loads(payload)["fields"]["invoice_number"] == {"value": "88", "confidence": None, "page": 1,
                                                              "edited": True}
    assert json.loads(Path(download["value"]).read_text(encoding="utf-8")) == json.loads(payload)

    cleared = fns["reset"]()
    assert cleared[0]["docs"] == {} and cleared[0]["results"] == {}


def test_ui_rejects_invalid_upload_and_keeps_valid_ones(ui, tmp_path):
    demo, fns = ui(ExtractionPipeline(OCR()))
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"nope")
    state = _state()
    out = fns["add_files"]([str(bad), make_image(tmp_path / "ok.png")], state)
    assert [d.name for d in state["docs"].values()] == ["ok.png"]
    assert "bad.png" in out[-1] and "not a readable image" in out[-1]


def test_ui_backend_error_is_shown_not_replaced_by_fake_results(ui, tmp_path):
    demo, fns = ui(ExtractionPipeline(Boom()))
    state = _state()
    fns["add_files"]([make_image(tmp_path / "inv.png")], state)
    final = list(fns["extract"](state))[-1]
    _, pipeline_html, notice, _, _, raw, payload, *_rest = final
    assert "Failed" in pipeline_html and "OCR failed" in notice and raw == ""
    assert all(v is None for v in json.loads(payload)["fields"].values())


def test_app_entrypoint_launch_arguments():
    pytest.importorskip("gradio")
    from data_extraction_ai.ui.app import launch_kwargs

    kw = launch_kwargs(Settings(_env_file=None))
    assert kw["max_file_size"] == "10mb" and "--teal" in kw["css"] and "violet" not in kw["css"] and "theme" in kw


@pytest.mark.parametrize("with_classifier", [False, True])
def test_no_classifier_in_the_rendered_ui(ui, tmp_path, with_classifier):
    """What the browser is served (the built Gradio config) and every streamed pipeline update."""
    pipe = ExtractionPipeline(OCR(), Classifier() if with_classifier else None, Extractor())
    demo, fns = ui(pipe)
    served = json.dumps(demo.get_config_file(), default=str)
    assert "Classifier" not in served and "BERT Classifier" not in served
    for shown in ("Document Input", "PaddleOCR", "BERT NER", "Structured Data"):
        assert shown in served
    state = _state()
    fns["add_files"]([make_image(tmp_path / "inv.png")], state)
    for out in fns["extract"](state):
        assert "Classifier" not in out[1] and out[1].count("data-stage") == 4


def test_header_and_pipeline_html_have_no_classifier():
    header = render.header({"ocr": True, "classifier": False, "ner": True})
    assert "Classifier" not in header and len(re.findall(r'class="pill ', header)) == 2
    html = render.pipeline(service.RunState().stages)
    assert "Classifier" not in html
    assert re.findall(r'data-stage="(\w+)"', html) == ["input", "ocr", "ner", "structured"]
