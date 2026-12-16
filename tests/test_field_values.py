"""Field label aliases, display cleaning and explicit currency. Test doubles only, no model."""

import json

import pytest
from PIL import Image

from data_extraction_ai.config import Settings
from data_extraction_ai.models.layoutlmv3_extractor import LayoutLMv3EntityExtractor
from data_extraction_ai.pipeline import ExtractionPipeline
from data_extraction_ai.schemas import Entity, OCRResult, OCRWord
from data_extraction_ai.ui import render, service


def entity(label, text, score=0.9, page=1):
    return {"label": label, "text": text, "start": 0, "end": len(text), "score": score, "page": page}


def document():
    return service.Document("inv.png", "inv.png", "PNG", 1)


def textbox_values(fields):
    return [fields[f[1]]["display"] if fields[f[1]] else "" for f in service.FIELDS]


MODEL_LABELS = ["SELLER_WEBSITE", "TOTAL", "TOTAL_WORDS", "INVOICE_DATE", "DUE_DATE", "BUYER",
                "SELLER_NAME", "BILL_TO", "SHIP_TO", "INVOICE_NUMBER"]


def test_model_labels_fill_exactly_the_supported_fields():
    fields = service.extracted_fields([entity(label, f"{label} 1") for label in MODEL_LABELS])
    assert {k for k, v in fields.items() if v} == {
        "invoice_number", "invoice_date", "due_date", "vendor_name", "total_amount"}
    assert fields["subtotal"] is None and fields["tax_amount"] is None


@pytest.mark.parametrize("label,key", [("SELLER_NAME", "vendor_name"), ("B-TOTAL", "total_amount"),
                                       ("VENDOR_NAME", "vendor_name"), ("TOTAL_AMOUNT", "total_amount")])
def test_new_and_old_label_names_map(label, key):
    assert service.extracted_fields([entity(label, "Acme 5")])[key]["value"] == "Acme 5"


def test_mapped_labels_are_not_repeated_under_other_entities():
    html = render.other_entities([entity("SELLER_NAME", "Acme"), entity("TOTAL", "5.00"),
                                  entity("TOTAL_WORDS", "five"), entity("BUYER", "Bob")],
                                 {f[0] for f in service.FIELDS})
    assert "TOTAL_WORDS" in html and "BUYER" in html
    assert "SELLER_NAME" not in html and "<th>TOTAL</th>" not in html


@pytest.mark.parametrize("label,raw,shown", [
    ("TOTAL_AMOUNT", "TOTAL 1089.58 $", "1089.58 $"),
    ("TOTAL_AMOUNT", "BALANCE DUE 1271.76 EUR", "1271.76 EUR"),
    ("TOTAL_AMOUNT", "DUE_AMOUNT 240.38 $", "240.38 $"),
    ("TOTAL_AMOUNT", "TOTAL:-50.00 USD", "-50.00 USD"),
    ("INVOICE_DATE", "Invoice Date 23-Jan-2002", "23-Jan-2002"),
    ("INVOICE_DATE", "Date: 10-Aug-1995", "10-Aug-1995"),
    ("INVOICE_DATE", "InvoiceDate\n10-Aug-1995", "10-Aug-1995"),
    ("DUE_DATE", "Due Date 06-Dec-2018", "06-Dec-2018"),
    ("INVOICE_NUMBER", "Invoice number 2970-559", "2970-559"),
    ("INVOICE_NUMBER", "INVOICE ID INV60995565", "INV60995565"),
    ("INVOICE_NUMBER", "INVOICE # 2780-512", "2780-512"),
    ("INVOICE_NUMBER", "Invoice No. 12", "12"),
])
def test_printed_key_is_trimmed(label, raw, shown):
    assert service.display_value(label, raw) == shown


@pytest.mark.parametrize("label,text", [
    ("TOTAL_AMOUNT", "TOTAL"),               # nothing would be left
    ("TOTAL_AMOUNT", "Totally 5"),           # not the key
    ("TOTAL_AMOUNT", "1089.58 $"),
    ("INVOICE_NUMBER", "INV60995565"),
    ("INVOICE_NUMBER", "NO-123"),
    ("INVOICE_DATE", "23-Jan-2002"),
    ("VENDOR_NAME", "Total Energies 24"),    # vendor names are never trimmed
])
def test_values_without_a_printed_key_are_untouched(label, text):
    assert service.display_value(label, text) == text


@pytest.mark.parametrize("text,currency", [
    ("TOTAL 10.00 USD", "USD"), ("TOTAL 10.00 EUR", "EUR"), ("TOTAL 10.00 $", "$"), ("\u20b9500", "\u20b9"),
    ("TOTAL USD 10 $", "USD"),
    ("TOTAL 10.00", None), ("TOTAL 10.00 EUR (USD 11)", None), ("EUROPE 10", None), ("10 usd", None),
])
def test_currency_only_when_written(text, currency):
    assert service.explicit_currency(text) == currency


def test_json_keeps_raw_text_while_textboxes_show_clean_values():
    entities = [entity("TOTAL", "TOTAL 828.69 EUR", 0.8), entity("DUE_DATE", "Due Date 06-Dec-2018")]
    state = service.RunState(entities=entities)
    fields = service.extracted_fields(entities)
    assert fields["total_amount"]["display"] == "828.69 EUR"

    out = service.result_json(document(), state, service.apply_edits(fields, textbox_values(fields)))
    assert out["fields"]["total_amount"] == {"value": "TOTAL 828.69 EUR", "confidence": 0.8, "page": 1,
                                             "edited": False}
    assert out["fields"]["due_date"]["value"] == "Due Date 06-Dec-2018"
    assert out["fields"]["currency"] == {"value": "EUR", "confidence": None, "page": 1, "edited": False,
                                         "derived_from": "total_amount"}
    assert [e["text"] for e in out["entities"]] == ["TOTAL 828.69 EUR", "Due Date 06-Dec-2018"]
    assert render.field_info(fields["currency"], True) == "Read from the total amount text"
    json.dumps(out)


def test_editing_a_cleaned_value_is_recorded_as_an_edit():
    fields = service.extracted_fields([entity("TOTAL", "TOTAL 828.69 EUR")])
    values = textbox_values(fields)
    keys = [f[1] for f in service.FIELDS]
    values[keys.index("total_amount")] = "900"
    values[keys.index("currency")] = ""
    edited = service.apply_edits(fields, values)
    assert edited["total_amount"]["value"] == "900" and edited["total_amount"]["edited"]
    assert edited["currency"]["value"] == "" and edited["currency"]["edited"]
    assert "derived_from" not in edited["currency"]


def test_currency_is_not_invented_and_a_model_currency_wins():
    assert service.extracted_fields([entity("TOTAL", "TOTAL 828.69")])["currency"] is None
    assert service.extracted_fields([entity("TOTAL_WORDS", "ten USD")])["currency"] is None
    fields = service.extracted_fields([entity("TOTAL", "TOTAL 1 EUR"), entity("CURRENCY", "GBP", 0.7)])
    assert fields["currency"]["value"] == "GBP" and fields["currency"]["confidence"] == 0.7


# ----------------------------------------------------------------- unsupported field status
UNSUPPORTED = "Not supported by this model"


class Labelled:
    """Extractor double that declares its labels and returns one total."""

    def __init__(self, labels):
        self.labels = labels

    def label_names(self):
        return self.labels

    def extract(self, text):
        return [Entity(label="TOTAL", text="5.00", start=0, end=4, score=0.9)]


def bio(names):
    return ["O"] + [f"{p}-{n}" for n in names for p in ("B", "I")]


def test_field_info_status_labels():
    assert render.field_info(None, True, supported=False) == UNSUPPORTED
    assert render.field_info(None, True) == "Not found"
    assert render.field_info(None, False, supported=False) == " "
    edited = {"value": "3", "confidence": None, "page": None, "others": 0, "edited": True}
    assert render.field_info(edited, True, supported=False) == "Edited by you"


def test_only_subtotal_and_tax_missing_from_the_model_are_unsupported():
    assert service.unsupported_fields(Labelled(bio(MODEL_LABELS))) == {"subtotal", "tax_amount"}
    assert service.unsupported_fields(Labelled(bio(MODEL_LABELS + ["SUBTOTAL"]))) == {"tax_amount"}
    assert service.unsupported_fields(Labelled(bio(["SUBTOTAL", "TAX_AMOUNT"]))) == set()
    # no model, or a model that does not declare labels: behaviour is unchanged
    assert service.unsupported_fields(None) == service.unsupported_fields(object()) == set()
    assert service.unsupported_fields(Labelled([])) == set()


def test_layoutlmv3_labels_are_read_from_config(tmp_path):
    for name in ("model.safetensors", "processor_config.json", "tokenizer_config.json", "tokenizer.json"):
        (tmp_path / name).write_text("{}")
    (tmp_path / "deai_preprocessing.json").write_text('{"box_granularity": "line"}')
    (tmp_path / "config.json").write_text(json.dumps(
        {"model_type": "layoutlmv3", "id2label": dict(enumerate(bio(MODEL_LABELS)))}))
    extractor = LayoutLMv3EntityExtractor(tmp_path)
    assert service.unsupported_fields(extractor) == {"subtotal", "tax_amount"}
    assert extractor._model is None  # the weights were not loaded


@pytest.mark.parametrize("labels,status", [(bio(MODEL_LABELS), UNSUPPORTED), ([], "Not found")])
def test_workspace_textboxes_show_the_status_after_a_run_and_an_edit(tmp_path, labels, status):
    pytest.importorskip("gradio")
    from data_extraction_ai.ui.app import build_ui

    class OCR:
        def run(self, image):
            return OCRResult(words=[OCRWord(text="5.00", confidence=0.9, bbox=[0, 0, 1, 1])])

    demo = build_ui(ExtractionPipeline(OCR(), None, Labelled(labels)), Settings(_env_file=None))
    fns = {f.fn.__name__: f.fn for f in demo.fns.values() if f.fn is not None}
    path = tmp_path / "inv.png"
    Image.new("RGB", (40, 40), "white").save(path)
    state = {"docs": {}, "selected": None, "page": 0, "zoom": 100, "results": {}}
    fns["add_files"]([str(path)], state)

    keys = [f[1] for f in service.FIELDS]
    final = list(fns["extract"](state))[-1]
    boxes = dict(zip(keys, final[-len(keys):]))
    assert boxes["subtotal"]["info"] == boxes["tax_amount"]["info"] == status
    assert boxes["vendor_name"]["info"] == "Not found"

    edited = fns["edit"](state, *[boxes[k]["value"] for k in keys])
    infos = dict(zip(keys, edited[-len(keys):]))
    assert infos["subtotal"]["info"] == infos["tax_amount"]["info"] == status
    assert infos["vendor_name"]["info"] == "Not found"
