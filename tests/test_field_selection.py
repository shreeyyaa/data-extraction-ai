"""Which entity becomes each UI field. Regression tests for a real invoice (INV/26-27/0014).

Entities are the real model output for that invoice, in reading order. No model runs here.
"""

import json

import pytest
from PIL import Image

from data_extraction_ai.config import Settings
from data_extraction_ai.pipeline import ExtractionPipeline
from data_extraction_ai.schemas import Entity, OCRResult, OCRWord
from data_extraction_ai.ui import service


def ent(label, text, score, page=1):
    return {"label": label, "text": text, "start": 0, "end": len(text), "score": score, "page": page}


REAL_INVOICE = [
    ent("SELLER_NAME", "Acme Corp", 0.806),
    ent("SELLER_NAME", "Ramesh Jadhav", 0.801),
    ent("INVOICE_NUMBER", "Invoice INV/26-27/0014", 0.633),
    ent("INVOICE_DATE", "Invoice Date", 0.926),            # the printed key, labelled by the model
    ent("DUE_DATE", "Due Date", 0.872),                    # the printed key
    ent("INVOICE_NUMBER", "Reference", 0.419),
    ent("INVOICE_DATE", "09/14/2026", 0.978),
    ent("DUE_DATE", "10/14/2026", 0.954),
    ent("INVOICE_NUMBER", "STU20260142", 0.320),
    ent("TOTAL", "Total\n61,500.00", 0.729),
    ent("INVOICE_DATE", "Paid on 09/14/2026", 0.688),
    ent("TOTAL", "Amount Due\n30,750.00", 0.920),          # higher confidence than the real total
    ent("TOTAL", "Total amount in words:", 0.529),
    ent("TOTAL_WORDS", "Sixty-One Thousand Five Hundred Rupees", 0.861),
]


def shown(entities, key):
    f = service.extracted_fields(entities)[key]
    return None if f is None else f["display"]


# ----------------------------------------------------------------- the provided invoice
def test_real_invoice_fields():
    fields = service.extracted_fields(REAL_INVOICE)
    assert {k: (v and v["display"]) for k, v in fields.items()} == {
        "invoice_number": "INV/26-27/0014",
        "invoice_date": "09/14/2026",
        "vendor_name": "Acme Corp",
        "due_date": "10/14/2026",
        "subtotal": None,
        "tax_amount": None,
        "total_amount": "61,500.00",
        "currency": "INR",  # from the amount in words: the OCR drops the rupee sign
    }


def test_real_invoice_json_keeps_raw_text_and_confidence_of_the_chosen_entity():
    doc = service.Document("INV_26-27_0014.pdf", "INV_26-27_0014.pdf", "PDF", 1)
    state = service.RunState(entities=REAL_INVOICE)
    out = service.result_json(doc, state)
    assert out["fields"]["invoice_number"] == {"value": "Invoice INV/26-27/0014", "confidence": 0.633,
                                               "page": 1, "edited": False}
    assert out["fields"]["invoice_date"]["value"] == "09/14/2026"
    assert out["fields"]["invoice_date"]["confidence"] == 0.978
    assert out["fields"]["due_date"]["value"] == "10/14/2026"
    assert out["fields"]["total_amount"]["value"] == "Total\n61,500.00"
    assert len(out["entities"]) == len(REAL_INVOICE)  # raw entities are never filtered or rewritten


def test_the_key_is_never_shown_as_the_date_even_though_it_comes_first_and_scores_lower():
    fields = service.extracted_fields(REAL_INVOICE)
    assert fields["invoice_date"]["confidence"] == 0.978 and fields["invoice_date"]["others"] == 2
    assert fields["due_date"]["display"] == "10/14/2026" and fields["due_date"]["others"] == 1


# ----------------------------------------------------------------- not chosen by confidence
def test_a_lower_confidence_valid_value_beats_a_higher_confidence_label():
    entities = [ent("INVOICE_DATE", "Invoice Date", 0.99), ent("INVOICE_DATE", "09/14/2026", 0.40)]
    assert shown(entities, "invoice_date") == "09/14/2026"


def test_the_earliest_valid_value_wins_not_the_most_confident():
    entities = [ent("INVOICE_DATE", "09/14/2026", 0.50), ent("INVOICE_DATE", "10/01/2026", 0.99)]
    assert shown(entities, "invoice_date") == "09/14/2026"


def test_a_label_with_no_value_leaves_the_field_empty():
    for label, key, text in (("INVOICE_DATE", "invoice_date", "Invoice Date"), ("DUE_DATE", "due_date", "Due Date"),
                             ("INVOICE_NUMBER", "invoice_number", "Reference"), ("TOTAL", "total_amount", "Total")):
        assert service.extracted_fields([ent(label, text, 0.99)])[key] is None


# ----------------------------------------------------------------- date formats
@pytest.mark.parametrize("text", [
    "09/14/2026", "14/09/2026", "14-09-2026", "09-14-2026", "9/4/26", "14.09.2026", "2026-09-14",
    "23-Jan-2002", "23 Jan 2002", "5 September 2026", "Sep 14, 2026", "January 5th, 2026", "Invoice Date 09/14/2026",
    "Date: 14-09-2026", "Due Date\n10/14/2026",
])
def test_common_date_formats_are_accepted(text):
    key = "due_date" if text.startswith("Due") else "invoice_date"
    label = "DUE_DATE" if key == "due_date" else "INVOICE_DATE"
    assert service.is_date(service.display_value(label, text)), text
    assert service.candidate_rank(label, text) == 0


@pytest.mark.parametrize("text", ["Invoice Date", "Due Date", "Paid on 09/14/2026", "13/14/2026", "00/10/2026",
                                  "61,500.00", "2026", "Reference STU20260142", ""])
def test_non_dates_are_not_valid_dates(text):
    assert not service.is_date(service.display_value("INVOICE_DATE", text))


def test_a_date_value_is_trimmed_for_display_only():
    f = service.extracted_fields([ent("DUE_DATE", "Due Date 10/14/2026", 0.9)])["due_date"]
    assert (f["display"], f["value"]) == ("10/14/2026", "Due Date 10/14/2026")


# ----------------------------------------------------------------- invoice number
@pytest.mark.parametrize("raw,shown_value", [
    ("Invoice INV/26-27/0014", "INV/26-27/0014"),
    ("INVOICE INV/26-27/0014", "INV/26-27/0014"),
    ("Invoice 2970-559", "2970-559"),
    ("Invoice: INV-7", "INV-7"),
    ("Invoice number 2970-559", "2970-559"),     # earlier keys still work
    ("INVOICE ID INV60995565", "INV60995565"),
    ("INVOICE # 2780-512", "2780-512"),
    ("Invoice No. 12", "12"),
])
def test_standalone_invoice_prefix_is_removed(raw, shown_value):
    assert service.display_value("INVOICE_NUMBER", raw) == shown_value


@pytest.mark.parametrize("text", ["INV/26-27/0014", "Invoices 12", "InvoiceX", "Invoice"])
def test_other_invoice_number_text_is_left_alone(text):
    assert service.display_value("INVOICE_NUMBER", text) == text


# ----------------------------------------------------------------- total amount
def test_amount_due_is_not_the_total_even_with_higher_confidence_and_earlier_position():
    entities = [ent("TOTAL", "Amount Due\n30,750.00", 0.99), ent("TOTAL", "Total\n61,500.00", 0.50)]
    assert shown(entities, "total_amount") == "61,500.00"


def test_the_first_valid_total_in_reading_order_is_kept():
    entities = [ent("TOTAL", "TOTAL 100.00", 0.50), ent("TOTAL", "TOTAL 999.00", 0.99)]
    f = service.extracted_fields(entities)["total_amount"]
    assert f["display"] == "100.00" and f["others"] == 1


@pytest.mark.parametrize("text", ["Amount Due\n30,750.00", "BALANCE DUE 157.03 $", "DUE_AMOUNT 240.38 $",
                                  "Total amount in words:"])
def test_due_amounts_and_words_alone_never_become_the_total(text):
    assert service.extracted_fields([ent("TOTAL", text, 0.99)])["total_amount"] is None


@pytest.mark.parametrize("text,amount", [("Total\n61,500.00", "61,500.00"), ("TOTAL 1089.58 $", "1089.58 $"),
                                         ("TOTAL 828.69 EUR", "828.69 EUR"), ("Total $ 10.00", "$ 10.00")])
def test_total_amount_formats(text, amount):
    assert shown([ent("TOTAL", text, 0.5)], "total_amount") == amount


def test_currency_comes_from_the_amount_in_words():
    assert shown(REAL_INVOICE, "currency") == "INR"
    assert shown([ent("TOTAL", "Total\n61,500.00", 0.9), ent("TOTAL_WORDS", "Rupees", 0.9)], "currency") == "INR"


# ----------------------------------------------------------------- through the workspace handlers
def test_workspace_shows_the_value_boxes_for_the_real_invoice(tmp_path):
    pytest.importorskip("gradio")
    from data_extraction_ai.ui.app import build_ui

    class OCR:
        def run(self, image):
            return OCRResult(words=[OCRWord(text="Invoice INV/26-27/0014", confidence=0.99, bbox=[0, 0, 1, 1])])

    class Extractor:
        def extract(self, text):
            return [Entity(**{k: e[k] for k in ("label", "text", "start", "end", "score")}) for e in REAL_INVOICE]

    demo = build_ui(ExtractionPipeline(OCR(), None, Extractor()), Settings(_env_file=None))
    fns = {f.fn.__name__: f.fn for f in demo.fns.values() if f.fn is not None}
    path = tmp_path / "INV_26-27_0014.png"
    Image.new("RGB", (60, 60), "white").save(path)
    state = {"docs": {}, "selected": None, "page": 0, "zoom": 100, "results": {}}
    fns["add_files"]([str(path)], state)

    keys = [f[1] for f in service.FIELDS]
    final = list(fns["extract"](state))[-1]
    boxes = dict(zip(keys, (b["value"] for b in final[-len(keys):])))
    assert boxes == {"invoice_number": "INV/26-27/0014", "invoice_date": "09/14/2026", "vendor_name": "Acme Corp",
                     "due_date": "10/14/2026", "subtotal": "", "tax_amount": "", "total_amount": "61,500.00",
                     "currency": "INR"}
    payload = json.loads(final[6])
    assert payload["fields"]["invoice_date"]["value"] == "09/14/2026"
    assert payload["fields"]["invoice_number"]["value"] == "Invoice INV/26-27/0014"  # raw text kept
    assert [e["text"] for e in payload["entities"]] == [e["text"] for e in REAL_INVOICE]
