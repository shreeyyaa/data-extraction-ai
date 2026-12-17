"""Currency from the total's own text, else from the amount in words. Test doubles only, no model."""
import pytest

from data_extraction_ai.ui import render, service


def ent(label, text, score=0.9, page=1):
    return {"label": label, "text": text, "score": score, "page": page}


def currency(*entities):
    field = service.extracted_fields(list(entities))["currency"]
    return None if field is None else field["value"]


@pytest.mark.parametrize("text,expected", [
    ("TOTAL $ 10.00", "$"), ("TOTAL 10.00 €", "€"), ("Total £99", "£"), ("Total ₹ 61,500.00", "₹"),
    ("TOTAL 1153.00 EUR", "EUR"), ("Total USD 10", "USD"), ("Total 5 gbp", None),
    ("TOTAL 10.00 $ USD", "USD"), ("Total $10 and €10", None), ("Total USD 10 EUR 9", None),
    ("TOTAL 10.00", None), ("EUROPE 10", None), ("Total 10 AUDIT", None),
])
def test_total_symbols_and_codes(text, expected):
    assert currency(ent("TOTAL", text)) == expected


@pytest.mark.parametrize("words,expected", [
    ("Sixty-One Thousand Five Hundred Rupees", "INR"), ("One Rupee", "INR"), ("rupees only", "INR"),
    ("Ten Euros", "EUR"), ("One Euro", "EUR"), ("Ten Dollars", "USD"), ("One Dollar Only", "USD"),
    ("Ten Pounds", "GBP"), ("Ten Pounds Sterling", "GBP"), ("One Pound", "GBP"),
])
def test_words(words, expected):
    assert currency(ent("TOTAL", "Total 10.00"), ent("TOTAL_WORDS", words)) == expected


@pytest.mark.parametrize("words", [
    "Ten Canadian Dollars", "Fifty Australian Dollars", "Ten Hong Kong Dollars", "Ten Pakistani Rupees",
    "Ten Nepalese Rupees", "Ten Egyptian Pounds", "Ten Irish Pounds", "Ten Lebanese Pounds",
    "Ten Dollars and Five Euros", "Ten Rupees USD", "Ten Pounds in euros", "Ten",
    "Dollars €", "Ten Eurosomething",
])
def test_ambiguous_or_unknown_words_give_nothing(words):
    assert currency(ent("TOTAL", "Total 10.00"), ent("TOTAL_WORDS", words)) is None


def test_agreeing_code_and_word():
    assert currency(ent("TOTAL_WORDS", "Ten Euros EUR")) == "EUR"


def test_words_work_even_without_a_total():
    assert currency(ent("TOTAL_WORDS", "Ten Euros")) == "EUR"


def test_total_text_wins_over_words():
    assert currency(ent("TOTAL", "TOTAL 10.00 USD"), ent("TOTAL_WORDS", "Ten Euros")) == "USD"


def test_ambiguous_total_does_not_fall_back_to_words():
    assert currency(ent("TOTAL", "Total $10 and €10"), ent("TOTAL_WORDS", "Ten Euros")) is None


def test_words_are_joined_across_entities():
    assert currency(ent("TOTAL_WORDS", "Sixty Thousand"), ent("TOTAL_WORDS", "Rupees")) == "INR"
    assert currency(ent("TOTAL_WORDS", "Ten Dollars"), ent("TOTAL_WORDS", "Five Euros")) is None


def test_country_or_address_is_never_used():
    entities = [ent("TOTAL", "Total 61,500.00"), ent("SELLER_NAME", "Acme India Pvt Ltd"),
                ent("SELLER_ADDRESS", "Mumbai, India"), ent("BUYER_ADDRESS", "New York, USA, United Kingdom")]
    assert currency(*entities) is None
    assert render.field_info(service.extracted_fields(entities)["currency"], True) == "Not found"


def test_model_currency_entity_still_wins():
    assert currency(ent("CURRENCY", "GBP", 0.7), ent("TOTAL", "TOTAL 10 EUR"), ent("TOTAL_WORDS", "Rupees")) == "GBP"


def test_derived_field_shape_and_source_text():
    f = service.extracted_fields([ent("TOTAL_WORDS", "Ten Rupees", page=2)])["currency"]
    assert f == {"value": "INR", "display": "INR", "confidence": None, "page": 2, "others": 0,
                 "edited": False, "derived_from": "total_words"}
    assert render.field_info(f, True) == "Read from the amount in words (page 2)" or \
        render.field_info(f, True).startswith("Read from the amount in words")
    t = service.extracted_fields([ent("TOTAL", "TOTAL 10 EUR")])["currency"]
    assert t["derived_from"] == "total_amount"
    assert render.field_info(t, True) == "Read from the total amount text"


def test_other_fields_are_unchanged_by_currency():
    entities = [ent("TOTAL", "Total 61,500.00"), ent("TOTAL_WORDS", "Rupees"), ent("INVOICE_NUMBER", "INV-1")]
    f = service.extracted_fields(entities)
    assert f["total_amount"]["value"] == "Total 61,500.00" and f["total_amount"]["display"] == "61,500.00"
    assert f["invoice_number"]["value"] == "INV-1"
