"""UI-side logic with no Gradio dependency: file loading and staged extraction.

The extraction here calls the same three backend interfaces in the same order and under the
same conditions as `ExtractionPipeline.run`, one at a time, so the UI can report the real
status of each stage. The pipeline, OCR engine and models themselves are not modified.
"""

from __future__ import annotations

import importlib.util
import re
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from ..logging_config import get_logger
from ..pipeline import ExtractionPipeline

log = get_logger(__name__)

SUPPORTED_EXTENSIONS = (".pdf", ".png", ".jpg", ".jpeg")
MAX_PAGES = 20
PDF_OCR_DPI = 200
_PDF_LOCK = threading.Lock()  # pdfium is not thread-safe

WAITING, PROCESSING, COMPLETED, FAILED = "waiting", "processing", "completed", "failed"

# The classifier stage is still tracked by the backend but not shown: no classifier model is configured.
HIDDEN_STAGES = {"classifier"}
STAGES = [
    ("input", "Document Input", "Upload and page rendering"),
    ("ocr", "PaddleOCR", "Text Recognition"),
    ("classifier", "BERT Classifier", "Document Classification"),
    ("ner", "BERT NER", "Entity Extraction"),
    ("structured", "Structured Data", "Data Generation"),
]

# (model entity label, JSON key, UI label, section)
FIELDS = [
    ("INVOICE_NUMBER", "invoice_number", "Invoice Number", "details"),
    ("INVOICE_DATE", "invoice_date", "Invoice Date", "details"),
    ("VENDOR_NAME", "vendor_name", "Vendor Name", "details"),
    ("DUE_DATE", "due_date", "Due Date", "details"),
    ("SUBTOTAL", "subtotal", "Subtotal", "amounts"),
    ("TAX_AMOUNT", "tax_amount", "Tax Amount", "amounts"),
    ("TOTAL_AMOUNT", "total_amount", "Total Amount", "amounts"),
    ("CURRENCY", "currency", "Currency", "amounts"),
]

# other names a checkpoint may use for a field above (the LayoutLMv3 FATURA2 labels)
LABEL_ALIASES = {"SELLER_NAME": "VENDOR_NAME", "TOTAL": "TOTAL_AMOUNT"}

# Printed keys that FATURA2 field blocks carry in front of the value. Display only: raw text is kept.
PRINTED_KEYS = {
    "INVOICE_NUMBER": r"invoice(?:\s*(?:number(?![a-z])|id(?![a-z])|no(?![a-z])\.?|#)|(?![a-z]))",
    "INVOICE_DATE": r"(?:invoice\s*date|due\s*date|date)(?![a-z])",
    "DUE_DATE": r"due\s*date(?![a-z])",
    "TOTAL_AMOUNT": r"(?:total|balance\s*due|due[_\s]*amount)(?![a-z])",
}
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
# an amount that is due, not the invoice total; never offered as Total Amount
DUE_AMOUNT_KEY = re.compile(r"\s*(?:amount\s*due|balance\s*due|due[_\s]*amount)(?![a-z])", re.IGNORECASE)
CURRENCY_PATTERN = re.compile(r"(?<![A-Za-z])(?:USD|EUR|GBP|INR|JPY|CNY|AUD|CAD|CHF|SGD|AED)(?![A-Za-z])|[$€£¥₹]")


class DocumentError(ValueError):
    """A file the workspace cannot accept; the message is safe to show to the user."""


@dataclass
class Document:
    path: str
    name: str
    kind: str  # "PDF" | "PNG" | "JPEG"
    pages: int


# --------------------------------------------------------------------------- loading
def _open_pdf(path: str):
    try:
        import pypdfium2 as pdfium
    except ImportError as e:
        raise DocumentError("PDF support needs pypdfium2 (pip install -r requirements-ml.txt).") from e
    try:
        return pdfium.PdfDocument(path)
    except Exception as e:
        raise DocumentError("This PDF cannot be opened (damaged or password-protected).") from e


def inspect_document(path: str, max_mb: int) -> Document:
    """Validate an uploaded file and return its metadata. Raises DocumentError."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentError(f"Unsupported file type '{ext or 'none'}'. Use PDF, PNG, JPG or JPEG.")
    size = p.stat().st_size
    if size == 0:
        raise DocumentError("The file is empty.")
    if size > max_mb * 1024 * 1024:
        raise DocumentError(f"The file is larger than the {max_mb} MB limit.")
    if ext == ".pdf":
        with _PDF_LOCK:
            pdf = _open_pdf(str(p))
            pages = len(pdf)
            pdf.close()
        if pages == 0:
            raise DocumentError("The PDF has no pages.")
        if pages > MAX_PAGES:
            raise DocumentError(f"The PDF has {pages} pages; the limit is {MAX_PAGES}.")
        return Document(str(p), p.name, "PDF", pages)
    try:
        with Image.open(p) as im:
            fmt = im.format
            im.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise DocumentError("This is not a readable image file.") from e
    if fmt not in ("PNG", "JPEG"):
        raise DocumentError(f"The file content is {fmt}, not PNG or JPEG.")
    return Document(str(p), p.name, fmt, 1)


def load_page(doc: Document, index: int, dpi: int = PDF_OCR_DPI) -> Image.Image:
    """Page `index` (0-based) as an RGB image."""
    if not 0 <= index < doc.pages:
        raise IndexError(index)
    if doc.kind == "PDF":
        with _PDF_LOCK:
            pdf = _open_pdf(doc.path)
            try:
                return pdf[index].render(scale=dpi / 72).to_pil().convert("RGB")
            finally:
                pdf.close()
    with Image.open(doc.path) as im:
        return im.convert("RGB")


# --------------------------------------------------------------------------- status
def model_status(pipeline: ExtractionPipeline) -> dict[str, bool]:
    """What is actually available. 'configured' models load lazily on first use."""
    engine = type(pipeline.ocr).__name__
    ocr_ok = engine != "PaddleOCREngine" or importlib.util.find_spec("paddleocr") is not None
    return {"ocr": ocr_ok, "classifier": pipeline.classifier is not None, "ner": pipeline.extractor is not None}


@dataclass
class RunState:
    stages: dict[str, tuple[str, str]] = field(
        default_factory=lambda: {k: (WAITING, "") for k, _, _ in STAGES}
    )  # key -> (status, note)
    pages: list[str] = field(default_factory=list)  # raw OCR text per page
    words: int = 0
    document_type: dict | None = None
    entities: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    done: bool = False
    classifier_ran: bool = False
    ner_ran: bool = False

    def set(self, key: str, status: str, note: str = "") -> None:
        self.stages[key] = (status, note)

    @property
    def text(self) -> str:
        return "\n\n".join(t for t in self.pages if t)


def initial_stages(pipeline: ExtractionPipeline) -> dict[str, tuple[str, str]]:
    """All stages waiting; models that are not configured say so from the start."""
    stages = RunState().stages
    for key, model in (("classifier", pipeline.classifier), ("ner", pipeline.extractor)):
        if model is None:
            stages[key] = (WAITING, "Not run: model not configured")
    return stages


def _error_message(e: Exception) -> str:
    msg = str(e).strip() or type(e).__name__
    return msg if len(msg) <= 400 else msg[:400] + "..."


def run_extraction(pipeline: ExtractionPipeline, doc: Document) -> Iterator[RunState]:
    """Yield the state after every real stage transition. The final state has done=True."""
    st = RunState(stages=initial_stages(pipeline))

    def finish() -> RunState:
        st.done = True
        return st

    st.set("input", PROCESSING, "Reading pages")
    yield st
    try:
        images = [load_page(doc, i) for i in range(doc.pages)]
    except Exception as e:  # surfaced to the user, logged with traceback
        log.exception("Could not read %s", doc.name)
        st.set("input", FAILED, "Could not read the document")
        st.errors.append(f"Document input failed: {_error_message(e)}")
        yield finish()
        return
    st.set("input", COMPLETED, f"{doc.pages} page{'s' if doc.pages != 1 else ''}")

    st.set("ocr", PROCESSING, "Recognising text")
    yield st
    try:
        confidences: list[float] = []
        ocr_pages = []  # layout models need each page's word boxes, not only its text
        for i, image in enumerate(images):
            result = pipeline.ocr.run(image)
            st.pages.append(result.text)
            ocr_pages.append(result)
            confidences += [w.confidence for w in result.words]
            if doc.pages > 1:
                st.set("ocr", PROCESSING, f"Page {i + 1} of {doc.pages}")
                yield st
        st.words = len(confidences)
    except Exception as e:
        log.exception("OCR failed for %s", doc.name)
        st.set("ocr", FAILED, "Text recognition failed")
        st.errors.append(f"OCR failed: {_error_message(e)}")
        yield finish()
        return
    note = f"{st.words} text line{'' if st.words == 1 else 's'}"
    if confidences:
        note += f" · mean confidence {sum(confidences) / len(confidences):.1%}"
    st.set("ocr", COMPLETED, note)

    text_pages = [(i, t) for i, t in enumerate(st.pages) if t]

    # classification: the first page that has text (same input as pipeline.run for one page)
    if pipeline.classifier is None:
        st.set("classifier", WAITING, "Not run: model not configured")
    elif not text_pages:
        st.set("classifier", WAITING, "Not run: no text found")
    else:
        st.set("classifier", PROCESSING, "Classifying")
        yield st
        try:
            st.document_type = pipeline.classifier.predict(text_pages[0][1]).model_dump()
            st.classifier_ran = True
            st.set("classifier", COMPLETED, f"{st.document_type['label']} · {st.document_type['score']:.1%}")
        except Exception as e:
            log.exception("Classification failed for %s", doc.name)
            st.set("classifier", FAILED, "Classification failed")
            st.errors.append(f"Classification failed: {_error_message(e)}")

    if pipeline.extractor is None:
        st.set("ner", WAITING, "Not run: model not configured")
    elif not text_pages:
        st.set("ner", WAITING, "Not run: no text found")
    else:
        st.set("ner", PROCESSING, "Extracting entities")
        yield st
        try:
            found: list[dict] = []
            for i, _ in text_pages:
                # same routing as ExtractionPipeline.run: image + boxes for layout models, text for BERT
                page_entities = pipeline.extract_entities(images[i], ocr_pages[i])
                found += [{**e.model_dump(), "page": i + 1} for e in page_entities]
            st.entities = found
            st.ner_ran = True
            st.set("ner", COMPLETED, f"{len(found)} entities")
        except Exception as e:
            log.exception("Entity extraction failed for %s", doc.name)
            st.set("ner", FAILED, "Entity extraction failed")
            st.errors.append(f"Entity extraction failed: {_error_message(e)}")

    if st.classifier_ran or st.ner_ran:
        st.set("structured", COMPLETED, "JSON ready")
    else:
        st.set("structured", WAITING, "Needs a fine-tuned model")
    yield finish()


def unsupported_fields(extractor) -> set[str]:
    """JSON keys of Subtotal / Tax Amount when the model declares labels and none is for that field.

    A model that does not declare its labels is not judged: the result is empty.
    """
    names = getattr(extractor, "label_names", None)
    declared = {norm_label(n) for n in names()} if names else set()
    if not declared:
        return set()
    return {key for label, key, _, _ in FIELDS if label in ("SUBTOTAL", "TAX_AMOUNT") and label not in declared}


# --------------------------------------------------------------------------- results
def norm_label(label: str) -> str:
    """Model label -> field label: no BIO prefix, upper case, aliases applied."""
    label = label.upper()
    label = label[2:] if label.startswith(("B-", "I-")) else label
    return LABEL_ALIASES.get(label, label)


def display_value(label: str, text: str) -> str:
    """`text` without its leading printed key, e.g. 'Due Date 06-Dec-2018' -> '06-Dec-2018'.

    The text is returned unchanged unless what follows the key still contains a digit.
    """
    pattern = PRINTED_KEYS.get(label)
    match = pattern and re.match(rf"\s*{pattern}[\s:#]*", text, re.IGNORECASE)
    if not match:
        return text
    rest = text[match.end():].strip()
    return rest if any(c.isdigit() for c in rest) else text


def is_date(text: str) -> bool:
    """Starts with a plausible date: 09/14/2026, 14-09-2026, 2026-09-14, 23-Jan-2002, Jan 5, 2026."""
    t = text.strip()
    if m := re.match(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](?:\d{4}|\d{2})(?!\d)", t):
        a, b = int(m[1]), int(m[2])
        return a >= 1 and b >= 1 and (a <= 12 and b <= 31 or a <= 31 and b <= 12)  # MM/DD or DD/MM
    if m := re.match(r"(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})(?!\d)", t):
        return 1 <= int(m[2]) <= 12 and 1 <= int(m[3]) <= 31
    if m := re.match(rf"(\d{{1,2}})(?:st|nd|rd|th)?[ \-/.]*{_MONTH}\.?[ \-/.,]*(?:\d{{4}}|\d{{2}})(?!\d)", t, re.I):
        return 1 <= int(m[1]) <= 31
    if m := re.match(rf"{_MONTH}\.?[ \-/.]*(\d{{1,2}})(?:st|nd|rd|th)?,?[ \-/.]*(?:\d{{4}}|\d{{2}})(?!\d)", t, re.I):
        return 1 <= int(m[1]) <= 31
    return False


def is_amount(text: str) -> bool:
    """Starts with a number, optionally after a currency symbol or code: 61,500.00, $ 10.00, EUR 5."""
    return bool(re.match(r"\s*(?:[$\u20ac\u00a3\u00a5\u20b9]|[A-Z]{3}\s)?\s*-?\d[\d,]*(?:\.\d+)?", text))


def candidate_rank(label: str, text: str) -> int | None:
    """0 = fits the field, 1 = has a digit but is not recognised, None = never offered.

    A bare printed key ("Invoice Date", "Reference", "Total amount in words:") has no digit, so it can
    only lose. The model's confidence is deliberately not part of the choice.
    """
    shown = display_value(label, text)
    if label == "TOTAL_AMOUNT" and DUE_AMOUNT_KEY.match(text):
        return None
    fits = {"INVOICE_DATE": is_date, "DUE_DATE": is_date, "TOTAL_AMOUNT": is_amount,
            "INVOICE_NUMBER": lambda s: any(c.isdigit() for c in s) and not is_date(s)}.get(label)
    if fits is None:
        return 0  # vendor, currency, ...: no check
    if fits(shown):
        return 0
    return 1 if any(c.isdigit() for c in shown) else None


def explicit_currency(text: str) -> str | None:
    """The currency code or symbol written in `text`, as written. None if absent or ambiguous."""
    found = set(CURRENCY_PATTERN.findall(text))
    if found == {"USD", "$"}:
        return "USD"
    return found.pop() if len(found) == 1 else None


# Currency words printed in the amount in words, singular or plural. Only the four the product asks for.
_WORD_CURRENCY = {"rupee": "INR", "dollar": "USD", "euro": "EUR", "pound": "GBP", "sterling": "GBP"}
_WORD = re.compile(r"\b(rupees?|dollars?|euros?|pounds?|sterling)\b", re.IGNORECASE)
# "Dollars" or "Rupees" qualified by another country name is a different currency: do not report it.
_OTHER_CURRENCY_QUALIFIERS = {
    "INR": ("pakistani", "nepalese", "nepali", "sri lankan", "mauritian", "seychelles", "bhutanese"),
    "USD": ("canadian", "australian", "new zealand", "singapore", "hong kong", "taiwan", "brunei", "fijian",
            "jamaican", "bahamian", "barbadian", "belize", "namibian", "liberian", "guyanese", "zimbabwean",
            "solomon islands", "east caribbean", "caribbean"),
    "GBP": ("egyptian", "lebanese", "syrian", "sudanese", "cypriot", "maltese", "irish", "gibraltar",
            "falkland", "saint helena", "st helena"),
    "EUR": (),
}


def currency_from_words(text: str) -> str | None:
    """ISO code for a currency named in an amount in words, or None if absent, mixed or qualified."""
    codes = {_WORD_CURRENCY[m.lower().rstrip("s") if m.lower() != "sterling" else m.lower()]
             for m in _WORD.findall(text)}
    if len(codes) != 1:
        return None
    code = codes.pop()
    lowered = text.lower()
    if any(q in lowered for q in _OTHER_CURRENCY_QUALIFIERS[code]):
        return None
    if set(CURRENCY_PATTERN.findall(text)) - {code}:  # a written code/symbol that disagrees with the word
        return None
    return code


def derived_currency(total: dict | None, entities: list[dict]) -> dict | None:
    """Currency read from the chosen total's own text, else from the amount in words. Never from an address."""
    source, text, page = None, None, 1
    if total and CURRENCY_PATTERN.search(total["value"]):
        code, source, page = explicit_currency(total["value"]), "total_amount", total["page"]
    else:
        words = [e for e in entities if norm_label(e["label"]) == "TOTAL_WORDS"]
        code = currency_from_words(" ".join(e["text"] for e in words)) if words else None
        source = "total_words"
        page = words[0]["page"] if words else 1
    if not code:
        return None
    # the model has no score for this: it is read from text, not predicted
    return {"value": code, "display": code, "confidence": None, "page": page,
            "others": 0, "edited": False, "derived_from": source}


def extracted_fields(entities: list[dict]) -> dict[str, dict | None]:
    """The best-fitting entity of each invoice field, earliest in reading order; `others` counts the rest.

    `value` is the raw entity text (it goes into the JSON); `display` is what the textbox shows.
    Without a currency entity, the currency is read from the total's own text, if written there.
    """
    out: dict[str, dict | None] = {}
    for label, key, _, _ in FIELDS:
        hits = [e for e in entities if norm_label(e["label"]) == label]
        ranked = [(r, i) for i, e in enumerate(hits) if (r := candidate_rank(label, e["text"])) is not None]
        best = hits[min(ranked)[1]] if ranked else None  # lowest rank first, then reading order
        out[key] = None if best is None else {
            "value": best["text"], "display": display_value(label, best["text"]),
            "confidence": best["score"], "page": best["page"], "others": len(hits) - 1, "edited": False,
        }
    if not out["currency"]:
        out["currency"] = derived_currency(out["total_amount"], entities)
    return out


def apply_edits(fields: dict[str, dict | None], values: list[str]) -> dict[str, dict | None]:
    """Merge the (possibly user-edited) textbox values into the model's fields.

    A changed value is marked edited and loses the model confidence, which no longer applies.
    """
    out: dict[str, dict | None] = {}
    for (_, key, _, _), value in zip(FIELDS, values):
        original = fields.get(key)
        value = (value or "").strip()
        if original and value == original["display"].strip():
            out[key] = dict(original)
        elif value:
            out[key] = {"value": value, "confidence": None,
                        "page": original["page"] if original else None,
                        "others": original["others"] if original else 0, "edited": True}
        elif original:
            out[key] = {"value": "", "confidence": None, "page": original["page"],
                        "others": original["others"], "edited": True}
        else:
            out[key] = None
    return out


def result_json(doc: Document, st: RunState, fields: dict[str, dict | None] | None = None) -> dict:
    """The structured JSON shown, copied and downloaded. Only real backend output and user edits."""
    fields = fields if fields is not None else extracted_fields(st.entities)
    public = {k: None if v is None else {x: y for x, y in v.items() if x not in ("display", "others")}
              for k, v in fields.items()}
    return {
        "document": {"file_name": doc.name, "file_type": doc.kind, "page_count": doc.pages},
        "status": {k: s for k, (s, _) in st.stages.items()},
        "document_type": st.document_type,
        "fields": public,
        "entities": st.entities,
        "text": st.text,
        "errors": st.errors,
    }
