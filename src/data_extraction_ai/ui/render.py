"""HTML fragments for the workspace (pure functions; every dynamic string is escaped)."""

from __future__ import annotations

import base64
import io
from functools import lru_cache
from html import escape
from pathlib import Path

from PIL import Image

from .service import COMPLETED, FAILED, PROCESSING, HIDDEN_STAGES, STAGES, WAITING, norm_label

ICON_DIR = Path(__file__).parent / "assets" / "icons"
STATUS_LABEL = {WAITING: "Waiting", PROCESSING: "Processing", COMPLETED: "Completed", FAILED: "Failed"}
STATUS_ICON = {COMPLETED: "check", FAILED: "x", PROCESSING: "loader-circle"}
STAGE_ICON = {"input": "file-text", "ocr": "scan-text", "classifier": "file-check-2", "ner": "tags",
              "structured": "braces"}
PREVIEW_MAX_WIDTH = 1400


def icon_path(name: str) -> str:
    return str(ICON_DIR / f"{name}.svg")


@lru_cache(maxsize=None)
def icon(name: str, cls: str = "") -> str:
    """Inline Lucide SVG (vendored, ISC licence) that follows the surrounding text colour."""
    svg = (ICON_DIR / f"{name}.svg").read_text(encoding="utf-8")
    svg = svg[svg.index("<svg"):].replace('stroke="#c4b5fd"', 'stroke="currentColor"')
    return f'<span class="ic {cls}" aria-hidden="true">{svg}</span>'


def panel_head(icon_name: str, title: str, subtitle: str) -> str:
    return (f'<div class="panel-head"><span class="tile">{icon(icon_name)}</span>'
            f'<div><div class="t">{escape(title)}</div><div class="s">{escape(subtitle)}</div></div></div>')


def header(status: dict[str, bool]) -> str:
    def pill(name: str, ok: bool, good: str, bad: str) -> str:
        return (f'<span class="pill {"on" if ok else "off"}"><i class="dot"></i>'
                f"{name}<b>{good if ok else bad}</b></span>")

    ready = status["ocr"] and status["ner"]
    return (
        '<div class="topbar">'
        f'<div class="brand"><span class="logo">{icon("sparkles")}</span>'
        '<span class="name">DataExtraction <em>AI</em>'
        '<small>Smart Document Intelligence</small></span></div>'
        f'<div class="ws-title">{icon("home")}Document Extraction</div>'
        f'<div class="pills" title="{"All components available" if ready else "Some components unavailable"}">'
        + pill("PaddleOCR", status["ocr"], "Installed", "Not installed")
        + pill("NER", status["ner"], "Configured", "Not configured")
        + "</div></div>"
    )


def pipeline(stages: dict[str, tuple[str, str]]) -> str:
    rows = []
    for n, (key, title, subtitle) in enumerate((x for x in STAGES if x[0] not in HIDDEN_STAGES), 1):
        status, note = stages.get(key, (WAITING, ""))
        mark = icon(STATUS_ICON[status], "spin" if status == PROCESSING else "") if status in STATUS_ICON else ""
        rows.append(
            f'<li class="stage {status}" data-stage="{key}">'
            f'<div class="node">{icon(STAGE_ICON[key])}</div>'
            '<div class="body">'
            f'<div class="step">Step {n}</div><div class="title">{title}</div>'
            f'<div class="sub">{subtitle}</div>'
            f'<div class="note">{escape(note)}</div></div>'
            f'<div class="badge">{mark}{STATUS_LABEL[status]}</div></li>'
        )
    return (panel_head("zap", "AI Processing Pipeline", "Real-time document analysis workflow")
            + f'<ol class="pipeline" aria-live="polite">{"".join(rows)}</ol>')


def notice(kind: str, messages: list[str]) -> str:
    """kind: 'error' | 'info'. Empty list renders nothing."""
    if not messages:
        return ""
    ic = icon("triangle-alert" if kind == "error" else "info")
    body = "".join(f"<p>{escape(m)}</p>" for m in messages)
    return f'<div class="notice {kind}" role="{"alert" if kind == "error" else "status"}">{ic}<div>{body}</div></div>'


def doc_meta(name: str, kind: str, pages: int, page_index: int) -> str:
    where = f"Page {page_index + 1} of {pages}" if pages > 1 else "1 page"
    return (f'<div class="meta">{icon("file-text")}<div><div class="name" title="{escape(name)}">{escape(name)}</div>'
            f'<div class="sub">{escape(kind)} · {where}</div></div></div>')


def data_uri(image: Image.Image) -> str:
    if image.width > PREVIEW_MAX_WIDTH:
        image = image.resize((PREVIEW_MAX_WIDTH, round(image.height * PREVIEW_MAX_WIDTH / image.width)))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def preview(image: Image.Image | None, zoom: int, name: str = "") -> str:
    if image is None:
        return ('<div class="preview empty">' + icon("folder-open", "big")
                + "<p>Upload a document to preview it here</p></div>")
    return (f'<div class="preview" tabindex="0"><img alt="Preview of {escape(name)}" '
            f'style="width:{int(zoom)}%" src="{data_uri(image)}"></div>')


def document_type_card(document_type: dict | None, ran: bool) -> str:
    if not document_type:
        return ""  # no classifier is configured: there is nothing to show, so no empty card
    if document_type:
        score = f'<span class="conf">{document_type["score"]:.1%} confidence</span>'
        return (f'<div class="doctype"><div class="k">Document type</div>'
                f'<div class="v">{escape(str(document_type["label"]))}</div>{score}</div>')
    hint = "Not classified" if ran else "No results yet"
    return f'<div class="doctype empty"><div class="k">Document type</div><div class="v">{hint}</div></div>'


def field_info(field: dict | None, has_result: bool, supported: bool = True) -> str:
    """Short line under each value. Confidence appears only when the backend gave one."""
    if field is None:
        if not has_result:
            return " "
        return "Not found" if supported else "Not supported by this model"
    if field["edited"]:
        return "Edited by you"
    if field.get("derived_from"):
        parts = ["Read from the amount in words" if field["derived_from"] == "total_words"
                 else "Read from the total amount text"]
    else:
        parts = [f"Confidence {field['confidence']:.1%}"]
    if field.get("page", 1) and field.get("page", 1) > 1:
        parts.append(f"page {field['page']}")
    if field.get("others"):
        parts.append(f"+{field['others']} more in JSON")
    return " · ".join(parts)


def other_entities(entities: list[dict], known: set[str]) -> str:
    extra = [e for e in entities if norm_label(e["label"]) not in known]
    if not extra:
        return ""
    rows = "".join(
        f'<tr><th>{escape(e["label"])}</th><td>{escape(e["text"])}</td><td>{e["score"]:.1%}</td></tr>' for e in extra)
    return f'<div class="others"><div class="section">Other entities</div><table>{rows}</table></div>'
