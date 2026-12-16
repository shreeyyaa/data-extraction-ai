"""Gradio "Document Extraction" workspace. Calls the backend in-process (works on HF Spaces).

Run: python app.py          (from the project root)
"""

import json
import tempfile
import uuid
from pathlib import Path

from ..config import Settings, get_settings
from ..logging_config import get_logger, setup_logging
from ..pipeline import ExtractionPipeline
from . import render, service
from .theme import CSS, FORCE_DARK_JS

log = get_logger(__name__)

ZOOM_STEP, ZOOM_MIN, ZOOM_MAX = 25, 50, 300
COPY_JS = "(text) => { if (text) navigator.clipboard.writeText(text); }"


def launch_kwargs(settings: Settings | None = None) -> dict:
    """Arguments for Blocks.launch(): Gradio 6 takes theme / css / js there."""
    import gradio as gr

    settings = settings or get_settings()
    return {
        "css": CSS,
        "js": FORCE_DARK_JS,
        "theme": gr.themes.Base(),
        "footer_links": [],
        "max_file_size": f"{settings.max_upload_mb}mb",
    }


def _new_state() -> dict:
    return {"docs": {}, "selected": None, "page": 0, "zoom": 100, "results": {}}


def _settings_html(s: Settings) -> str:
    from html import escape

    rows = [
        ("OCR language", s.ocr_lang), ("OCR on GPU", "yes" if s.ocr_use_gpu else "no"), ("Device", s.device),
        ("Max sub-tokens", s.max_length), ("Upload limit", f"{s.max_upload_mb} MB"),
        ("Page limit (PDF)", service.MAX_PAGES),
        ("Classifier path", s.classifier_path or "not set (DEAI_CLASSIFIER_PATH)"),
        ("NER path", s.ner_path or "not set (DEAI_NER_PATH)"),
    ]
    body = "".join(f"<tr><th>{escape(k)}</th><td>{escape(str(v))}</td></tr>" for k, v in rows)
    return ('<div class="panel-head">Settings (read-only)</div>'
            f'<table class="settings-grid">{body}</table>'
            '<p class="hint">Change these with DEAI_* environment variables or a .env file, then restart.</p>')


def build_ui(pipeline: ExtractionPipeline, settings: Settings | None = None):
    import gradio as gr

    settings = settings or get_settings()
    field_keys = [f[1] for f in service.FIELDS]
    unsupported = service.unsupported_fields(pipeline.extractor)

    # ------------------------------------------------------------------ view helpers
    def current(state):
        doc = state["docs"].get(state["selected"])
        return doc, state["results"].get(state["selected"])

    def preview_views(state):
        doc, _ = current(state)
        if doc is None:
            return render.preview(None, 100), "", gr.update(value="100%"), gr.update(visible=False), gr.update(visible=False)
        try:
            image = service.load_page(doc, state["page"], dpi=110)
            html = render.preview(image, state["zoom"], doc.name)
        except Exception as e:
            log.exception("Preview failed")
            html = render.notice("error", [f"Preview failed: {e}"])
        multi = doc.pages > 1
        return (html, render.doc_meta(doc.name, doc.kind, doc.pages, state["page"]),
                gr.update(value=f"{state['zoom']}%"), gr.update(visible=multi), gr.update(visible=multi))

    def field_updates(run, fields, editable):
        has_result = bool(run and run.ner_ran)
        updates = []
        for key in field_keys:
            f = fields.get(key) if fields else None
            updates.append(gr.update(value=f.get("display", f["value"]) if f else "", info=render.field_info(f, has_result, key not in unsupported),
                                     interactive=editable and has_result))
        return updates

    def write_download(doc, payload: str):
        folder = Path(tempfile.mkdtemp(prefix="deai-"))
        path = folder / f"{Path(doc.name).stem}.extraction.json"
        path.write_text(payload, encoding="utf-8")
        return gr.update(value=str(path), interactive=True)

    def result_views(state, editable=True):
        """[pipeline, notice, doctype, others, raw text, json, copy, download, *fields]"""
        doc, entry = current(state)
        if entry is None:
            run, fields = service.RunState(), None
        else:
            run, fields = entry["run"], entry["fields"]
        notes = []
        if entry is None and doc is not None and not (pipeline.classifier or pipeline.extractor):
            notes.append("No fine-tuned BERT models are configured: extraction will run OCR only.")
        elif entry is not None and run.done and not run.errors and not (run.classifier_ran or run.ner_ran):
            notes.append("OCR finished. No invoice fields were extracted: configure DEAI_NER_PATH / "
                         "DEAI_CLASSIFIER_PATH with fine-tuned checkpoints.")
        notice = render.notice("error", run.errors) + render.notice("info", notes)
        finished = entry is not None and run.done
        payload = ""
        if finished:
            payload = json.dumps(service.result_json(doc, run, fields), indent=2, ensure_ascii=False)
        stages = run.stages if entry else service.initial_stages(pipeline)
        if entry is None and doc is not None:
            stages = {**stages, "input": (service.COMPLETED, f"{doc.pages} page{'s' if doc.pages != 1 else ''} loaded")}
        download = write_download(doc, payload) if finished else gr.update(value=None, interactive=False)
        return [
            render.pipeline(stages), notice,
            render.document_type_card(run.document_type, finished),
            render.other_entities(run.entities, {f[0] for f in service.FIELDS}),
            run.text, payload, gr.update(interactive=finished), download,
            *field_updates(run, fields, editable),
        ]

    def doc_list(state):
        choices = [(d.name, key) for key, d in state["docs"].items()]
        return gr.update(choices=choices, value=state["selected"], visible=bool(choices))

    def all_views(state):
        doc, _ = current(state)
        return [state, doc_list(state), *preview_views(state), gr.update(interactive=doc is not None),
                *result_views(state)]

    # ------------------------------------------------------------------ handlers
    def add_files(paths, state):
        paths = [paths] if isinstance(paths, str) else (paths or [])
        rejected, added = [], None
        for p in paths:
            try:
                doc = service.inspect_document(p, settings.max_upload_mb)
            except service.DocumentError as e:
                rejected.append(f"{Path(p).name}: {e}")
                continue
            except Exception:
                log.exception("Upload failed")
                rejected.append(f"{Path(p).name}: could not be read.")
                continue
            key = uuid.uuid4().hex
            state["docs"][key] = doc
            added = added or key
        if added:
            state.update(selected=added, page=0, zoom=100)
        for message in rejected:
            gr.Warning(message)
        return [*all_views(state), None, render.notice("error", rejected)]

    def select(key, state):
        state.update(selected=key, page=0, zoom=100)
        return [*all_views(state), ""]

    def remove_selected(state):
        state["docs"].pop(state["selected"], None)
        state["results"].pop(state["selected"], None)
        state.update(selected=next(iter(state["docs"]), None), page=0, zoom=100)
        return [*all_views(state), ""]

    def reset():
        return [*all_views(_new_state()), None, ""]

    def zoom(delta):
        def handler(state):
            state["zoom"] = 100 if delta == 0 else max(ZOOM_MIN, min(ZOOM_MAX, state["zoom"] + delta))
            return [state, *preview_views(state)]
        return handler

    def turn(delta):
        def handler(state):
            doc, _ = current(state)
            if doc:
                state["page"] = max(0, min(doc.pages - 1, state["page"] + delta))
            return [state, *preview_views(state)]
        return handler

    def extract(state):
        doc, _ = current(state)
        if doc is None:
            gr.Warning("Upload a document first.")
            yield [state, *result_views(state)]
            return
        key = state["selected"]
        for run in service.run_extraction(pipeline, doc):
            state["results"][key] = {"run": run, "fields": service.extracted_fields(run.entities)}
            yield [state, *result_views(state, editable=run.done)]

    def edit(state, *values):
        doc, entry = current(state)
        if entry is None or not entry["run"].done:
            return [state, gr.skip(), gr.skip(), *[gr.skip()] * len(field_keys)]
        base = service.extracted_fields(entry["run"].entities)
        entry["fields"] = service.apply_edits(base, list(values))
        payload = json.dumps(service.result_json(doc, entry["run"], entry["fields"]), indent=2, ensure_ascii=False)
        infos = [gr.update(info=render.field_info(entry["fields"][k], entry["run"].ner_ran, k not in unsupported))
                 for k in field_keys]
        return [state, payload, write_download(doc, payload), *infos]

    # ------------------------------------------------------------------ layout
    with gr.Blocks(title="DataExtraction AI · Document Extraction", fill_width=True, analytics_enabled=False) as demo:
        state = gr.State(_new_state())
        settings_open = gr.State(False)

        with gr.Row(elem_id="header-row", equal_height=True):
            header = gr.HTML(render.header(service.model_status(pipeline)), padding=False)
            settings_button = gr.Button("", icon=render.icon_path("settings"), elem_id="settings-button",
                                        scale=0, min_width=42)
        with gr.Column(visible=False, elem_classes="glass") as settings_panel:
            gr.HTML(_settings_html(settings), padding=False)

        with gr.Row(elem_id="workspace", equal_height=False):
            with gr.Column(scale=10, min_width=330, elem_classes="glass"):
                gr.HTML('<div class="panel-head">Document Input</div>', padding=False)
                drop = gr.File(file_count="multiple", file_types=list(service.SUPPORTED_EXTENSIONS),
                               show_label=False, elem_id="drop-zone", height=160)
                browse = gr.UploadButton("Browse Files", file_count="multiple",
                                         file_types=list(service.SUPPORTED_EXTENSIONS),
                                         icon=render.icon_path("folder-open"), elem_id="browse-button")
                gr.HTML('<p class="hint">PDF, PNG, JPG, JPEG · up to '
                        f"{settings.max_upload_mb} MB</p>", padding=False)
                upload_errors = gr.HTML(padding=False)
                documents = gr.Radio([], label="Uploaded documents", visible=False, elem_id="doc-list")
                meta = gr.HTML(padding=False)
                with gr.Row(elem_classes="tools"):
                    zoom_out = gr.Button("", icon=render.icon_path("zoom-out"), elem_id="zoom-out", scale=0)
                    zoom_level = gr.Button("100%", elem_id="zoom-level", scale=0)
                    zoom_in = gr.Button("", icon=render.icon_path("zoom-in"), elem_id="zoom-in", scale=0)
                    prev_page = gr.Button("", icon=render.icon_path("chevron-left"), elem_id="prev-page",
                                          scale=0, visible=False)
                    next_page = gr.Button("", icon=render.icon_path("chevron-right"), elem_id="next-page",
                                          scale=0, visible=False)
                    remove = gr.Button("Remove", icon=render.icon_path("x"), elem_id="remove-button", size="sm")
                preview = gr.HTML(render.preview(None, 100), padding=False)

            with gr.Column(scale=9, min_width=300, elem_classes="glass"):
                stages = gr.HTML(render.pipeline(service.initial_stages(pipeline)), padding=False)
                start = gr.Button("Start Extraction", variant="primary", interactive=False,
                                  icon=render.icon_path("play"), elem_id="start-button")
                clear = gr.Button("Clear workspace", icon=render.icon_path("rotate-ccw"), elem_id="clear-button")
                notice = gr.HTML(padding=False)

            with gr.Column(scale=11, min_width=340, elem_classes="glass"):
                gr.HTML('<div class="panel-head">Extraction Results</div>', padding=False)
                doctype = gr.HTML(render.document_type_card(None, False), padding=False)
                boxes = {}
                for section, title in (("details", "Invoice details"), ("amounts", "Amounts")):
                    gr.HTML(f'<div class="section">{title}</div>', padding=False)
                    wanted = [f for f in service.FIELDS if f[3] == section]
                    for pair in (wanted[i:i + 2] for i in range(0, len(wanted), 2)):
                        with gr.Row(elem_classes="fields"):
                            for _, key, label, _ in pair:
                                boxes[key] = gr.Textbox(label=label, placeholder="—", info=" ", interactive=False,
                                                        elem_classes="field", min_width=140, max_lines=2)
                others = gr.HTML(padding=False)
                with gr.Row():
                    copy_json = gr.Button("Copy JSON", icon=render.icon_path("copy"), interactive=False,
                                          elem_id="copy-json")
                    download = gr.DownloadButton("Download JSON", icon=render.icon_path("download"),
                                                 interactive=False, elem_id="download-json")

        with gr.Column(elem_classes="glass"):
            with gr.Tabs():
                with gr.Tab("Raw OCR Text"):
                    raw = gr.Code(language=None, label="Raw OCR text", show_label=False, interactive=False,
                                  lines=10, max_lines=24, buttons=["copy"], elem_id="raw-ocr", wrap_lines=True)
                with gr.Tab("Structured JSON"):
                    json_code = gr.Code(language="json", label="Structured JSON", show_label=False,
                                        interactive=False, lines=10, max_lines=24, buttons=["copy"],
                                        elem_id="json-output", wrap_lines=True)

        # -------------------------------------------------------------- wiring
        field_boxes = [boxes[k] for k in field_keys]
        preview_out = [preview, meta, zoom_level, prev_page, next_page]
        result_out = [stages, notice, doctype, others, raw, json_code, copy_json, download, *field_boxes]
        all_out = [state, documents, *preview_out, start, *result_out]
        quiet = {"show_progress": "hidden", "api_visibility": "private"}

        drop.upload(add_files, [drop, state], [*all_out, drop, upload_errors], **quiet)
        browse.upload(add_files, [browse, state], [*all_out, drop, upload_errors], **quiet)
        documents.input(select, [documents, state], [*all_out, upload_errors], **quiet)
        remove.click(remove_selected, state, [*all_out, upload_errors], **quiet)
        for button, delta in ((zoom_out, -ZOOM_STEP), (zoom_in, ZOOM_STEP), (zoom_level, 0)):
            button.click(zoom(delta), state, [state, *preview_out], **quiet)
        prev_page.click(turn(-1), state, [state, *preview_out], **quiet)
        next_page.click(turn(1), state, [state, *preview_out], **quiet)

        # inputs that would change the selected document are locked while a run is in progress
        lockable = [start, documents, remove]
        running = start.click(lambda: [gr.update(interactive=False)] * len(lockable), None, lockable, **quiet)
        extraction = running.then(extract, state, [state, *result_out], concurrency_limit=1, **quiet)
        unlock = lambda: [gr.update(interactive=True)] * len(lockable)  # noqa: E731
        extraction.then(unlock, None, lockable, **quiet)
        clear.click(reset, None, [*all_out, drop, upload_errors], cancels=[extraction], **quiet).then(
            lambda: [gr.update(interactive=True)] * 2, None, [documents, remove], **quiet)

        for box in field_boxes:
            box.input(edit, [state, *field_boxes], [state, json_code, download, *field_boxes], **quiet)
        copy_json.click(None, json_code, None, js=COPY_JS)
        settings_button.click(lambda is_open: (not is_open, gr.update(visible=not is_open)), settings_open,
                              [settings_open, settings_panel], **quiet)

    demo.queue()
    return demo


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    build_ui(ExtractionPipeline.from_settings(settings), settings).launch(
        server_name="0.0.0.0", server_port=7860, **launch_kwargs(settings))


if __name__ == "__main__":
    main()
