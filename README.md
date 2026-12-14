# Data Extraction AI

Document data extraction: **PaddleOCR** reads text from an image, a **BERT** classifier
identifies the document type, and a **BERT** token-classification model extracts entities
(BIO tagging). Built without any ready-made extraction pipeline.

> Status: foundation only. No models or datasets are downloaded and no training is included yet.

## Layout

```
src/data_extraction_ai/
  config.py          settings (env prefix DEAI_, .env supported)
  logging_config.py  logging setup
  schemas.py         pydantic data structures
  ocr/               OCREngine protocol + PaddleOCR wrapper (lazy import)
  models/            DocumentClassifier, EntityExtractor, BIO decoding
  pipeline.py        image -> OCR -> classify -> extract
  api/               FastAPI app (GET /health, POST /extract)
  ui/                Gradio UI
app.py               Hugging Face Spaces entrypoint
tests/               pytest suite (no ML deps required)
models/ data/        local checkpoints / datasets (git-ignored)
```

## Setup (Python 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-dev.txt   # API + tests only
pip install -r requirements-ml.txt    # add when running real OCR/models/UI
copy .env.example .env
```

## Run

```powershell
pytest                                                   # tests
uvicorn data_extraction_ai.api.main:app --app-dir src    # API -> http://127.0.0.1:8000/health
python -m data_extraction_ai.ui.app                      # Gradio UI (needs requirements-ml.txt)
```

`POST /extract` returns **503** until `DEAI_CLASSIFIER_PATH` and/or `DEAI_NER_PATH` point at
local fine-tuned checkpoint directories. Models are loaded with `local_files_only=True`.

## Fine-tuning plan (Kaggle T4)

The model classes load any HF checkpoint whose config carries `id2label`, so training is
decoupled from serving:

1. Fine-tune `bert-base-*` on Kaggle (`AutoModelForSequenceClassification` for classes,
   `AutoModelForTokenClassification` with BIO labels for entities).
2. `save_pretrained()` the model + tokenizer, download the folder into `models/`.
3. Set `DEAI_CLASSIFIER_PATH` / `DEAI_NER_PATH` and restart.

## Deployment (Hugging Face Spaces)

Gradio SDK Space; `app.py` is the entrypoint. Add the model checkpoints to the Space
(or a private model repo) and set the `DEAI_*` variables as Space secrets/variables.
