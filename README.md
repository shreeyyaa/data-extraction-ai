# Data Extraction AI

Extracts key fields from invoices. **PaddleOCR** reads the text and its position on the page, and a
fine-tuned **LayoutLMv3** token-classification model labels the words. Results are available through
a FastAPI service and a Gradio workspace, where they can be reviewed, edited and downloaded as JSON.

> **Status: experimental, work in progress.** The code is tested with stand-in models. End-to-end
> inference with the trained model has **not** been verified, no extraction accuracy is claimed, and
> the project is **not production ready**.

## Purpose

Reading invoice numbers, dates, parties and totals by hand is slow and error-prone. This project
explores doing it with separate OCR and layout-aware models that are wired together in code, without
a ready-made document extraction pipeline.

## Architecture

```
image / PDF page
   -> PaddleOCR (PP-OCRv5)     text lines + bounding boxes
   -> preprocessing            words, boxes scaled to 0-1000
   -> LayoutLMv3               one BIO label per word (page image + words + boxes)
   -> entity decoding          entities with text and confidence
   -> FastAPI JSON  or  Gradio workspace
```

- The extractor is chosen from the model's `config.json`: LayoutLMv3 receives the page image and OCR
  boxes; any other token-classification checkpoint (for example BERT) receives the text only.
- A BERT document classifier can be plugged in as an optional step. No trained classifier is provided.
- Models load from local folders only. PaddleOCR downloads its own OCR models on first use.

```
src/data_extraction_ai/
  config.py, schemas.py, pipeline.py, logging_config.py
  ocr/        OCR interface and PaddleOCR 3.x wrapper
  models/     LayoutLMv3 and BERT adapters, preprocessing, BIO decoding
  api/        FastAPI app
  ui/         Gradio workspace
app.py        workspace entry point
scripts/      FATURA2 data preparation, validation and tokenizer audit
kaggle/       OCR evaluation kit for Kaggle
tests/        pytest suite
docs/         dataset, inference and evaluation notes
models/       local model folders (weights are not in this repository)
data/         local datasets (not in this repository)
```

## Extraction fields

The LayoutLMv3 model uses 21 BIO labels (10 entity types plus `O`).

| Workspace field | Model label | Notes |
|---|---|---|
| Invoice Number | `INVOICE_NUMBER` | |
| Invoice Date | `INVOICE_DATE` | |
| Due Date | `DUE_DATE` | |
| Vendor Name | `SELLER_NAME` | |
| Total Amount | `TOTAL` | |
| Currency | none | Shown only when written in the total's text, such as `$`, `EUR` or `USD` |
| Subtotal | none | **Not supported by this model** |
| Tax Amount | none | **Not supported by this model** |

`SELLER_WEBSITE`, `TOTAL_WORDS`, `BUYER`, `BILL_TO` and `SHIP_TO` are listed under "Other entities".

The workspace text boxes drop printed keys (`Due Date 06-Dec-2018` is shown as `06-Dec-2018`). The
JSON keeps the raw extracted text. `POST /extract` returns raw entities with no field mapping.

## Limitations

- **Real inference is not yet verified.** The adapter has only been exercised with test doubles.
- **Subtotal and Tax Amount are not supported.**
- **Preprocessing does not match training exactly.** Training used the dataset's field-block boxes
  and token order; inference uses OCR line boxes in reading order. Multi-line fields such as
  addresses may be split, and accuracy on real documents may be noticeably lower than in training.
- **Narrow training data.** The model was fine-tuned on a small sample of the synthetic-template
  FATURA2 invoice dataset. Behaviour on other layouts, languages or scan quality is unknown.
- Long pages are truncated at 512 sub-tokens.
- The API accepts images only. The workspace also accepts PDF files of up to 20 pages.
- Training code and trained weights are not part of this repository.
- The OCR evaluation kit has not been run on Kaggle yet.
- No deployment has been set up, and the API has no authentication.

Details: [docs/LAYOUTLMV3_INFERENCE.md](docs/LAYOUTLMV3_INFERENCE.md).

## Installation

Requires Python 3.12. Commands are for Windows PowerShell.

```powershell
git clone https://github.com/shreeyyaa/data-extraction-ai.git
cd data-extraction-ai
py -3.12 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements-dev.txt   # API and tests
pip install -r requirements-ml.txt    # OCR, models and workspace (large download)
copy .env.example .env
```

The full ML installation has not yet been verified end to end. For GPU use, install the matching
GPU builds of PyTorch and PaddlePaddle.

### Model files

The trained weights are **not included**; they are intended to be hosted separately on Hugging Face.
Copy the exported files **into** `models/deai_layoutlmv3/`, next to the `deai_preprocessing.json`
that is already there:

```
models/deai_layoutlmv3/
  config.json
  model.safetensors
  processor_config.json
  tokenizer.json
  tokenizer_config.json
  deai_preprocessing.json   (in this repository; keep it)
```

Then set this in `.env`:

```
DEAI_NER_PATH=models/deai_layoutlmv3
```

## Running

Run these from the project folder.

```powershell
python app.py     # workspace: http://127.0.0.1:7860
uvicorn data_extraction_ai.api.main:app --app-dir src   # API: http://127.0.0.1:8000
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Service status and which models are configured |
| `POST /extract` | Upload an image (field `file`); returns OCR text and entities |

Without a configured model, `/extract` returns `503` and the workspace runs OCR only. Settings are
listed in [.env.example](.env.example).

## Testing

```powershell
pytest
```

The tests use stand-in OCR and model objects, so they need no weights or GPU. They check the code,
**not** extraction accuracy. Tests that need optional packages or the local dataset are skipped.

| Environment (checked 16 December 2026, Windows) | Result |
|---|---|
| Clean copy, `requirements-dev.txt` only | 122 passed, 24 skipped |
| Development machine with UI packages and local data | 174 passed |

The dataset scripts in `scripts/` also need `pyarrow` and `huggingface_hub`, and the tokenizer audit
needs `transformers`.

## Documentation

- [LayoutLMv3 inference and preprocessing](docs/LAYOUTLMV3_INFERENCE.md)
- [Dataset schema](docs/DATASET_SCHEMA.md), [inspection](docs/DATASET_INSPECTION.md) and
  [preparation report](docs/DATASET_PREPARATION_REPORT.md). These describe a data preparation
  experiment in this repository (19 labels), which is not the split or label set of the trained
  21-label model.
- [Tokenizer audit](docs/TOKENIZER_AUDIT_REPORT.md)
- [OCR evaluation guide](docs/OCR_EVALUATION_GUIDE.md)

## Licensing

No project license has been chosen yet. Icons are from Lucide (see
[their license](src/data_extraction_ai/ui/assets/icons/LICENSE)). Check the terms of the FATURA2
dataset and the LayoutLMv3 base model before using or sharing trained weights.
