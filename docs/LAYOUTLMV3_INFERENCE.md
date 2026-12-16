# LayoutLMv3 inference: model hand-off and preprocessing

**Status:** adapter written and tested with test doubles only. The trained model files are not installed,
`torch` and PaddleOCR are not installed here, and **no real inference has been run**.

## 1. Model directory

Copy the five exported files into `models/deai_layoutlmv3/` (git-ignored) and set
`DEAI_NER_PATH=models/deai_layoutlmv3`. Copy the files **into** the folder: it already holds
`deai_preprocessing.json`, which must not be deleted.

```
models/deai_layoutlmv3/
  config.json               from training  layoutlmv3, 21 BIO labels
  model.safetensors         from training  480.42 MB
  processor_config.json     from training  image processor settings (transformers 5 format)
  tokenizer.json            from training
  tokenizer_config.json     from training
  deai_preprocessing.json   ours           see section 2
```

## 2. Preprocessing

`deai_preprocessing.json`:

```json
{"box_granularity": "line", "max_length": 512}
```

`max_length` 512 is the confirmed training value. `box_granularity` is **not** a training setting and
is **an approximation, not a match** (see below). The adapter refuses to start without this file.

### Training compared with inference

| Item | Training (confirmed) | Inference | Match |
|---|---|---|---|
| Words | dataset tokens | OCR lines split on whitespace | approximate |
| Word order | dataset order | OCR reading order | **no** |
| Boxes | dataset boxes | OCR text-line boxes | **no** |
| Box scale | x/width, y/height x 1000, clamped | same (truncated to an integer) | yes, within 1 unit |
| Truncation / max length | True / 512 | True / 512 | yes |
| Padding | `max_length` | none (one page per call) | not identical; effect untested |
| `apply_ocr` | False | False | yes |
| Sub-tokens | first keeps the label, later `B-` become `I-` | first sub-token is read | yes |

### OCR line boxes are an approximation

The FATURA2 boxes are **field-block** boxes: every token of a block carries the same box.

- Single-line fields (total, dates, invoice number, seller name): a text line can be close to the
  block, but OCR may split one block into several lines or merge neighbours.
- Multi-line fields (buyer, bill-to, ship-to, total in words): OCR gives one box per line. Training
  labels start a new `B-` where the box changes, so these may come out as one entity per line.
- In the local parquet copy, the stored token order of all 8,600 training rows is grouped by field,
  not reading order. Inference uses reading order.

Expect lower accuracy on real documents than on the dataset test split. No sliding window: words past
512 sub-tokens are not classified (a warning is logged).

## Fields shown in the workspace

| Model label | Field | Text box shows |
|---|---|---|
| `INVOICE_NUMBER` | Invoice Number | without `Invoice number`, `INVOICE ID`, `INVOICE #` |
| `INVOICE_DATE` | Invoice Date | without `Invoice Date`, `Date` |
| `DUE_DATE` | Due Date | without `Due Date` |
| `SELLER_NAME` | Vendor Name | as extracted |
| `TOTAL` | Total Amount | without `TOTAL`, `BALANCE DUE`, `DUE_AMOUNT` |
| (none) | Currency | only if written in the total's text (e.g. `$`, `EUR`, `USD`) |
| (none) | Subtotal, Tax Amount | **Not supported by this model** (shown as their status after a run) |
| `SELLER_WEBSITE`, `TOTAL_WORDS`, `BUYER`, `BILL_TO`, `SHIP_TO` | Other entities | as extracted |

The JSON output keeps the raw entity text (`fields.*.value` and `entities[].text`). Trimming applies to
the text boxes only. A currency read from the total has `"confidence": null` and
`"derived_from": "total_amount"`. `POST /extract` returns raw entities and does no field mapping.

## Dependencies

The model was saved with transformers 5.20.2 and PyTorch 2.11.0. `requirements-ml.txt` requires
`transformers>=5.20,<6` and `torch>=2.6` (the minimum transformers 5 accepts).

## 3. Export cell for Kaggle (does not train)

Run in the session that still holds `/kaggle/working/deai_layoutlmv3`.

```python
import json, os, shutil, transformers, torch
d = "/kaggle/working/deai_layoutlmv3"
print(sorted(os.listdir(d)))
cfg = json.load(open(f"{d}/config.json"))
print(cfg["model_type"], len(cfg["id2label"]), cfg["id2label"])
print("transformers", transformers.__version__, "torch", torch.__version__)
# Only if preprocessor/tokenizer files are missing: save the SAME processor object used in training.
# processor.save_pretrained(d)
shutil.make_archive("/kaggle/working/deai_layoutlmv3_export", "zip", d)
```

## 4. API and workspace routing

`POST /extract` (`ExtractionPipeline.run`) and the workspace runner (`ui/service.py`) both call
`ExtractionPipeline.extract_entities(image, ocr)`: LayoutLMv3 gets the page image that OCR read plus its
boxes; a BERT extractor still gets the joined text only.

Cosmetic leftover, not changed: the UI labels the stage "BERT NER".

## 5. About the reported test numbers

98.51% is **token** accuracy. Most tokens are `O`, so it can be high while some fields are often wrong.
The 210/45/45 records were all drawn from the dataset's training split; unless they were separated by
template, test layouts were probably seen in training. Ask for per-field precision/recall/F1, and
measure on PaddleOCR output, not only on dataset words.
