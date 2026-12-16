# OCR Evaluation Guide (PaddleOCR 3.x on the 45 FATURA2 test invoices)

- **Status:** code and tests ready; **the evaluation has not been run yet** (no PaddleOCR on the laptop, no Kaggle run). No result numbers exist yet; this file defines how they are computed and how to read them.
- **Scope:** the 45 official test invoices only (`test-00` ... `test-06`). Train/validation/test splits, annotations and images are not changed.
- **Run instructions:** [kaggle/ocr_eval/README.md](../kaggle/ocr_eval/README.md)
- **Code:** `kaggle/ocr_eval/` (`ocr_text_metrics.py`, `ocr_evaluation.py`, `run_paddleocr_eval.py`, `stage_kaggle_zip.py`), tests in `tests/test_ocr_eval.py` (28 tests).
- **Relation to the app:** the evaluation code does not import anything from `src/`. The app's `PaddleOCREngine` (`src/data_extraction_ai/ocr/paddle_engine.py`) uses the same PaddleOCR 3.x calls: the constructor with `ocr_version` and `device`, orientation, unwarping and text-line orientation switched off, and `.predict()`. It defaults to `lang="en"`, `PP-OCRv5` and CPU (`DEAI_OCR_LANG`, `DEAI_OCR_VERSION`, `DEAI_OCR_USE_GPU`) and passes an in-memory image rather than a file path. It has only been tested with a stand-in module, not with PaddleOCR installed.
- **App dependencies:** `requirements-ml.txt` requires `paddlepaddle>=3.0` (the CPU package) and `paddleocr>=3.0,<4`. These are ranges, not the evaluation's exact pins (section 2), so the app may install different versions from the ones evaluated.

## 1. What is compared

For each test invoice: **OCR output** (text lines PaddleOCR reads from the original JPEG) versus the **ground-truth tokens** (`tokens` in `test.jsonl`, generator text in our stored order, with `table`/`logo` placeholders removed). Both sides are turned into words by NFKC normalisation and whitespace splitting. Case and punctuation are kept, because dates and ids are case-sensitive.

## 2. Environment compatibility check (done before pinning)

Checked on 2026-12-14 from primary sources. **Not tested on a live Kaggle session**; the notebook's `--preflight` and `--smoke` steps exist to catch drift.

| Item | Finding | Source |
|---|---|---|
| Kaggle image Python | The current `Kaggle/docker-python` image is built on a Colab runtime base with Python **3.13** (`/usr/local/lib/python3.13/dist-packages`). Older pinned notebook images may use 3.12 or earlier. | `Dockerfile.tmpl` in github.com/Kaggle/docker-python |
| Kaggle CUDA | The image sets `CUDA_HOME=/usr/local/cuda` and takes the NVIDIA driver from the host at run time; **the CUDA toolkit version is not stated in the repo**. So the driver is read at run time. | same |
| GPU | Kaggle offers T4 (up to 2). T4 is compute capability 7.5, supported by Paddle's CUDA 11.8 and 12.6 builds. | Kaggle docs / vendor info (secondary) |
| `paddlepaddle-gpu` | PyPI only has **2.6.2** (old). 3.x GPU wheels are on `https://www.paddlepaddle.org.cn/packages/stable/<cu118\|cu126\|cu129\|cu130>/`. **3.3.1** has `cp312` and `cp313` `linux_x86_64` wheels on **cu118 and cu126** (verified by listing the index). | PyPI JSON; Paddle wheel index |
| `paddleocr` | **3.8.0** (released 2026-12-03), `requires_python >=3.9`, needs `paddlex>=3.8,<3.9`. | PyPI JSON |
| API | In 3.8.0 `PaddleOCR(lang=..., ocr_version=..., device=..., use_doc_orientation_classify=..., use_doc_unwarping=..., use_textline_orientation=...)` and `.predict(input)` exist (read from the source archive, not installed). With `lang="en"` and no `ocr_version`, **PP-OCRv6** is selected, so the script sets `ocr_version="PP-OCRv5"` explicitly (English mobile recogniser) and offers `--ocr-version PP-OCRv6` for comparison. | paddleocr-3.8.0 sdist |
| Result format | `rec_texts`, `rec_scores`, `rec_polys` per result (PaddleOCR 3.x docs). The parser also accepts `result.json["res"]`. | PaddleOCR 3.0 docs |

**Pins:** `paddlepaddle-gpu==3.3.1` (index `cu126` when the driver is >= 525, else `cu118` for >= 450), `paddleocr==3.8.0`, Python 3.12 or 3.13 only. `--preflight` aborts with a clear message on any other Python, non-Linux/x86_64 host or missing GPU/driver. 3.8.0 is only days old and untested together with Paddle 3.3.1 by me; if the smoke step fails, the fallback is an older `paddleocr` 3.x pin, changed in one constant.

## 3. Metrics

### Primary (order-free)

- **Multiset word matching.** Words are counted, not de-duplicated. One OCR word instance can satisfy at most one ground-truth word. `matched = sum over distinct words of min(count_gt, count_ocr)`. Example: ground truth has `USD` three times, OCR has it once: matched = 1.
- **Exact word match rate** = `matched / ground-truth words`. This is the bag-of-words recall: the share of ground-truth words that OCR reproduced character for character (after normalisation), regardless of position.
- **Precision** = `matched / OCR words`; **F1** = harmonic mean. A casefolded F1 is also stored to show how much is only a capitalisation difference.
- **Entity-word recall.** Take the ground-truth words that lie inside entity spans (any `B-`/`I-` tag; 8 labels, GSTIN has none). Entity-word recall = the share of those words that are matched exactly in the OCR multiset, reported per label, per template and pooled. Companion: **entity exact recall** = share of whole entities for which every word is matched.
  - The same string can occur inside and outside an entity (`USD`, repeated amounts). Two deterministic allocations are therefore reported: **entity-first** (entity words claim OCR instances first, optimistic) and **others-first** (conservative). The true value lies between them; a wide gap means duplicate strings are ambiguous for that label.
- **Order-insensitive CER / WER.** Sort the words of both sides alphabetically, then Levenshtein distance divided by reference length (characters, with single spaces, for CER; words for WER). Removes reading-order errors from the comparison.

### Secondary (order-dependent)

- **Standard CER / WER**: ground-truth words in stored order versus OCR words in PaddleOCR line order. Because the stored order is only an approximation of reading order, these numbers mix recognition errors with ordering differences. Aggregates are micro (pooled errors / pooled reference length) and macro (mean, median, min, max of documents). Values above 1 are possible when OCR adds many words.

Per document: `eval/per_document.csv`. Per template: `summary.json`. Missed and spurious words: `unmatched_words.json`.

## 4. How to read entity recall (important)

Entity-word recall is an **OCR limitation indicator**, not an extraction-accuracy ceiling or guarantee.

- It only asks "is the exact word available among OCR words?". A word can be recalled and still be extracted wrongly (wrong field chosen, merged or split span, duplicated amount).
- A word that is not recalled might still be extracted correctly after OCR error repair or by context, and the later extraction metrics will be computed on the model's predictions, not on this number.
- Low recall for a label means the OCR itself loses that text, so improvement must come from OCR settings, image preprocessing or a different OCR model, not from BERT. High recall means the OCR is unlikely to be the main bottleneck on this synthetic data. I do not set a pass/fail threshold; decide one after seeing the per-label numbers, and report it with this caveat.

## 5. Limitations (also embedded in every `summary.json`)

1. **Synthetic invoices.** Clean generator layouts, fixed fonts, few vendor strings, EUR/USD/`$` only. OCR on real scans or photos will be worse; this test says nothing about them.
2. **Approximate reading order.** The stored token order comes from field-block boxes sorted PaddleOCR-style, not from real word positions. Standard CER/WER depend on it, which is why they are secondary.
3. **Removed `table` / `logo` placeholders.** The ground truth does not contain text printed inside table and logo regions. OCR text from those regions is counted as extra OCR words: it lowers precision and adds insertions to CER/WER, but does not affect recall or entity recall. Precision and standard CER/WER therefore overstate OCR errors.
4. **Exact string matching.** OCR splitting or merging words differently (`Total:` vs `Total`, `$10.00` vs `$ 10.00`) counts as a miss even when characters are close. Character-level order-insensitive CER partly compensates.
5. **Ground truth is generator text**, not human-transcribed; any difference between the printed image and the stored text (rendering effects) appears as OCR error.
6. **Small sample:** 45 documents, 7 templates; per-label counts are small (see the entity counts in `entity_recall.json`). Treat differences of a few points as noise.
7. **OCR settings:** orientation classification, unwarping and text-line orientation are switched off (images are upright and flat); defaults otherwise. Results hold for those settings and model version (`PP-OCRv5` English, recorded in `run_metadata.json`).

## 6. Data safety

`stage_kaggle_zip.py` only reads the originals and writes a new, deterministic ZIP under `data/ocr_eval_kaggle/` (git-ignored); it refuses to write inside the annotation or image folders. On Kaggle the script verifies SHA-256 hashes from the manifest before running, writes only to `ocr_eval_out/`, and the evaluator refuses output folders that contain or sit under the input files. Tests prove the originals are byte-identical after staging and evaluation.
