# PaddleOCR evaluation on the 45 FATURA2 test invoices (Kaggle T4)

Measures how well PaddleOCR 3.x reads the 45 official test invoices compared with the ground-truth
tokens. It does not import anything from `src/`. The app's own wrapper
(`src/data_extraction_ai/ocr/paddle_engine.py`) also uses the PaddleOCR 3.x API.
Metric definitions, limitations and how to read results: [docs/OCR_EVALUATION_GUIDE.md](../../docs/OCR_EVALUATION_GUIDE.md).

Pinned versions: `paddlepaddle-gpu==3.3.1`, `paddleocr==3.8.0`, model `PP-OCRv5` (English). The script
chooses the CUDA wheel index (`cu126` or `cu118`) from the NVIDIA driver version at run time.
These pins were checked against PyPI and the PaddlePaddle wheel index, **not on a live Kaggle session**:
run the preflight and smoke steps below before trusting a full run.

## PaddleOCR 3.x usage

The evaluation script creates and calls PaddleOCR like this:

```python
from paddleocr import PaddleOCR

ocr = PaddleOCR(
    lang="en",
    ocr_version="PP-OCRv5",
    device="gpu:0",                       # the app uses "cpu" unless DEAI_OCR_USE_GPU=true
    use_doc_orientation_classify=False,   # no rotating or unwarping, so boxes match the input image
    use_doc_unwarping=False,
    use_textline_orientation=False,
)
results = ocr.predict("invoice.jpg")      # call predict(); one result per input image
```

Each result carries `rec_texts`, `rec_scores` and `rec_polys`: the text, confidence and polygon of
every recognised line.

## 1. On your laptop: build the upload ZIP (originals are only read)

```powershell
.\.venv\Scripts\python kaggle\ocr_eval\stage_kaggle_zip.py
```

Creates `data\ocr_eval_kaggle\fatura2_test45_ocr_eval.zip` (git-ignored) containing
`data/test.jsonl`, `data/images/*.jpg` (45), `data/manifest.json` (SHA-256 of every file) and `code/`.
Rebuild the zip after any change to the three Python files in this folder.

## 2. On Kaggle

1. kaggle.com -> **Datasets -> New Dataset**, upload the ZIP (Kaggle unpacks it), title e.g. `fatura2-test45-ocr-eval`, keep it **Private**.
2. **Code -> New Notebook**. Right panel: **Add Input** -> your dataset.
3. **Session options**: Accelerator **GPU T4 x2** (one GPU is used), **Internet: On** (needed for pip and for the model download), Persistence: none.
4. Run these cells in order (each `!python` call is a fresh process, so the install takes effect):

```python
# Cell 1: locate the code and check the environment (Python 3.12/3.13, T4 visible, wheel index chosen)
import glob
CODE = glob.glob("/kaggle/input/**/code/run_paddleocr_eval.py", recursive=True)[0]
print(CODE)
!python {CODE} --preflight
```

```python
# Cell 2: install the pinned packages (takes a few minutes). If it prints PREFLIGHT FAILED, stop and read the message.
!python {CODE} --install
```

```python
# Cell 3: smoke test on ONE image (loads models, prints the first OCR lines, writes nothing)
!python {CODE} --smoke
```

```python
# Cell 4: full run: OCR all 45 images, then evaluate
!python {CODE}
```

5. Outputs are in `/kaggle/working/ocr_eval_out/` (visible under **Output**; use **Save Version -> Save & Run All (Commit)** or download from the file browser):

| Path | Content |
|---|---|
| `ocr_outputs/<doc id>.json` | OCR lines (text, score, polygon), image SHA-256, runtime |
| `eval/per_document.csv` | one row per invoice: word counts, exact word match rate, precision, F1, CER/WER (both variants), entity-word counts |
| `eval/summary.json` | primary and secondary metrics, per-template results, definitions, limitations, versions |
| `eval/entity_recall.json` | entity-word and whole-entity recall per label, overall and per template |
| `eval/unmatched_words.json` | most frequent ground-truth words OCR missed / OCR words without a partner |
| `run_metadata.json` | Python, GPU, driver, library versions, OCR options, runtime |

Re-score saved outputs without OCR (CPU): `!python {CODE} --evaluate-only`.
Options: `--ocr-version PP-OCRv6` (compare the newer model), `--input-dir`, `--output-dir`.

## 3. Safety

* The input dataset is read-only on Kaggle and is checked against `manifest.json` hashes before any OCR; a mismatch aborts.
* Results go to a separate output directory; the evaluator refuses to write into the folder holding `test.jsonl` or the images.
* No original annotation or image is ever modified. Bring `summary.json` and `per_document.csv` back to the project and share them; the report is written afterwards.

## 4. If something fails

| Symptom | Likely cause |
|---|---|
| `PREFLIGHT FAILED: Python 3.x is not in [...]` | Kaggle image uses a Python without a pinned GPU wheel; set the notebook environment to the latest image or tell me the version |
| `no NVIDIA driver found` | Accelerator not set to GPU |
| pip cannot find `paddlepaddle-gpu==3.3.1` | the Paddle wheel index was unreachable (Internet off) or the index changed; pins are in `run_paddleocr_eval.py` |
| `paddlepaddle was installed without CUDA support` | a CPU wheel was installed first; restart the session and rerun Cell 2 |
| `KeyError: 'rec_texts'` in smoke | result format differs in the installed version; send me the smoke output |
