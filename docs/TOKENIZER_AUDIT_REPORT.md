# Tokenizer Audit Report (bert-base-uncased)

- **Date:** 2026-12-14
- **Scope:** do the 300 prepared FATURA2 documents fit and align with the BERT tokenizer? No model was loaded or trained; no annotation file was modified (SHA-256 of `train/val/test.jsonl` and `labels.json` checked before and after).
- **Result:** **0 alignment problems in 300 documents. 0 documents exceed 512 sub-tokens. No chunking is required.** Longest document: 280 sub-tokens (55% of the limit).

## 1. Setup

| Item | Value |
|---|---|
| Tokenizer | `bert-base-uncased` via `transformers.AutoTokenizer` (fast tokenizer, class `BertTokenizer`, vocab 30,522, lower-casing on) |
| Downloaded | tokenizer files only (702 KB in the HF cache), **no model weights** |
| Call used | `tokenizer(words, is_split_into_words=True, truncation=False, add_special_tokens=True)`; sub-token alignment via `word_ids()` |
| Length counted | **including** `[CLS]` and `[SEP]` (the number that must be <= 512) |
| Script | `scripts/audit_tokenizer.py` (writes `data/annotations/tokenizer_audit.json`, git-ignored) |
| Tests | `tests/test_fatura2_tokenizer_alignment.py` (11 tests) |

### Package changes (virtualenv `.venv`)

Installed with `pip install transformers` (no PyTorch, no PaddleOCR). `pip check`: no broken requirements. Nothing was upgraded or removed; `huggingface_hub 2.7.0` was already present and satisfied the requirement.

| Added | Version | Why |
|---|---|---|
| `transformers` | 5.27.1 | tokenizer loading |
| `tokenizers` | 0.23.3 | fast tokenizer backend (gives `word_ids()`) |
| `safetensors` | 0.8.0 | hard dependency of transformers |
| `regex` | 2026.12.10 | hard dependency of transformers |
| `kernels` | 0.19.1 | pulled in by transformers 5 |
| `typer`, `rich`, `markdown-it-py`, `mdurl`, `shellingham`, `tomlkit` | 0.29.3, 15.0.0, 4.3.0, 0.1.2, 1.5.4, 0.15.3 | CLI helpers pulled in by transformers 5 / kernels |

`requirements*.txt` were **not** edited (not requested). `transformers` is already imported lazily by `src/data_extraction_ai/models/`; before training it should be listed in a requirements file together with `torch`.

## 2. Sub-token length statistics (no truncation, with `[CLS]`/`[SEP]`)

| Split | Docs | Min | Max | Mean | Median | 95th pct | **> 512** |
|---|---|---|---|---|---|---|---|
| train | 210 | 55 | 280 | 137.8 | 130 | 208 | **0** |
| val | 45 | 108 | 217 | 151.7 | 146 | 209 | **0** |
| test | 45 | 107 | 248 | 151.7 | 141 | 229 | **0** |

Words per document (mean): train 63.4, val 66.7, test 74.2. Sub-tokens per word (mean): 2.17, 2.28, 2.04. Longest documents: train `fatura2-train-08290` (280, template `train-41`), val `fatura2-train-01784` (217, `train-08`), test `fatura2-test-01270` (248, `test-06`).

**Documents requiring chunking: none.** The script lists any document above 512 under `over_512_docs`; the list is empty.

Caveat: these lengths use the clean ground-truth words. Real PaddleOCR output may add or split words, and the earlier plan to check OCR text on val/test images is still open. The largest document would have to grow 83% to reach 512. Sliding-window chunking is therefore not implemented; the training code should still use `truncation=True, max_length=512` as a safety net and log the number of truncated documents (expected 0).

## 3. Word-to-sub-token alignment (verified for all 300 documents)

Per document the audit re-derives and checks:

| Check | Result |
|---|---|
| `input_ids`, `word_ids`, `labels` have equal length | pass |
| `[CLS]` first, `[SEP]` last, exactly 2 special positions with `word_id = None` | pass |
| `word_ids` never decrease (word order preserved) | pass |
| Every word produced at least one sub-token (**0 words lost**, so no entity can vanish) | pass |
| `[UNK]` produced for any word (**0 words**, none of the `$`, `#`, `%`, `_`, `@` etc. forms is unknown) | pass |
| First sub-token of each unmasked word carries the word's label id | pass |
| Non-first sub-tokens of unmasked words are `-100` (first-sub-token-only policy) | pass |
| Special tokens are `-100` | pass |
| Rebuilding word tags from the supervised sub-tokens equals the original `ner_tags` for every unmasked word | pass |

Supervised sub-tokens (label != -100): train 13,291, val 3,000, test 3,339.

## 4. Loss-mask propagation (verified)

| Split | Masked words | Masked sub-tokens | Result |
|---|---|---|---|
| train | 24 (12 documents) | 60 | every one is `-100` |
| val | 0 | 0 | n/a |
| test | 0 | 0 | n/a |

The 24 masked words (due amount and the currency after it) split into 60 sub-tokens, for example `130.42` becomes `130`, `.`, `42`. All 60 get `-100`; the key word before them (`BALANCE_DUE`) stays supervised on its first sub-token. A masked word never has a supervised sub-token, whichever policy is used (the tests also cover label-all-sub-tokens).

The audit itself was tested: the tests monkeypatch the label function with two broken versions (mask ignored; all sub-tokens supervised) and assert that the audit reports `masked word ... has supervised sub-token` and `supervised non-first sub-token`.

## 5. Policy the training code must follow

1. Tokenize with `is_split_into_words=True` on the `tokens` list; take `word_ids()` from the same call.
2. Build labels with `scripts/loss_mask.py::word_labels_to_token_labels(..., label_all_subtokens=False)` (or an exact copy): first sub-token of unmasked words gets the label id, everything else `-100`.
3. Use `labels.json` order as `id2label` (19 labels, `O` = 0).
4. Evaluate at word level using the first sub-token's prediction; skip words with `loss_mask == 0`.
5. Do not drop or re-split words before tokenizing; the lower-casing of `bert-base-uncased` also lower-cases entity text, so recover entity strings from the original `tokens`, not from decoded sub-tokens.

## 6. Limitations

- Lengths come from ground-truth words, not OCR output (see section 2).
- The audit covers `bert-base-uncased` only. A cased or multilingual tokenizer would change lengths and `[UNK]` behaviour; re-run `scripts/audit_tokenizer.py` after changing `MODEL`.
- `[UNK]`-free here depends on the dataset's limited character set (Latin, ASCII-like). Real invoices with other scripts would produce `[UNK]`.
- The tests that need the tokenizer skip themselves if `transformers` or the cached tokenizer files are missing; the tests that need the data skip if `data/annotations/` is absent.

## 7. Reproduce

```powershell
.\.venv\Scripts\python scripts\audit_tokenizer.py     # exit code 0 = no problems
.\.venv\Scripts\python -m pytest tests\test_fatura2_tokenizer_alignment.py -q
```
