# Dataset Schema: Invoice Extraction

This document defines how invoice data is labelled for the **BERT token-classification (NER)** model.
Follow it exactly so annotations, training code and the API all agree.

Pipeline reminder: `invoice image -> PaddleOCR -> words -> BERT NER -> entities`.
The NER model never sees the image, only the **OCR words**. Annotate what OCR actually produces,
not what a human would read from the image.

## 1. Folder layout

```
data/
  raw/invoices/        original images / PDFs, never edited
  processed/invoices/  OCR output + final train/val/test JSONL files
  annotations/         annotation-tool exports and the label list
```

## 2. Entity fields

| Label | Purpose | Annotate | Do NOT annotate |
|---|---|---|---|
| `VENDOR_NAME` | Who issued the invoice (seller). | Company name in the header / "From" block, e.g. `Sharma Traders Pvt Ltd`. | Buyer / "Bill To" name, address lines. |
| `INVOICE_NUMBER` | Unique invoice ID. | The value only, e.g. `INV-2024-0457`. | The words `Invoice No:`; PO or order numbers. |
| `INVOICE_DATE` | Date the invoice was issued. | Date as printed, e.g. `15/03/2024`, `15 Mar 2024`. | Due date, ship date. |
| `DUE_DATE` | Payment deadline. | Date as printed. Skip if the invoice has none. | Payment terms text like `Net 30` (only tag a real date). |
| `GSTIN` | Vendor's 15-character Indian GST ID. | The vendor's GSTIN, e.g. `27AABCS1234F1Z5`. | Buyer's GSTIN, PAN, other tax IDs. |
| `SUBTOTAL` | Amount before tax. | Number only, e.g. `10,000.00`. | Line-item amounts. |
| `TAX_AMOUNT` | Total tax charged. | The overall tax amount; if only CGST + SGST are shown, tag each as `TAX_AMOUNT`. | Tax percentages (`18%`), tax rate labels. |
| `TOTAL_AMOUNT` | Final payable amount. | Grand total / amount due, number only. | Subtotal, balance brought forward. |
| `CURRENCY` | Currency of the amounts. | One token next to the total: `INR`, `USD`, `₹`, `$`. | Every currency symbol on the page (see rule below). |

Rules for numbers: tag the value exactly as OCR produced it (`11,800.00`); normalising to
`11800.00` happens later in post-processing, never in the labels.

Rule for `CURRENCY`: tag **only one** occurrence, the one nearest `TOTAL_AMOUNT`. If the symbol is glued
to the number (`₹11,800.00` as one OCR token), tag the whole token as `TOTAL_AMOUNT` and leave `CURRENCY`
absent for that document (do not split OCR tokens by hand).

If a field appears several times (e.g. total printed twice), tag the **first/most prominent**
occurrence and leave the others `O`. Be consistent across the whole dataset.

## 3. BIO tagging

Every word gets exactly one tag:

- `B-ENTITY`: **B**eginning, the first word of an entity.
- `I-ENTITY`: **I**nside, a following word of the same entity.
- `O`: **O**utside, not part of any entity.

Example: `Sharma Traders Pvt Ltd` becomes `B-VENDOR_NAME I-VENDOR_NAME I-VENDOR_NAME I-VENDOR_NAME`.

Rules:
- `I-X` must follow `B-X` or `I-X` of the **same** type. Never start an entity with `I-`.
- Single-word entities use only `B-` (e.g. `B-INVOICE_NUMBER`).
- Entities never overlap and a word has only one label.

### Label list (19 labels, fixed order, so ids stay stable)

```
O
B-VENDOR_NAME   I-VENDOR_NAME
B-INVOICE_NUMBER  I-INVOICE_NUMBER
B-INVOICE_DATE  I-INVOICE_DATE
B-DUE_DATE      I-DUE_DATE
B-GSTIN         I-GSTIN
B-SUBTOTAL      I-SUBTOTAL
B-TAX_AMOUNT    I-TAX_AMOUNT
B-TOTAL_AMOUNT  I-TOTAL_AMOUNT
B-CURRENCY      I-CURRENCY
```

Save this list as `data/annotations/labels.json` when annotation starts; training builds
`label2id` / `id2label` from it. The model checkpoint stores `id2label`, which is what
`EntityExtractor` in this project reads at inference.

## 4. Aligning OCR text with BIO labels

1. **Unit of annotation = one OCR word** (PaddleOCR returns text lines/boxes; split each line on
   whitespace into words). `tokens[i]` and `ner_tags[i]` must have the **same length**.
2. **Keep OCR order** (top-to-bottom, left-to-right) and keep the text as OCR produced it, including
   typos. Do not correct spelling during annotation.
3. **Label by word**, not character. If an entity is only part of a word (e.g. `GSTIN:27AABCS1234F1Z5`
   glued together), prefer fixing the tokenisation (split on `:`) in the preprocessing step so every
   word is cleanly inside or outside an entity. Use the same splitting rule for training and inference.
4. **Subword alignment (BERT):** the BERT tokenizer splits words into sub-tokens (`INV-2024-0457` ->
   several pieces). At training time use `is_split_into_words=True` and `word_ids()`:
   the **first** sub-token of each word gets the word's label id; remaining sub-tokens and special tokens
   (`[CLS]`, `[SEP]`, padding) get `-100` so the loss ignores them. At inference, read the prediction of the
   first sub-token of each word.
5. **Length:** BERT-base accepts 512 sub-tokens. Invoices longer than that must be split into chunks
   (e.g. 400 sub-tokens with ~50 overlap) in the preprocessing step, but the chunks of one invoice must stay
   in the same split (see section 7).

## 5. Worked example

Fictional invoice, OCR words with labels:

| # | Word | Tag |
|---|---|---|
| 0 | TAX | O |
| 1 | INVOICE | O |
| 2 | Sharma | B-VENDOR_NAME |
| 3 | Traders | I-VENDOR_NAME |
| 4 | Pvt | I-VENDOR_NAME |
| 5 | Ltd | I-VENDOR_NAME |
| 6 | GSTIN: | O |
| 7 | 27AABCS1234F1Z5 | B-GSTIN |
| 8 | Invoice | O |
| 9 | No: | O |
| 10 | INV-2024-0457 | B-INVOICE_NUMBER |
| 11 | Date: | O |
| 12 | 15/03/2024 | B-INVOICE_DATE |
| 13 | Due | O |
| 14 | Date: | O |
| 15 | 14/04/2024 | B-DUE_DATE |
| 16 | Subtotal: | O |
| 17 | 10,000.00 | B-SUBTOTAL |
| 18 | GST | O |
| 19 | 18%: | O |
| 20 | 1,800.00 | B-TAX_AMOUNT |
| 21 | Total: | O |
| 22 | INR | B-CURRENCY |
| 23 | 11,800.00 | B-TOTAL_AMOUNT |

Note: `18%` is a rate, not an amount, so it stays `O`; `Invoice No:` is a label, so only the value is tagged.

## 6. JSONL annotation format

One JSON object per line, one invoice per object (UTF-8, no trailing commas, no pretty-printing).
The example above as a single line:

```json
{"id": "inv_000123", "source_file": "raw/invoices/inv_000123.png", "vendor_group": "sharma_traders", "ocr_engine": "paddleocr", "tokens": ["TAX","INVOICE","Sharma","Traders","Pvt","Ltd","GSTIN:","27AABCS1234F1Z5","Invoice","No:","INV-2024-0457","Date:","15/03/2024","Due","Date:","14/04/2024","Subtotal:","10,000.00","GST","18%:","1,800.00","Total:","INR","11,800.00"], "ner_tags": ["O","O","B-VENDOR_NAME","I-VENDOR_NAME","I-VENDOR_NAME","I-VENDOR_NAME","O","B-GSTIN","O","O","B-INVOICE_NUMBER","O","B-INVOICE_DATE","O","O","B-DUE_DATE","O","B-SUBTOTAL","O","O","B-TAX_AMOUNT","O","B-CURRENCY","B-TOTAL_AMOUNT"], "bboxes": null}
```

| Field | Required | Meaning |
|---|---|---|
| `id` | yes | Unique per invoice. |
| `source_file` | yes | Path of the original image, relative to `data/`. |
| `vendor_group` | yes | Normalised vendor/template key (lowercase, underscores). Used for splitting (section 7). |
| `ocr_engine` | yes | Which OCR produced the tokens. |
| `tokens` | yes | List of OCR words. |
| `ner_tags` | yes | BIO tag **strings** (not ids), same length as `tokens`. Strings keep files readable and independent of label order. |
| `bboxes` | optional | `[x_min, y_min, x_max, y_max]` per token; `null` for now (reserved for layout-aware models later). |

Validation checks to run before training (to be implemented as a script later):
equal lengths; every tag is in the label list; no `I-X` without a preceding `B-X`/`I-X`;
no duplicate `id`; each document has at most one `B-INVOICE_NUMBER`, `B-INVOICE_DATE`, `B-TOTAL_AMOUNT`.

Files:
```
data/annotations/labels.json            label list
data/processed/invoices/train.jsonl
data/processed/invoices/val.jsonl
data/processed/invoices/test.jsonl
```

## 7. Train / validation / test split

- **70% train / 15% validation / 15% test**, split **by document** (never by line or chunk).
- Validation is used for tuning (epochs, learning rate, picking the best checkpoint);
  test is used **once**, at the end, for the reported numbers.
- Minimum sensible sizes: ~300 annotated invoices to get a first signal, 1,000+ for good results.
  With under ~300, use 80/10/10 and treat metrics as rough.
- Keep the distribution similar across splits (document formats, scan quality, currencies, fields present),
  but see leakage rules below: the unit to stratify on is the **vendor group**.
- Use a fixed random seed (e.g. 42) and save the resulting list of ids per split in
  `data/processed/invoices/split_ids.json` so the split is reproducible and auditable.
- Metric: entity-level precision/recall/F1 (`seqeval`), not token accuracy. Most tokens are `O`, so token
  accuracy looks high even when the model is useless.

## 8. Avoiding data leakage

Leakage = the model sees (almost) the test data during training, which inflates scores and then fails in production.

1. **Split by `vendor_group`, not by random invoice.** Invoices from the same vendor share the same
   template, so a random split lets the model memorise layouts. Put all invoices of a vendor in one split only.
   For a stricter test, hold out entire vendors that never appear in train.
2. **Deduplicate before splitting.** Remove exact duplicates (file hash) and near-duplicates
   (same invoice scanned twice, re-sent copies, multi-page PDFs of one invoice).
3. **Keep all pages/chunks of one invoice together.** Never put page 1 in train and page 2 in test,
   and keep overlapping chunks in the same split.
4. **Split first, then do everything else.** Any statistics (vocabulary, normalisation rules, class weights)
   must be computed on train only. Data augmentation (rotation, noise, blur) is applied to train **after**
   splitting, and augmented copies must never leave the split of their source.
5. **No test-set tuning.** Do not choose hyperparameters, thresholds or rules by looking at test results.
   If you do, re-split and keep a fresh test set.
6. **Synthetic data stays out of val/test.** Generated invoices can go into train; validation and test should be
   real documents.
7. **Same OCR for all splits.** Run the identical PaddleOCR version and settings everywhere, and save the OCR
   output in the JSONL so labels never drift from the tokens.
8. **Privacy:** real invoices contain personal and financial data. Redact or use consented/synthetic samples
   before sharing data on Kaggle or Hugging Face; never commit raw invoices to git.

## 9. Kaggle T4 notes

BERT-base fine-tuning on a few thousand short documents fits comfortably on a T4 (16 GB) with
`max_length=512`, batch size 8-16, fp16 on. Upload `train.jsonl`, `val.jsonl`, `test.jsonl` and `labels.json`
as a private Kaggle dataset (after redaction). Training scripts come in a later step.
