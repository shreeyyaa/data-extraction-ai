# Dataset Inspection: FATURA2-invoices (candidate for 300-invoice set)

- **Dataset:** https://huggingface.co/datasets/tasiam/FATURA2-invoices
- **Inspected on:** 2026-12-14
- **Compared against:** [DATASET_SCHEMA.md](DATASET_SCHEMA.md) (9 invoice fields, BIO tagging)
- **Status:** inspection only. The dataset has **not** been downloaded.

## 0. How this inspection was done (and its limits)

Nothing was downloaded or installed. Evidence comes from:

1. The dataset card (`README.md`) and the repo file list (2 parquet files, 50 MB + 293 MB).
2. The Hugging Face dataset-viewer metadata endpoint (`/info`: column names and types).
3. About **900 rows** read through the viewer's `/rows` endpoint (about 9% of the 10,000):
   offsets 0-299, 3000-3099, 6000-6099, 8500-8599 in train, offsets 0-99 and 1300-1399 in test,
   and 20-row windows around five suspected template boundaries. This gave ~790 unique documents.
   Images were **not** opened; only their metadata was seen.

Everything marked **[observed]** was seen directly in those rows. **[inferred]** means a conclusion drawn from patterns.
Inferred items must be verified after download (checklist in section 9).
Sample counts are approximate and are not a full audit.

## 1. Dataset card summary

| Item | Finding |
|---|---|
| Content | 10,000 synthetic invoice images generated from **50 templates** (about 200 per template; the card does not state this, it follows from 10,000 / 50 and from section 6). |
| Source | FATURA paper (Limam et al., 2023, arXiv 2311.11856); original data on Zenodo record 10371464. |
| License | CC BY 4.0 (attribution required). |
| Splits on the Hub | `train` = 8,600 rows, `test` = 1,400 rows. No validation split. |
| Columns | `image`, `ner_tags` (int64 list), `bboxes` (list of 4 ints), `tokens` (string list), `id` (string). |
| Image | RGB JPG, **595 x 841** px in every sampled row. |
| Size | ~342 MB download (two parquet files). |

**Card problems [observed]:**
- The card has two conflicting YAML blocks: one names the word column `tokens` and defines train/test splits, the other names it `words` and defines a single 10,000-row train split. The live viewer schema uses **`tokens`** with 8,600 / 1,400.
- The card has **no label names**. `ner_tags` is a plain list of integers with no `ClassLabel` mapping, and the card does not say what the numbers mean.
- The card's own task tag is `feature-extraction`, and the card has no description of fields, templates or annotation rules.
- The card mentions 3x10,000 JSON annotation files and colored-background images on Zenodo. Those are **not** in the Hub version, which has white-background images only.

## 2. Availability of the data we need

| Need | Available? | Details |
|---|---|---|
| Image | Yes | `image`, JPG 595 x 841. |
| Words | Yes | `tokens`: whitespace-level words. 72-138 words per document in the sample (mean ~108), so well under 512 BERT sub-tokens. |
| NER tags | Yes, but unusable as-is | Integer ids 1-13 observed (0 and 7 never seen). **Flat class ids, not BIO.** Names are not provided (section 3). |
| Bounding boxes | Yes, but field-level | `[x0, y0, x1, y1]` in pixels. **The same box is repeated for every word of a field** (e.g. 17 distinct boxes for 107 words in one document). They are not per-word boxes and not normalised to 0-1000. |
| Template id | **No** | There is no template or layout column (section 6). |
| `id` | Partly | A numeric string. **Not unique across splits** (train ids reach ~8,584, test ids ~1,393; 14 ids appeared in both splits in the sample), so use `(split, id)`. |
| OCR output | No | `tokens` are generator ground truth, **not** PaddleOCR output (section 5). |

Length consistency [observed]: `tokens`, `ner_tags` and `bboxes` had equal length in every sampled document.

## 3. NER label inventory vs our schema

The ids below were **inferred** from what each id's tokens look like (the dataset publishes no names). Counts are tokens or documents in the sampled rows.

| ID | Inferred meaning | Evidence | Docs containing it (of 500-doc mixed sample) |
|---|---|---|---|
| 1 | Total (key + value + currency) | Runs like `TOTAL 828.69 EUR` | ~60% |
| 2 | Total in words | `Total in words eight hundred and twen- ty-eight point six nine` | ~40% |
| 3 | Invoice date (key + value) | `Invoice Date 23-Jan-2002`, `Date 03-Jan-1994` | 100% |
| 4 | Due date (key + value) | `Due Date 06-Dec-2018` | ~60% |
| 5 | Buyer block | `Buyer <name> <address> Tel ... Email ... Site ...` | ~40% |
| 6 | Seller / company name | `Richardson-Davis`, `Navarro, Ford and Bryan`, `Fernandez PLC` | ~80% |
| 8 | Bill-to block | starts with token `BILL_TO` | ~60% |
| 9 | Ship-to block | starts with token `SHIP_TO` | ~20% |
| 10 | Table placeholder | the single token `table` | 100% |
| 11 | Logo placeholder | the single token `logo` | 100% |
| 12 | Invoice number (key + value) | `INVOICE # INV43749404`, `Invoice number 6Y1M8d-204` | ~80% |
| 13 | Everything else ("OTHER") | terms, notes, bank details, titles, subtotal, tax, discount, GSTIN lines | 100%, ~70 words per document |
| 0, 7 | Never observed | may be unused, or appear only in other templates | n/a |

Note: ids 0 and 7 may exist in unsampled rows. Tag 13 is the dominant class (21,270 of ~32,500 tokens in the first 300 documents, about 65%).

### Field-by-field comparison with DATASET_SCHEMA.md

| Our field | FATURA2 equivalent | Verdict | Problem |
|---|---|---|---|
| `VENDOR_NAME` | id 6 | **Direct** (inferred) | Only **6 distinct names across ~800 sampled documents**, and each name filled whole 100- or 200-row blocks, so the seller name looks like a **per-template constant**. Train would contain at most ~35 distinct vendor names, so vendor-name generalisation will be weakly tested and weakly learned. |
| `INVOICE_NUMBER` | id 12 | **Needs trimming** | Tagged span includes the key words (`INVOICE #`, `Invoice number`, `ID`). Our schema tags the value only. Missing in ~20% of sampled documents (invoice number may be absent or carried elsewhere in those templates). |
| `INVOICE_DATE` | id 3 | **Needs trimming** | Span includes key words (`Invoice Date`, `Date`). Format is `dd-Mon-yyyy` throughout (e.g. `23-Jan-2002`), so low format variety. |
| `DUE_DATE` | id 4 | **Needs trimming; optional field** | Span includes `Due Date`. Missing in ~40% of sampled documents (template-dependent), which is fine and matches our "skip if absent" rule. |
| `GSTIN` | **none** | **MISSING** | The word `GSTIN` / `GSTIN/UIN` appears in ~25% of sampled documents (200 of 786), but the following value is tagged 13 (OTHER) in 100% of those cases. The values are only **two fixed strings** (`09AABCS142961ZS`, `T2ABCDEI24322E4`) and **neither matches the real 15-character GSTIN structure**. Do not relabel them. FATURA2 cannot teach GSTIN. |
| `SUBTOTAL` | **none** (inside id 13) | **MISSING as a label, derivable by rule** | Appears in text as `SUB_TOTAL 826.86 EUR`, buried in a long id-13 run. Keyword present in ~35% of sampled documents (template-dependent). |
| `TAX_AMOUNT` | **none** (inside id 13) | **MISSING as a label, derivable by rule** | Appears as `TAX VAT (3.23%) 26.72 EUR`, also inside id 13. Complication: the word `TAX` also appears in the title `TAX INVOICE`, and some templates show discount and shipping lines nearby, so rules need care. |
| `TOTAL_AMOUNT` | id 1 | **Needs trimming** | Span is `TOTAL <number> <currency>`; the label is key + value + currency together. Present in ~60% of sampled documents. Other documents seem to carry the total under a different tag or inside id 13, which must be checked. |
| `CURRENCY` | **none** (inside ids 1 and 13) | **MISSING as a label, derivable by rule** | Currency tokens seen: `$`, `EUR`, `USD` only. **No INR / rupee symbol.** Tokens are separate words, so the "one currency token next to the total" rule from our schema is applicable. |

Extra FATURA2 labels with **no counterpart in our schema:** total in words (2), buyer (5), bill-to (8), ship-to (9), table (10), logo (11), other (13). These all become `O` in our schema (after the cleanup in section 7).

**Summary of the 9 fields: 1 maps directly (VENDOR_NAME); 4 map after trimming key words (INVOICE_NUMBER, INVOICE_DATE, DUE_DATE, TOTAL_AMOUNT); 3 must be derived by rules (SUBTOTAL, TAX_AMOUNT, CURRENCY); 1 is not available (GSTIN).**

## 4. Structural mismatches with our JSONL format

| Issue | Observed | Consequence |
|---|---|---|
| **Flat ids, not BIO** | Every word of a field has the same integer id; no B-/I- distinction. | Convert: first word of each contiguous run becomes `B-`, following words `I-`. Must be done per field after relabeling. |
| **Keys inside entity spans** | `Invoice Date 23-Jan-2002` is one span. | Our schema tags values only; key words must become `O` or the model learns to extract labels as part of the value. |
| **Placeholder tokens** | `table` (id 10) and `logo` (id 11) appear as one fake word in every document; `BILL_TO`, `SHIP_TO`, `SUB_TOTAL` look like generator tokens rather than printed text. | `table` / `logo` are not OCR text and must be **dropped**. The others must be compared with the image to confirm what is really printed. |
| **Word order is by field, not reading order** | Fields appear grouped by tag (e.g. table, buyer, terms, date, discount, due date, invoice number, notes, seller, subtotal, total, total in words, logo), not top-to-bottom. | PaddleOCR gives reading order at inference time. Training on field-grouped order creates a train/inference mismatch. Mitigation: sort field groups by their field box `(y0, x0)` and keep word order inside each group. |
| **Field-level boxes** | One box repeated across the words of a field. | Fine for now (`bboxes` stays `null` in our JSONL). Per-word layout features cannot be built from this data. |
| **Ground-truth text, not OCR text** | Tokens are clean generator text (no OCR typos). | The model never sees OCR noise in training. Expect a drop on real PaddleOCR output; plan an OCR-based evaluation (section 7, step 7). |
| **Tags can repeat in separate runs** | In 700 of 800 sampled documents some id occurs in more than one separate run (mostly id 13). | BIO conversion must work per run, not per id, and must not merge unrelated runs. |

## 5. Domain limitations

- **Fully synthetic, Western-style invoices** (US-style addresses, `example.org` emails, EUR/USD, `dd-Mon-yyyy` dates). Our schema targets Indian invoices (GSTIN, INR). Expect a **domain gap** on real invoices.
- **Low vocabulary diversity:** vendor names, GSTIN strings and boilerplate come from small fixed pools; invoice numbers come from a few fixed patterns.
- **One page size, one language, clean rendering** (no skew, stamps or handwriting in the sample).
- **Single-document-type data:** this dataset gives no data for the document classifier. That is out of scope for this step.
- A strong score on FATURA2 test therefore measures **template generalisation on synthetic data**, not production readiness. Real-invoice validation will be needed later.

## 6. Template structure and leakage risk

**There is no template column.** However, the sampled rows show strong evidence of a block layout **[inferred, high confidence, needs verification]**:

- Rows are stored in **blocks of exactly 200 consecutive rows per template**, inside each split. Five boundaries were tested directly, and the seller name and tag-run structure changed exactly at those row numbers:
  - train 200 (`Richardson-Davis` -> `Fernandez PLC`), train 3200 (structure change), train 8400 (`Graham, Carril...` -> `Navarro, Ford...`),
  - test 200 (seller name present -> absent), test 1200 (`Robinson-Carso...` -> `Stein-Fernande...`).
- Within a block, the seller name is constant (100 of 100 rows in every block sampled), and the structure signature is constant.
- Block arithmetic fits the card: train 8,600 = **43 blocks x 200**, test 1,400 = **7 blocks x 200**, total **50 templates**.

**Working template key:** `template_id = f"{split}-{row_index // 200:02d}"` (e.g. `train-15`, `test-03`).

Rejected alternative: `id // 200`. Tested on ~790 documents; label-vocabulary similarity inside buckets was barely above random pairs (0.167 vs 0.150), so `id` does **not** carry template information.

Consequences:
- The Hub's train/test split looks **template-disjoint** (whole 200-row blocks), which is helpful, but is not proven. Check in section 9.
- A random split of rows would leak: 200 near-identical layouts per template would land in all splits.
- The seller name is per-template, so splitting by template also splits by vendor.

## 7. Recommended preparation strategy

Targets: **300 invoices = 6 per template on average, 50 templates, 210 train / 45 val / 45 test.**

### 7.1 Template-group split (no template appears in two splits)

300 / 50 = 6 per template. Whole-template splitting gives 210 / 6 = 35 train templates, but 45 / 6 = 7.5 is not an integer, so a perfectly uniform 6 per template cannot give exactly 45 / 45. Recommended allocation (**Option A**, exact counts):

| Split | Templates | Samples per template | Total |
|---|---|---|---|
| Train | 35 | 6 each | 210 |
| Validation | 8 | 5 x 6 + 3 x 5 -> five templates give 6, three give 5 | 45 |
| Test | 7 | three templates give 7, four give 6 | 45 |
| **Total** | **50** | 5-7 each | **300** |

Alternative (**Option B**, perfectly balanced, not matching your 45/45): 35 / 7 / 8 templates x 6 = **210 / 42 / 48**.

Recommendation: **Option A.** The imbalance is at most +/-1 sample per template (about 17%), and you get the requested counts.

### 7.2 Which templates go where

1. **Test = the 7 official Hub test templates** (`test-00` ... `test-06`). They are already separated by the dataset authors; this keeps our test set aligned with published splits. Verify disjointness first (section 9).
2. **Validation = 8 of the 43 train-split templates; train = the other 35.** Pick the 8 with a **seeded, stratified** draw (seed 42): group the 43 templates by structure signature (which of ids 1, 2, 4, 5, 8, 9, 12 are present and whether `GSTIN` / `SUB_TOTAL` keywords appear) and take validation templates proportionally, with at least one template from every signature that has 4+ templates. Goal: every split contains templates with and without due date, ship-to, subtotal, etc., so no split is trivially easy.
3. Never change the template assignment after seeing any score.

### 7.3 Choosing samples inside a template

- Seeded random choice (seed 42) among the 200 rows of the template block.
- Exclude rows that fail checks: unequal lengths, empty tokens, more than 512 sub-tokens after BERT tokenisation, byte-identical token lists.
- Save the final list as `data/processed/invoices/split_ids.json` (`template_id`, `split`, `row_index`, `id`) so the selection is reproducible.

### 7.4 Conversion pipeline (to be implemented later; all rules deterministic)

1. Load the parquet files (see 7.5) and compute `template_id`.
2. **Drop** placeholder words `table` and `logo` (ids 10 and 11).
3. **Reorder** field groups by field box `(y0, x0)`; keep the order inside each group.
4. **Relabel to our 9 fields:**
   - id 6 -> `VENDOR_NAME`; id 12 -> `INVOICE_NUMBER` (key words -> `O`); id 3 -> `INVOICE_DATE`; id 4 -> `DUE_DATE`; id 1 -> `TOTAL_AMOUNT` (value only) plus `CURRENCY` for the currency word nearest the total.
   - `SUBTOTAL` and `TAX_AMOUNT`: regex over id-13 runs (`SUB_TOTAL <num> <cur>`, `TAX ... <num> <cur>`), applied conservatively; unsure cases get flagged for manual review.
   - `GSTIN`: **not labeled from this dataset** (fixed invalid strings). Keep them as `O`.
   - Everything else -> `O`.
5. Convert to BIO (new run -> `B-`, continuation -> `I-`), validate with the checks in DATASET_SCHEMA.md section 6.
6. Write JSONL using our schema, setting `ocr_engine` to `"fatura_ground_truth"` and `vendor_group` to the `template_id`.
7. **OCR-realism check (recommended):** run PaddleOCR on the 90 validation + test images only, measure entity F1 on that OCR text versus the ground-truth text to quantify the OCR gap. Mapping OCR words back to labels needs a box-overlap alignment; this is extra work, so treat it as a later step.
8. **Manual review:** hand-check at least 30 converted documents (every template represented, including every template that has `SUBTOTAL` / `TAX_AMOUNT`) before trusting auto-relabeling.

### 7.5 Download plan (when you approve it)

The viewer only serves 100 rows per request and no random access across 300 chosen rows would be convenient. Recommended: download the **two parquet files (342 MB total)** once into `data/raw/invoices/fatura2/` (git-ignored by our `.gitignore`), build the 300-document subset locally, and keep the raw files out of git. Reading them needs a Parquet reader (`pyarrow`) plus `huggingface_hub`, which are **not installed** and require your approval.

### 7.6 GSTIN gap

Because FATURA2 has no real GSTIN, the first 300-document set will have **zero GSTIN support**. Options for a later step:
- (a) keep the label in the schema but report GSTIN as "no support" and fill it later with synthetic or real Indian invoices (recommended);
- (b) add synthetic GSTIN values (valid 15-character structure) into **train only**, never into val/test.

## 8. Risks summary

| Risk | Severity | Mitigation |
|---|---|---|
| GSTIN absent from the dataset | High | Section 7.6; do not claim GSTIN performance. |
| Template ids are inferred, not provided | High | Verify before use (section 9). |
| Synthetic / Western domain, low diversity | High | Treat results as a pipeline test; add real/Indian data later. |
| Relabeling errors for SUBTOTAL, TAX_AMOUNT, CURRENCY | Medium | Conservative rules + manual review of 30+ documents. |
| Ground-truth text instead of OCR text | Medium | OCR evaluation on val/test (7.4 step 7). |
| Field-grouped word order | Medium | Reorder by field box. |
| Only ~35 vendor names in train | Medium | Expect weak VENDOR_NAME generalisation; report per-field F1, not only the average. |
| Unknown meaning of ids 0 and 7 | Low | Check on the full download; ignore if absent in the selected 300. |
| License | Low | CC BY 4.0: keep attribution to the FATURA paper/dataset in the README and any model card. |

## 9. Verification checklist (after the download is approved)

1. Confirm 8,600 train rows = 43 blocks x 200 and 1,400 test rows = 7 blocks x 200, with a constant seller name and structure signature inside every block.
2. Render one image per block as a contact sheet and confirm the 50 blocks are 50 visually different layouts.
3. Confirm no train block shares a layout fingerprint or seller name with a test block (template-disjoint).
4. Print the full set of `ner_tags` values and confirm what ids 0 and 7 are (or that they never occur).
5. Open at least 5 images and confirm the mapping in section 3, especially ids 6 (seller), 12 and 1, and that `SUB_TOTAL`, `BILL_TO` etc. match printed text.
6. Check whether tag 1 (total) exists in every template; if some templates keep the total only in id 13, extend the relabel rules.
7. Compute the real token and sub-token length distribution to confirm every document fits in 512.

## 10. Decisions needed from you

1. **Allocation:** Option A (exact 210/45/45, 5-7 samples per template) or Option B (210/42/48, exactly 6 each)? Recommended: A.
2. **Download:** approve downloading the two parquet files (342 MB) and installing `pyarrow` plus `huggingface_hub`?
3. **GSTIN:** keep it out of FATURA-derived labels and fill it later (recommended)?
