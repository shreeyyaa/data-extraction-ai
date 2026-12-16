# FATURA2 Dataset Preparation Report

- **Date:** 2026-12-14
- **Source:** `tasiam/FATURA2-invoices` (Hugging Face, CC BY 4.0; FATURA paper, arXiv 2311.11856)
- **Plan followed:** [DATASET_INSPECTION.md](DATASET_INSPECTION.md), Option A (210 / 45 / 45), schema from [DATASET_SCHEMA.md](DATASET_SCHEMA.md)
- **Result:** 300 documents prepared, **all 31 validation checks pass** (the 29 original checks plus 2 loss-mask checks). The two open decisions were resolved on 2026-12-14: the 12 documents with an unlabeled amount-due line are kept with original tags and a **loss mask** (section 5a); the weak vendor-name evaluation is documented, not changed (section 8).
- No model was trained. Nothing was committed, pushed or configured in Git. No application code was changed.

## 1. What was done

| Step | Result |
|---|---|
| Disk check | 28 GB free before the download. |
| Packages installed (project `.venv` only) | `pyarrow 26.0.1`, `huggingface_hub 2.7.0`. Nothing else. They are **not** yet listed in any requirements file. |
| Download | 2 parquet files (50.1 MB test, 292.7 MB train, sizes match the Hub listing) + README, into `data/raw/invoices/fatura2/` (327 MB on disk). |
| Conversion | `scripts/prepare_fatura2.py` (deterministic, seed 42). |
| Validation | `scripts/validate_fatura2.py` (independent re-derivation from the source parquet). |
| Selected images | 300 JPGs extracted to `data/raw/invoices/fatura2_selected/images/` (13 MB). |

### Files created

| File | Tracked by Git? |
|---|---|
| `scripts/prepare_fatura2.py`, `scripts/validate_fatura2.py`, `scripts/loss_mask.py` (reference mask application), `tests/test_fatura2_loss_mask.py` | new, untracked, **not** ignored (you decide when to commit) |
| `docs/DATASET_PREPARATION_REPORT.md` (this file) | new, untracked |
| `data/annotations/train.jsonl` (659 KB, 210 docs) | **ignored** |
| `data/annotations/val.jsonl` (147 KB, 45 docs) | **ignored** |
| `data/annotations/test.jsonl` (159 KB, 45 docs) | **ignored** |
| `data/annotations/labels.json` (19 BIO labels) | **ignored** |
| `data/annotations/split_manifest.json` (per-template allocation and every selected document) | **ignored** |
| `data/annotations/preparation_summary.json`, `validation_results.json` | **ignored** |
| `data/raw/invoices/fatura2/**` (parquet, README, HF cache), `data/raw/invoices/fatura2_selected/images/*.jpg` | **ignored** |

Verified with `git check-ignore`: every file above under `data/` is ignored, and `git status -uall` lists no data file. Only the three `.gitkeep` files, the docs and the scripts show as untracked.

Deviation from earlier docs: annotation files are in `data/annotations/` as you instructed. `DATASET_SCHEMA.md` suggested `data/processed/invoices/`; that folder stays empty.

## 2. Checks against the inspection plan (DATASET_INSPECTION.md section 9)

| # | Check | Outcome on the full data |
|---|---|---|
| 1 | 43 train + 7 test blocks of exactly 200 rows with constant seller name | **Confirmed.** 8,600 = 43 x 200 and 1,400 = 7 x 200. No block contains two seller names. 6 blocks contain two tag-run signatures (optional elements), which does not affect the template key. |
| 2 | 50 visually different layouts | **Partly checked.** I compared images from 12 templates (including the closest test-vs-train layout pairs); all looked different. I did not view all 50. |
| 3 | No train template shares a seller name or layout with a test template | **Seller names: confirmed disjoint** (34 distinct names in the 34 templates that print one). **Layouts: spot-checked only** (two nearest pairs by box distance, viewed visually). Not proven for all 7 x 43 pairs. |
| 4 | Meaning of ids 0 and 7 | **Id 0 = seller website URL** (1,400 train documents, 7 templates, e.g. `www.ThompsonandSons.org`). **Id 7 never occurs.** This corrects the inspection doc, which listed id 0 as unobserved. |
| 5 | Open images and confirm the mapping | Confirmed visually on 12 templates (ids 6, 12, 1, key text, `SUB_TOTAL`, `BILL_TO`, `SHIP_TO` match printed text). |
| 6 | Total (tag 1) present in every template? | **No.** 10 templates have no tagged total (2,000 documents): test-03, train 03, 07, 12, 14, 15, 24, 25, 27, 30. Images confirm most of these print no total, with the exceptions in section 8. |
| 7 | Real sub-token lengths | **Not done**: no tokenizer is installed/downloaded. Documents have 26-135 words (mean 65.5) and at most 806 characters. Staying under 512 sub-tokens is likely but unproven; check when the tokenizer exists. |

Other corrections to the inspection doc: tag 3 (invoice date) is missing in 200 documents (one template), not 0; and 16 of 50 templates (not ~20%) have no seller-name tag. The images show those templates simply print no seller name (e.g. train-03 prints only an address; train-08 only a website), so the absence is real, not a missed label.

## 3. Transformations (exact counts)

Input: 10,000 source documents (8,600 train + 1,400 test).

1. **Convert and exclude on any ambiguity.** 9,997 converted, **3 excluded** (never guessed):

   | Source row | Source id | Template | Reason |
   |---|---|---|---|
   | train 1334 | 1736 | train-06 | tag-1 total uses key `DUE_AMOUNT`, not `TOTAL` / `BALANCE DUE` |
   | train 5233 | 3275 | train-26 | tag-3 (invoice date) run contains "Due Date" (source inconsistency) |
   | train 5754 | 7422 | train-28 | same as above |

   Exact-duplicate token sequences in the pool: **0**.
2. **Placeholder tokens removed:** `table` (tag 10) and `logo` (tag 11): **600 tokens** (2 per document, all 300 documents). 20,254 source tokens became 19,654.
3. **Flat tags to BIO.** The 13 source ids were replaced by our 9-field schema (19 labels). First token of an entity gets `B-`, later tokens `I-`, everything else `O`.
4. **Key-word prefixes trimmed.** Words such as `Invoice Date`, `Due Date`, `INVOICE #`, `TOTAL`, `BALANCE DUE` stay in the text as `O`: **1,606 tokens** left as `O` that the source had inside entity spans (Date 470, Invoice 251, TOTAL 212, Due 176, INVOICE 176, `#` 91, number 87, ID 85, BALANCE 29, DUE 29).
5. **Tokens reordered by box position** (see ambiguity notes below).
6. **Source tags not in our schema all become `O`:** buyer (5), bill-to (8), ship-to (9), total in words (2), website URL (0), other (13).

### Label mapping used

| Our label | Source of the label | Rule |
|---|---|---|
| `VENDOR_NAME` | source tag 6 | whole run (printed seller name). Absent in 16 templates. |
| `INVOICE_NUMBER` | source tag 12 | last token only; key must be `Invoice number`, `INVOICE ID` or `INVOICE #`. |
| `INVOICE_DATE` | source tag 3 | last token only (`dd-Mon-yyyy`); key `Invoice Date` or `Date`. |
| `DUE_DATE` | source tag 4 | last token only; key `Due Date`. |
| `TOTAL_AMOUNT` | source tag 1 | amount token only; key `TOTAL` or `BALANCE DUE`. |
| `CURRENCY` | source tag 1 | the currency token right after the total (`EUR`, `USD`, `$`). If the document has no tagged total (36 documents), the currency right after `SUB_TOTAL` instead. |
| `SUBTOTAL` | **rule-derived** (source: "other") | the amount in the exact printed line `SUB_TOTAL <amount> <currency>`. |
| `TAX_AMOUNT` | **rule-derived** (source: "other") | the amount in `TAX VAT (x%) <amount> <currency>` or in each `GST(x%) <amount>` line; every tax line is tagged separately, as DATASET_SCHEMA.md allows. `TAX INVOICE` titles are ignored. |
| `GSTIN` | **never labeled** | per your decision. FATURA2's GSTIN-like strings (`09AABCS142961ZS`, `T2ABCDEI24322E4`, `OG@AAMFCO376K124`, `12345670 00070007`, ...) are placeholders; none was labeled. |

`SUBTOTAL`, `TAX_AMOUNT` and the currency fallback are **derived by deterministic rules from explicit printed key/value lines**, not taken from source labels. Any document whose line did not match the exact pattern would have been excluded; none were (apart from the 3 above).

### Ambiguities, documented rather than guessed

1. **Reading order is an approximation.** Source boxes are per *field block*, not per line or word. I order blocks by top-left `(y, x)` and apply PaddleOCR's own tie rule (blocks within 10 px vertically are ordered left to right), but this works on blocks while real PaddleOCR works on lines. Multi-line blocks (addresses, bank details) stay together, where PaddleOCR could interleave lines of side-by-side blocks. In practice: 217 of 300 documents have at least one pair of adjacent blocks inside the 10 px tolerance zone (340 pairs), and for 140 documents the final order differs from a plain `(y, x)` sort. It has not been compared with real PaddleOCR output (not installed).
2. **Several tax amounts per document.** Template train-13 prints five `GST(x%)` lines, and train-17 prints both a `GST(x%)` line and a `TAX VAT` line. All are tagged `TAX_AMOUNT` (schema component rule). The source amounts are **not arithmetically consistent** with subtotal/total (for example train-13: subtotal 463.19, five GST amounts, total 476.38), so a tagged amount is a printed tax line, not a verified sum.
3. **Amount-due lines (the largest ambiguity), see section 8.**
4. **Currency fallback** (36 documents with no tagged total) extends the schema text ("next to the total") to "next to the subtotal". Without it, a printed currency would be unlabeled in those documents.

## 4. Selection

**Template key:** `template_id = <source_split>-<row_index // 200>` (`train-00`...`train-42`, `test-00`...`test-06`).

| Split | Templates | Documents | Per template |
|---|---|---|---|
| train | 35 | **210** | 6 each |
| val | 8 | **45** | 6 for five templates, 5 for `train-15`, `train-31`, `train-38` |
| test | 7 | **45** | 7 for `test-00`, `test-04`, `test-06`; 6 for the other four |
| **Total** | **50** | **300** | 5-7 each |

- **Test = the 7 official Hub test templates** (`test-00` ... `test-06`), unchanged.
- **Validation (seed 42):** `train-08`, `train-15`, `train-16`, `train-21`, `train-27`, `train-31`, `train-38`, `train-39`. Method: group the 43 train templates by a structure signature (which of total, total-in-words, due date, buyer, bill-to, ship-to, invoice number, vendor, subtotal, tax appear in more than half the documents), sort by signature with a seeded shuffle inside each group, and take a seeded systematic sample of 8. Caveat: the signature was so fine-grained that the 38 resulting groups are almost all size 1 (largest is 3), so the "at least one template from every signature group with 4+ templates" rule from the inspection doc applied to no group. The result is effectively a seeded stratified-by-sort sample.
- **Train:** the other 35 train-split templates.
- **Documents inside a template:** `random.Random("42:<template_id>")` sample from the valid pool (199-200 valid documents per template).

## 5. Output format (JSONL, one document per line)

Fields from DATASET_SCHEMA.md: `id`, `source_file`, `vendor_group` (= `template_id`), `ocr_engine` (`fatura2_ground_truth`), `tokens`, `ner_tags` (BIO strings), `bboxes` (`null`).

Extra audit fields: `split`, `template_id`, `source_dataset`, `source_split`, `source_row_index`, `source_id`, `image_sha256`, `quality_flags`, `loss_mask` (section 5a), `source_token_idx` (position of each token in the source row, documents the reordering), `source_bboxes` (the field-block box of each token, reordered).

`id` has the form `fatura2-<source_split>-<row_index>` (for example `fatura2-train-00005`). The source `id` column alone is **not unique across splits**, so it is kept only as `source_id`.

Example (train, template `train-00`; tagged tokens in brackets):

```
COMMERCIAL INVOICE Invoice number 8Y9M4d-394[B-INVOICE_NUMBER] Invoice Date 04-Feb-2008[B-INVOICE_DATE]
Due Date 27-Jan-2010[B-DUE_DATE] Bill to Tyler Compton 71725 Adam Row ... Richardson-Davis[B-VENDOR_NAME]
Address 6479 Smith Causeway ... SUB_TOTAL 1153.18[B-SUBTOTAL] EUR DISCOUNT(4.04%) (-) 46.59
TAX VAT (4.20%) 48.48[B-TAX_AMOUNT] EUR TOTAL 1153.00[B-TOTAL_AMOUNT] EUR[B-CURRENCY] ...
```

## 5a. Loss mask for the 12 `amount_due_unlabeled_in_source` documents

**Decision (2026-12-14):** the due amount is **not** relabeled `TOTAL_AMOUNT`, the 12 documents are **not** dropped, the split (210 / 45 / 45) and seed 42 are unchanged. `tokens`, `ner_tags`, `source_*` fields and `quality_flags` are byte-identical to the previous run (verified by diffing the old and new JSONL; `labels.json` and `split_manifest.json` are byte-identical). The only change is one new field on **every** document:

- `loss_mask`: list of `0`/`1`, same length and order as `tokens`. `1` = the word's tag is reliable, use it in the loss. `0` = the tag `O` is **unreliable**, ignore it.

**What is masked (24 tokens in 12 documents; `train-24`: 6 docs, `train-25`: 6 docs).** In a flagged document the line `<KEY> <amount> <currency>` (KEY is `DUE_AMOUNT`, `AMOUNT_DUE` or `BALANCE_DUE`) is the only total-like value and the source left it as `O`. A correctly labeled source would have tagged the amount `TOTAL_AMOUNT` and the currency printed after it `CURRENCY`. So the **amount token** and the **currency token right after it** (when it is `EUR`/`USD`/`$` and `O`) get `loss_mask = 0`. The key word stays `1` (key words are `O` in every document, so that `O` is correct). Every masked token has the tag `O`; the converter excludes a document instead of masking an entity tag. Documents with `amount_due_duplicates_total` (train-06/09) are **not** masked: their total is labeled elsewhere, so the `O` on the duplicate is correct under the schema. All other documents have an all-ones mask.

**Example** (`fatura2-train-04831`): `BALANCE_DUE`[1,O] `130.42`[0,O] `USD`[0,O] ... `SUB_TOTAL` `125.08`[1,B-SUBTOTAL] `USD`[1,B-CURRENCY]. The subtotal and its currency keep full loss.

### How the future training pipeline MUST apply the mask

Reference implementation: `scripts/loss_mask.py` (`word_labels_to_token_labels`), tested in `tests/test_fatura2_loss_mask.py`.

1. **Load and check:** read `loss_mask` with the tokens; call `validate_loss_mask(tokens, ner_tags, loss_mask)` (equal lengths, values 0/1, masked words carry `O`). Fail loudly on a missing field; never default silently to all ones for train.
2. **Do not edit `ner_tags` and do not delete masked words.** The model still reads them as context; only their loss is removed.
3. **Convert to sub-token labels** with the tokenizer's `word_ids()`. For every sub-token whose word has `loss_mask == 0` set the label to `-100` (`IGNORE_INDEX`), for **all** sub-tokens of that word, whatever the sub-token policy (first-sub-token-only or label-all). Special tokens and padding are `-100` as before.
4. **Loss:** `CrossEntropyLoss(ignore_index=-100)` (the default of HF `AutoModelForTokenClassification`). No extra weighting is needed. If a custom loss or class weights are added, average over non-ignored tokens only.
5. **Truncation:** apply the mask before truncating to 512 sub-tokens; truncated words simply disappear (nothing to realign).
6. **Evaluation:** masked words exist only in train, but evaluation code must still drop positions with `loss_mask == 0` from both references and predictions (`unmasked_word_indices`), so a future relabeled or re-split set cannot silently score ambiguous tokens as false positives.
7. **Training-set effect:** `TOTAL_AMOUNT` has 0 positive examples in `train-24`/`train-25`; the model learns that label from the remaining train templates only (`TOTAL_AMOUNT` train support is 168 entities, see section 6). Report this when explaining per-template results. Without the mask, these 12 documents would teach the model that a total amount is `O`.
8. **Do not use** `loss_mask` to hide anything else without updating `scripts/prepare_fatura2.py`, the validator and this section together.

## 6. Resulting label support (entities)

| Label | Train (210) | Val (45) | Test (45) | Total |
|---|---|---|---|---|
| VENDOR_NAME | 156 | 17 | 33 | 206 |
| INVOICE_NUMBER | 192 | 33 | 38 | 263 |
| INVOICE_DATE | 204 | 45 | 45 | 294 |
| DUE_DATE | 126 | 23 | 27 | 176 |
| GSTIN | **0** | **0** | **0** | **0** |
| SUBTOTAL | 138 | 40 | 25 | 203 |
| TAX_AMOUNT | 114 (in 84 docs) | 40 | 20 | 174 |
| TOTAL_AMOUNT | 168 | 34 | 39 | 241 |
| CURRENCY | 192 | 40 | 45 | 277 |
| **All entities** | | | | **1,834** |

Other numbers: 89.0% of tokens are `O`. Currency values: USD 98, `$` 91, EUR 88. Distinct vendor strings: train 26, val 3, test 5 (34 in total, one per vendor-bearing template).

## 7. Validation results

`scripts/validate_fatura2.py`: **31 of 31 checks pass** (29 original + `loss_mask_matches_flagged_amount_due`, `loss_mask_only_in_12_train_docs`). It re-reads the source parquet for every selected document and re-derives the entities from raw source tags (it does not reuse the converter).

| Area | Checks (all pass) |
|---|---|
| Counts | splits are exactly 210 / 45 / 45; total 300; 35 / 8 / 7 templates; all 50 templates used once; 5-7 documents per template; per-template counts equal the manifest. |
| Alignment | `tokens`, `ner_tags`, `source_token_idx`, `source_bboxes` have equal lengths in every document; every tag is in the 19-label list; no empty or padded tokens. |
| BIO | no `I-X` without a preceding `B-X` / `I-X` of the same type; at most one entity each for vendor, invoice number, invoice date, due date, subtotal, total, currency per document. |
| Source cross-check | every token and box equals the source value at `source_token_idx`; kept tokens equal source tokens minus placeholders; entity values equal the values re-derived from raw source tags; dates and amounts have the expected shape; currencies are `EUR`/`USD`/`$`; no key word sits inside an entity; reading order never moves up by more than the 10 px tolerance; `quality_flags` match the source. |
| Placeholders / GSTIN | no `table`/`logo` tokens; no `GSTIN` label anywhere. |
| Duplicates | unique ids, unique source rows, unique token sequences, unique image hashes (300 distinct SHA-256); all 300 images exist and match their stored hash. |
| Loss mask | re-derived independently from the quality flag: masked positions are exactly the amount (and following currency) after the due key, all masked tags are `O`, masks exist only in the 12 flagged train documents (24 tokens). |
| Leakage | no template in more than one split; test uses only official test templates, train/val only official train templates; no vendor name in more than one split. |

**The validator itself was tested:** 7 deliberate corruptions in a scratch copy (orphan `I-` tag, shifted label, template moved across splits, length mismatch, placeholder left in, `GSTIN` label added, duplicated document) were each caught by at least one check.

## 8. Limitations and decisions needed

1. **Unlabeled amount-due lines (resolved, 2026-12-14).** Four templates print an extra line `DUE_AMOUNT`, `AMOUNT_DUE` or `BALANCE_DUE` that the source left in "other" (every document of train-06, 09, 24, 25).
   - **train-06 and train-09:** the line **repeats** the tagged total (same amount in 199 of 199 and 200 of 200 valid documents). It stays `O` under the schema's "tag only the most prominent occurrence" rule; flag `amount_due_duplicates_total` (12 documents). Not masked.
   - **train-24 and train-25:** **no tagged total at all**; the due line is the only total-like value. It is **not** relabeled `TOTAL_AMOUNT`, and the documents are **kept** (12 documents, all train, flag `amount_due_unlabeled_in_source`). Their amount and following currency are excluded from the loss via `loss_mask` (section 5a). Residual limitation: these 12 documents give no positive `TOTAL_AMOUNT` or `CURRENCY`-after-total signal, and a model trained here has seen no total-amount examples for those two layouts. Validation and test are unaffected.
2. **Vendor-name evaluation is weak.** 16 of 50 templates print no vendor name, and one name appears per template. Five of the 8 validation templates (`train-08`, `15`, `16`, `27`, `31`) have no vendor label, so VENDOR_NAME is evaluated on 17 validation documents with **3 distinct names** and 33 test documents with **5 distinct names**; train sees only 26. Treat VENDOR_NAME scores as very noisy. **Decision (2026-12-14): the split and seed 42 stay unchanged**, so this limit is accepted and must be stated whenever VENDOR_NAME results are quoted. Required wording for any metrics table or model card: *"VENDOR_NAME is evaluated on 3 distinct vendor strings (17 of 45 validation documents) and 5 distinct strings (33 of 45 test documents); 5 of 8 validation templates print no vendor name. Scores for this label are not statistically meaningful."* Report VENDOR_NAME separately from the other labels, with per-document counts, and do not use it alone for model selection or early stopping.
3. **GSTIN has zero support** in all splits by design. Any GSTIN metric will be undefined, and the model cannot learn GSTIN from this set.
4. **Ground-truth text, not OCR output.** Training and test tokens are clean generator text. Expect a drop on real PaddleOCR text; the OCR-based check on validation/test images (inspection doc step 7) is still to do.
5. **Synthetic, Western-style, low-diversity data:** fixed vendor names, EUR/USD/`$` only, one date format, one page size. Results measure template generalization on synthetic invoices, not production readiness.
6. **Template ids are inferred** from the 200-row block pattern (strong evidence, section 2), not provided by the dataset. Layout disjointness between test and train templates is spot-checked, not proven.
7. **Reading order approximates PaddleOCR** (section 3, ambiguity 1).
8. **512 sub-token limit not verified** (no tokenizer installed).
9. **Small selection:** 5-7 documents per template, 300 total; tiny label counts in validation/test for TAX_AMOUNT (40 / 20) and SUBTOTAL (40 / 25) mean wide confidence intervals.
10. **`requirements-dev.txt` not updated** with `pyarrow` and `huggingface_hub` (not asked for). The scripts need them.
11. **License:** CC BY 4.0. Keep attribution to the FATURA paper and dataset in any model card.

## 9. Reproduce

```powershell
.\.venv\Scripts\python scripts\prepare_fatura2.py     # regenerates data/annotations/* and the 300 images
.\.venv\Scripts\python scripts\validate_fatura2.py    # exit code 0 = all checks pass
```

Tests: `.\.venv\Scripts\python -m pytest -q` (the loss-mask data tests skip themselves when `data/annotations/` is absent).

Both scripts are deterministic (seed 42) and need the two parquet files under `data/raw/invoices/fatura2/data/`.
