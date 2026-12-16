"""Prepare a 300-invoice, template-disjoint NER set from FATURA2 (see docs/DATASET_INSPECTION.md).

Reads  : data/raw/invoices/fatura2/data/{train,test}-00000-of-00001.parquet
Writes : data/annotations/{train,val,test}.jsonl, labels.json, split_manifest.json,
         preparation_summary.json
         data/raw/invoices/fatura2_selected/images/<id>.jpg   (the 300 selected images)

Rule: whenever a document does not match an expected pattern exactly, it is EXCLUDED
(with a reason code) instead of being guessed. Nothing here trains a model.

Run:  .venv\\Scripts\\python scripts\\prepare_fatura2.py
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "invoices" / "fatura2" / "data"
SEL_IMG = ROOT / "data" / "raw" / "invoices" / "fatura2_selected" / "images"
ANN = ROOT / "data" / "annotations"

SEED = 42
BLOCK = 200  # rows per template inside each source split (verified, see report)
SRC_SPLITS = {"train": 8600, "test": 1400}

LABELS = [
    "VENDOR_NAME", "INVOICE_NUMBER", "INVOICE_DATE", "DUE_DATE", "GSTIN",
    "SUBTOTAL", "TAX_AMOUNT", "TOTAL_AMOUNT", "CURRENCY",
]
BIO = ["O"] + [f"{p}-{l}" for l in LABELS for p in ("B", "I")]

AMT = re.compile(r"^[\d,]*\d\.\d{1,2}$")
DATE = re.compile(r"^\d{2}-[A-Za-z]{3}-\d{4}$")
PCT = re.compile(r"^\(\d+(\.\d+)?%\)$")
GST_TOK = re.compile(r"^GST\(\d+(\.\d+)?%\)$")
CURRENCIES = {"EUR", "USD", "$"}
UNLABELED_DUE_KEYS = {"DUE_AMOUNT", "AMOUNT_DUE", "BALANCE_DUE"}

# source tag ids (inferred in DATASET_INSPECTION.md, re-verified on the full data)
T_URL, T_TOTAL, T_WORDS, T_DATE, T_DUE, T_BUYER, T_SELLER = 0, 1, 2, 3, 4, 5, 6
T_BILL, T_SHIP, T_TABLE, T_LOGO, T_INVNO, T_OTHER = 8, 9, 10, 11, 12, 13
KNOWN_TAGS = {0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13}


class Exclude(Exception):
    def __init__(self, reason: str):
        self.reason = reason


# --------------------------------------------------------------------------- conversion
def tag_runs(tags: list[int]) -> list[tuple[int, int, int]]:
    """Contiguous runs of the same source tag: (tag, start, end_exclusive)."""
    out, s = [], 0
    for i in range(1, len(tags) + 1):
        if i == len(tags) or tags[i] != tags[s]:
            out.append((tags[s], s, i))
            s = i
    return out


def field_groups(tags: list[int], boxes: list[list[int]]) -> list[tuple[int, int]]:
    """Maximal runs with the same (tag, bbox): one printed field/line block."""
    out, s = [], 0
    for i in range(1, len(tags) + 1):
        if i == len(tags) or (tags[i], boxes[i]) != (tags[s], boxes[s]):
            out.append((s, i))
            s = i
    return out


def paddle_like_order(groups: list[tuple[int, int]], boxes: list[list[int]]) -> list[tuple[int, int]]:
    """Order field blocks like PaddleOCR's sorted_boxes: by (y0, x0), then swap neighbours
    whose y differs by < 10 px when the right one has a smaller x."""
    g = sorted(groups, key=lambda a: (boxes[a[0]][1], boxes[a[0]][0], a[0]))
    for i in range(len(g) - 1):
        for j in range(i, -1, -1):
            a, b = boxes[g[j][0]], boxes[g[j + 1][0]]
            if abs(b[1] - a[1]) < 10 and b[0] < a[0]:
                g[j], g[j + 1] = g[j + 1], g[j]
            else:
                break
    return g


def convert(tokens: list[str], tags: list[int], boxes: list[list[int]]) -> dict:
    """Return converted doc or raise Exclude(reason)."""
    n = len(tokens)
    if not (n == len(tags) == len(boxes)) or n == 0:
        raise Exclude("length_mismatch_or_empty")
    if not set(tags) <= KNOWN_TAGS:
        raise Exclude("unknown_source_tag")

    ent: list[tuple[str, int] | None] = [None] * n  # (label, entity_instance_id) per source token
    next_id = [0]

    def mark(label: str, idxs: list[int]):
        eid = next_id[0]
        next_id[0] += 1
        for i in idxs:
            if ent[i] is not None:
                raise Exclude("overlapping_entities")
            ent[i] = (label, eid)

    runs = tag_runs(tags)
    by_tag = defaultdict(list)
    for t, s, e in runs:
        by_tag[t].append((s, e))
    for t in (T_TOTAL, T_DATE, T_DUE, T_SELLER, T_INVNO):
        if len(by_tag[t]) > 1:
            raise Exclude(f"tag{t}_multiple_runs")

    # placeholders must be exactly the injected words
    for t, word in ((T_TABLE, "table"), (T_LOGO, "logo")):
        for s, e in by_tag[t]:
            if tokens[s:e] != [word]:
                raise Exclude(f"placeholder_tag{t}_unexpected_text")

    # VENDOR_NAME: whole tag-6 run (printed seller name). Absent => no label (not invented).
    for s, e in by_tag[T_SELLER]:
        mark("VENDOR_NAME", list(range(s, e)))

    # INVOICE_NUMBER: key words + exactly one value token
    for s, e in by_tag[T_INVNO]:
        if tokens[s:e - 1] not in (["Invoice", "number"], ["INVOICE", "ID"], ["INVOICE", "#"]) or e - s != 3:
            raise Exclude("invoice_number_unexpected_shape")
        mark("INVOICE_NUMBER", [e - 1])

    # INVOICE_DATE (tag 3)
    for s, e in by_tag[T_DATE]:
        key = tokens[s:e - 1]
        if key == ["Due", "Date"]:
            raise Exclude("tag3_contains_due_date")  # source inconsistency, not guessed
        if key not in (["Invoice", "Date"], ["Date"]) or not DATE.match(tokens[e - 1]):
            raise Exclude("invoice_date_unexpected_shape")
        mark("INVOICE_DATE", [e - 1])

    # DUE_DATE (tag 4)
    for s, e in by_tag[T_DUE]:
        if tokens[s:e - 1] != ["Due", "Date"] or not DATE.match(tokens[e - 1]):
            raise Exclude("due_date_unexpected_shape")
        mark("DUE_DATE", [e - 1])

    # TOTAL_AMOUNT + CURRENCY (tag 1): "TOTAL <amt> <cur>" or "BALANCE DUE <amt> <cur>"
    currency_idx = None
    total_val = None
    flags: list[str] = []
    masked_src: set[int] = set()  # source indices excluded from the NER loss (see docs report)
    for s, e in by_tag[T_TOTAL]:
        key = tokens[s:e - 2]
        if key not in (["TOTAL"], ["BALANCE", "DUE"]) or not AMT.match(tokens[e - 2]) or tokens[e - 1] not in CURRENCIES:
            raise Exclude("total_unexpected_shape")
        mark("TOTAL_AMOUNT", [e - 2])
        currency_idx = e - 1
        total_val = float(tokens[e - 2].replace(",", ""))

    # SUBTOTAL / TAX_AMOUNT / unlabeled amount-due lines: explicit printed lines inside tag 13
    subtotal_currency_idx = None
    for k, tok in enumerate(tokens):
        if tags[k] != T_OTHER:
            continue
        if tok in UNLABELED_DUE_KEYS:
            # Amount-due line that the source left in "other". Never relabeled by us:
            #  * if a labeled TOTAL exists it must be a duplicate (same amount) -> stays O
            #    (schema rule: tag only the first/most prominent occurrence);
            #  * if there is no labeled TOTAL the doc is kept but flagged (no label is invented).
            if not (k + 1 < n and AMT.match(tokens[k + 1]) and tags[k + 1] == T_OTHER):
                raise Exclude("amount_due_line_unparsed")
            if "amount_due_unlabeled_in_source" in flags or "amount_due_duplicates_total" in flags:
                raise Exclude("multiple_amount_due_lines")
            if total_val is not None:
                if abs(float(tokens[k + 1].replace(",", "")) - total_val) > 0.005:
                    raise Exclude("amount_due_differs_from_total")
                flags.append("amount_due_duplicates_total")
            else:
                flags.append("amount_due_unlabeled_in_source")
                # The amount (and the currency printed right after it) are what a labeled source
                # would have tagged TOTAL_AMOUNT / CURRENCY. Their "O" is therefore unreliable:
                # keep the tag "O" but exclude these tokens from the loss. The key word stays
                # unmasked (key words are "O" in every document).
                masked_src.add(k + 1)
                if k + 2 < n and tokens[k + 2] in CURRENCIES and tags[k + 2] == T_OTHER:
                    masked_src.add(k + 2)
        if tok == "SUB_TOTAL":
            if not (k + 2 < n and AMT.match(tokens[k + 1]) and tokens[k + 2] in CURRENCIES
                    and tags[k + 1] == tags[k + 2] == T_OTHER):
                raise Exclude("subtotal_unparsed")
            mark("SUBTOTAL", [k + 1])
            subtotal_currency_idx = k + 2
        elif tok == "TAX":
            nxt = tokens[k + 1] if k + 1 < n else ""
            if nxt == "INVOICE":  # "TAX INVOICE" title
                continue
            if not (nxt == "VAT" and k + 4 < n and PCT.match(tokens[k + 2]) and AMT.match(tokens[k + 3])
                    and tokens[k + 4] in CURRENCIES and all(tags[j] == T_OTHER for j in range(k, k + 5))):
                raise Exclude("tax_line_unparsed")
            mark("TAX_AMOUNT", [k + 3])
        elif tok == "VAT":
            if not (k > 0 and tokens[k - 1] == "TAX"):
                raise Exclude("tax_line_unparsed")
        elif GST_TOK.match(tok):
            if not (k + 1 < n and AMT.match(tokens[k + 1]) and tags[k + 1] == T_OTHER):
                raise Exclude("tax_line_unparsed")
            mark("TAX_AMOUNT", [k + 1])

    # CURRENCY: one token, the one next to the total; fallback = the one next to the subtotal.
    if currency_idx is None:
        currency_idx = subtotal_currency_idx
    if currency_idx is not None:
        mark("CURRENCY", [currency_idx])

    # GSTIN: intentionally never labeled (FATURA2 only has placeholder GSTIN strings).

    # ---- drop placeholders, reorder field blocks, build BIO
    keep = [i for i in range(n) if tags[i] not in (T_TABLE, T_LOGO)]
    kept = set(keep)
    groups = [(s, e) for s, e in field_groups(tags, boxes) if s in kept]
    ordered = paddle_like_order(groups, boxes)
    order = [i for s, e in ordered for i in range(s, e)]
    if sorted(order) != keep:
        raise Exclude("reorder_lost_tokens")

    out_tokens, out_tags, out_boxes, prev = [], [], [], None
    for i in order:
        out_tokens.append(tokens[i])
        out_boxes.append(boxes[i])
        if ent[i] is None:
            out_tags.append("O")
            prev = None
        else:
            label, eid = ent[i]
            out_tags.append(("I-" if prev == eid else "B-") + label)
            prev = eid
    # a vendor name split by reordering would show up as two B- tags
    if sum(t == "B-VENDOR_NAME" for t in out_tags) > 1:
        raise Exclude("vendor_split_by_reorder")
    if any(ent[i] is not None for i in masked_src):
        raise Exclude("masked_token_is_entity")
    # loss_mask[i] == 1: token i takes part in the loss; 0: ignore (ner_tags[i] stays as converted)
    loss_mask = [0 if i in masked_src else 1 for i in order]
    if any(m == 0 and t != "O" for m, t in zip(loss_mask, out_tags)):
        raise Exclude("masked_token_not_O")
    return {"tokens": out_tokens, "ner_tags": out_tags, "source_bboxes": out_boxes,
            "source_token_idx": order, "quality_flags": flags, "loss_mask": loss_mask}


# --------------------------------------------------------------------------- template features
def template_signature(docs: list[dict]) -> str:
    """Structure signature used to stratify validation templates."""
    n = len(docs)
    feats = []
    for t, name in ((T_TOTAL, "total"), (T_WORDS, "words"), (T_DUE, "due"), (T_BUYER, "buyer"),
                    (T_BILL, "bill"), (T_SHIP, "ship"), (T_INVNO, "invno"), (T_SELLER, "vendor")):
        feats.append(name if sum(t in d["src_tagset"] for d in docs) > n / 2 else "-")
    for lab in ("SUBTOTAL", "TAX_AMOUNT"):
        feats.append(lab[:3] if sum(any(x.endswith(lab) for x in d["ner_tags"]) for d in docs) > n / 2 else "-")
    return "|".join(feats)


def systematic_pick(items: list[str], k: int, rng: random.Random) -> list[str]:
    """Systematic sample of k items from an already group-sorted list (proportional stratification)."""
    step = len(items) / k
    start = rng.uniform(0, step)
    return [items[min(int(start + i * step), len(items) - 1)] for i in range(k)]


# --------------------------------------------------------------------------- main
def main() -> None:
    ANN.mkdir(parents=True, exist_ok=True)
    SEL_IMG.mkdir(parents=True, exist_ok=True)

    # 1. load all non-image columns
    src: dict[str, list[dict]] = {}
    for sp, n_rows in SRC_SPLITS.items():
        rows = pq.read_table(RAW / f"{sp}-00000-of-00001.parquet",
                             columns=["id", "tokens", "ner_tags", "bboxes"]).to_pylist()
        assert len(rows) == n_rows, (sp, len(rows))
        src[sp] = rows

    # 2. convert everything, collecting exclusion reasons
    templates: dict[str, list[dict]] = {}
    excluded = Counter()
    excluded_by_template = defaultdict(Counter)
    total_docs = 0
    for sp, rows in src.items():
        for ri, r in enumerate(rows):
            total_docs += 1
            tid = f"{sp}-{ri // BLOCK:02d}"
            try:
                d = convert(r["tokens"], r["ner_tags"], r["bboxes"])
            except Exclude as ex:
                excluded[ex.reason] += 1
                excluded_by_template[tid][ex.reason] += 1
                continue
            d.update(src_split=sp, row_index=ri, src_id=r["id"], template_id=tid,
                     src_tagset=set(r["ner_tags"]),
                     seller=" ".join(t for t, g in zip(r["tokens"], r["ner_tags"]) if g == T_SELLER))
            templates.setdefault(tid, []).append(d)

    # 2b. exact-duplicate token sequences inside the pool (drop later copies)
    seen, dups = {}, 0
    for tid in sorted(templates):
        keep = []
        for d in templates[tid]:
            key = tuple(d["tokens"])
            if key in seen:
                dups += 1
                continue
            seen[key] = d["row_index"]
            keep.append(d)
        templates[tid] = keep

    all_tids = sorted(f"{sp}-{b:02d}" for sp, n in SRC_SPLITS.items() for b in range(n // BLOCK))
    assert len(all_tids) == 50 and all(tid in templates for tid in all_tids)
    pool_sizes = {tid: len(templates[tid]) for tid in all_tids}

    # 3. template-level split: official test templates fixed, val from train templates (seed 42)
    test_t = [t for t in all_tids if t.startswith("test-")]
    train_pool = [t for t in all_tids if t.startswith("train-")]
    sigs = {t: template_signature(templates[t]) for t in all_tids}
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for t in train_pool:
        groups[sigs[t]].append(t)
    ordered = []
    for sig in sorted(groups):
        g = sorted(groups[sig])
        rng.shuffle(g)
        ordered += g
    val_t = sorted(systematic_pick(ordered, 8, rng))
    assert len(set(val_t)) == 8, "systematic pick collided"
    # guarantee: every signature with >= 4 templates has a validation template
    big_missing = [s for s, g in groups.items() if len(g) >= 4 and not set(g) & set(val_t)]
    train_t = sorted(set(train_pool) - set(val_t))
    assert len(train_t) == 35

    # 4. per-template quotas (Option A)
    quota = {t: 6 for t in train_t}
    v5 = set(rng.sample(val_t, 3))
    quota.update({t: (5 if t in v5 else 6) for t in val_t})
    t7 = set(rng.sample(test_t, 3))
    quota.update({t: (7 if t in t7 else 6) for t in test_t})
    split_of = {**{t: "train" for t in train_t}, **{t: "val" for t in val_t}, **{t: "test" for t in test_t}}
    assert sum(q for t, q in quota.items() if split_of[t] == "train") == 210
    assert sum(q for t, q in quota.items() if split_of[t] == "val") == 45
    assert sum(q for t, q in quota.items() if split_of[t] == "test") == 45
    for t, q in quota.items():
        assert pool_sizes[t] >= q, f"template {t} has only {pool_sizes[t]} valid docs, needs {q}"

    # 5. sample documents inside each template (seed 42 per template)
    picked = []
    for t in all_tids:
        r2 = random.Random(f"{SEED}:{t}")
        pool = sorted(templates[t], key=lambda d: d["row_index"])
        picked += sorted(r2.sample(pool, quota[t]), key=lambda d: d["row_index"])

    # 6. images (hash for duplicate check) + JSONL
    pf = {sp: pq.ParquetFile(RAW / f"{sp}-00000-of-00001.parquet") for sp in SRC_SPLITS}
    rg_rows = {sp: [pf[sp].metadata.row_group(i).num_rows for i in range(pf[sp].num_row_groups)] for sp in pf}
    rg_cache: dict = {}

    def image_bytes(sp: str, ri: int) -> bytes:
        acc = 0
        for gi, nrows in enumerate(rg_rows[sp]):
            if ri < acc + nrows:
                if (sp, gi) not in rg_cache:
                    rg_cache.clear()
                    rg_cache[(sp, gi)] = pf[sp].read_row_group(gi, columns=["image"]).to_pylist()
                return rg_cache[(sp, gi)][ri - acc]["image"]["bytes"]
            acc += nrows
        raise IndexError(ri)

    out = {"train": [], "val": [], "test": []}
    for d in picked:
        doc_id = f"fatura2-{d['src_split']}-{d['row_index']:05d}"
        img = image_bytes(d["src_split"], d["row_index"])
        (SEL_IMG / f"{doc_id}.jpg").write_bytes(img)
        out[split_of[d["template_id"]]].append({
            "id": doc_id,
            "source_file": f"raw/invoices/fatura2_selected/images/{doc_id}.jpg",
            "vendor_group": d["template_id"],
            "ocr_engine": "fatura2_ground_truth",
            "tokens": d["tokens"],
            "ner_tags": d["ner_tags"],
            "bboxes": None,
            "split": split_of[d["template_id"]],
            "template_id": d["template_id"],
            "source_dataset": "tasiam/FATURA2-invoices",
            "source_split": d["src_split"],
            "source_row_index": d["row_index"],
            "source_id": d["src_id"],
            "image_sha256": hashlib.sha256(img).hexdigest(),
            "quality_flags": d["quality_flags"],
            "loss_mask": d["loss_mask"],
            "source_token_idx": d["source_token_idx"],
            "source_bboxes": d["source_bboxes"],
        })
    for name, docs in out.items():
        with open(ANN / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for doc in docs:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    (ANN / "labels.json").write_text(json.dumps(BIO, indent=1), encoding="utf-8")

    manifest = {
        "seed": SEED,
        "template_key": "<source_split>-<row_index // 200>",
        "allocation": {t: {"split": split_of[t], "docs": quota[t], "valid_pool": pool_sizes[t],
                           "signature": sigs[t]} for t in all_tids},
        "documents": {n: [{"id": d["id"], "source_split": d["source_split"], "source_row_index": d["source_row_index"],
                           "source_id": d["source_id"], "template_id": d["template_id"]} for d in docs]
                      for n, docs in out.items()},
    }
    (ANN / "split_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    summary = {
        "source_docs": total_docs,
        "excluded_total": sum(excluded.values()),
        "excluded_by_reason": dict(excluded.most_common()),
        "excluded_duplicates_token_sequence": dups,
        "valid_pool_total": sum(pool_sizes.values()),
        "valid_pool_min_per_template": min(pool_sizes.values()),
        "templates": {"train": train_t, "val": val_t, "test": test_t},
        "val_signature_groups_without_val_template_(size>=4)": big_missing,
        "signature_group_sizes_train_pool": {s: len(g) for s, g in sorted(groups.items())},
        "split_counts": {k: len(v) for k, v in out.items()},
        "per_template_counts": dict(Counter(d["template_id"] for d in picked)),
    }
    (ANN / "preparation_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("source_docs", "excluded_total", "excluded_by_reason",
                                               "excluded_duplicates_token_sequence", "valid_pool_min_per_template",
                                               "split_counts", "val_signature_groups_without_val_template_(size>=4)")},
                     indent=1))
    print("val templates:", val_t)


if __name__ == "__main__":
    main()
