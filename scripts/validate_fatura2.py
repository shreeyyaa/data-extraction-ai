"""Independent validation of the prepared FATURA2 annotation files.

Reads data/annotations/*.jsonl and re-checks every document against the *source* parquet
(entities are re-derived here from the raw source tags, not by importing the converter).

Run:  .venv\\Scripts\\python scripts\\validate_fatura2.py
Exit code 1 if any check fails. Writes data/annotations/validation_results.json.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "invoices" / "fatura2" / "data"
ANN = ROOT / "data" / "annotations"
DATA = ROOT / "data"

AMT = re.compile(r"^[\d,]*\d\.\d{1,2}$")
DATE = re.compile(r"^\d{2}-[A-Za-z]{3}-\d{4}$")
GST_TOK = re.compile(r"^GST\(\d+(\.\d+)?%\)$")
PCT = re.compile(r"^\(\d+(\.\d+)?%\)$")
CURRENCIES = {"EUR", "USD", "$"}
SINGLE = ["VENDOR_NAME", "INVOICE_NUMBER", "INVOICE_DATE", "DUE_DATE", "SUBTOTAL", "TOTAL_AMOUNT", "CURRENCY"]

failures: list[str] = []
checks: dict[str, object] = {}


def check(name: str, ok: bool, detail: object = None) -> None:
    checks[name] = {"pass": bool(ok), **({"detail": detail} if detail is not None else {})}
    if not ok:
        failures.append(f"{name}: {detail}")


def spans(tags: list[str]) -> list[tuple[str, list[int]]]:
    out, cur = [], None
    for i, t in enumerate(tags):
        if t == "O":
            cur = None
        elif t.startswith("B-") or cur is None or cur[0] != t[2:]:
            cur = (t[2:], [i])
            out.append(cur)
        else:
            cur[1].append(i)
    return out


def main() -> None:
    labels = json.loads((ANN / "labels.json").read_text(encoding="utf-8"))
    check("labels_count_19_and_O_first", len(labels) == 19 and labels[0] == "O", len(labels))
    label_set = set(labels)

    docs: dict[str, list[dict]] = {}
    for name in ("train", "val", "test"):
        with open(ANN / f"{name}.jsonl", encoding="utf-8") as f:
            docs[name] = [json.loads(line) for line in f]
    manifest = json.loads((ANN / "split_manifest.json").read_text(encoding="utf-8"))

    # ---- split counts
    counts = {k: len(v) for k, v in docs.items()}
    check("split_counts_210_45_45", counts == {"train": 210, "val": 45, "test": 45}, counts)
    allv = [d for v in docs.values() for d in v]
    check("total_300", len(allv) == 300, len(allv))
    check("split_field_matches_file", all(d["split"] == n for n, v in docs.items() for d in v))

    # ---- required metadata
    req = ["id", "source_file", "vendor_group", "ocr_engine", "tokens", "ner_tags", "bboxes", "split", "template_id",
           "source_dataset", "source_split", "source_row_index", "source_id", "image_sha256", "source_token_idx",
           "source_bboxes", "quality_flags", "loss_mask"]
    missing = [f"{d.get('id', '?')}: missing {k}" for d in allv for k in req if k not in d]
    check("required_fields_present", not missing, missing[:5])
    check("vendor_group_equals_template_id", all(d["vendor_group"] == d["template_id"] for d in allv))
    check("template_id_matches_source_row", all(
        d["template_id"] == f"{d['source_split']}-{d['source_row_index'] // 200:02d}" for d in allv))

    # ---- alignment
    bad = [d["id"] for d in allv if not (len(d["tokens"]) == len(d["ner_tags"]) == len(d["source_token_idx"])
                                         == len(d["source_bboxes"]))]
    check("token_tag_alignment", not bad, bad[:5])
    check("tags_in_label_list", all(t in label_set for d in allv for t in d["ner_tags"]),
          sorted({t for d in allv for t in d["ner_tags"]} - label_set))
    check("tokens_nonempty_strings", all(t and t.strip() == t for d in allv for t in d["tokens"]))

    # ---- BIO transitions
    bio_bad = []
    for d in allv:
        prev = "O"
        for i, t in enumerate(d["ner_tags"]):
            if t.startswith("I-") and prev[2:] != t[2:]:
                bio_bad.append((d["id"], i, prev, t))
            prev = t
    check("bio_transitions_valid", not bio_bad, bio_bad[:5])

    # ---- single-occurrence rules, GSTIN, placeholders
    multi = []
    for d in allv:
        c = Counter(l for l, _ in spans(d["ner_tags"]))
        for lab in SINGLE:
            if c[lab] > 1:
                multi.append((d["id"], lab, c[lab]))
    check("single_occurrence_labels", not multi, multi[:5])
    check("no_GSTIN_labels", not any("GSTIN" in t for d in allv for t in d["ner_tags"]))
    check("no_placeholder_tokens_table_logo", not any(t in ("table", "logo") for d in allv for t in d["tokens"]))

    # ---- duplicates
    ids = [d["id"] for d in allv]
    check("unique_ids", len(ids) == len(set(ids)))
    check("unique_source_rows", len({(d["source_split"], d["source_row_index"]) for d in allv}) == 300)
    check("unique_token_sequences", len({tuple(d["tokens"]) for d in allv}) == 300)
    check("unique_image_hashes", len({d["image_sha256"] for d in allv}) == 300)
    img_ok = True
    for d in allv:
        p = DATA / d["source_file"]
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != d["image_sha256"]:
            img_ok = False
            break
    check("images_exist_and_hash_matches", img_ok)

    # ---- template leakage
    tsplits = defaultdict(set)
    for n, v in docs.items():
        for d in v:
            tsplits[d["template_id"]].add(n)
    leaks = {t: sorted(s) for t, s in tsplits.items() if len(s) > 1}
    check("no_template_in_multiple_splits", not leaks, leaks)
    t_by_split = {n: sorted({d["template_id"] for d in v}) for n, v in docs.items()}
    check("template_counts_35_8_7", {k: len(v) for k, v in t_by_split.items()} == {"train": 35, "val": 8, "test": 7},
          {k: len(v) for k, v in t_by_split.items()})
    check("50_templates_each_used_once", len(tsplits) == 50)
    check("test_templates_are_official_test_split", all(t.startswith("test-") for t in t_by_split["test"]) and
          all(d["source_split"] == "test" for d in docs["test"]))
    check("train_val_from_official_train_split", all(d["source_split"] == "train" for n in ("train", "val") for d in docs[n]))
    alloc = {t: v["docs"] for t, v in manifest["allocation"].items()}
    actual = Counter(d["template_id"] for d in allv)
    check("per_template_counts_match_manifest", dict(actual) == alloc)
    check("per_template_counts_in_5_to_7", all(5 <= c <= 7 for c in actual.values()), dict(Counter(actual.values())))
    sellers = defaultdict(set)
    for n, v in docs.items():
        for d in v:
            sp = spans(d["ner_tags"])
            for lab, idx in sp:
                if lab == "VENDOR_NAME":
                    sellers[" ".join(d["tokens"][i] for i in idx)].add(n)
    check("no_vendor_name_in_multiple_splits", all(len(s) == 1 for s in sellers.values()),
          {k: sorted(v) for k, v in sellers.items() if len(v) > 1})

    # ---- cross-check against the source parquet (independent re-derivation)
    src = {sp: pq.read_table(RAW / f"{sp}-00000-of-00001.parquet", columns=["id", "tokens", "ner_tags", "bboxes"]).to_pylist()
           for sp in ("train", "test")}
    problems: list[str] = []
    order_violations = 0
    for d in allv:
        r = src[d["source_split"]][d["source_row_index"]]
        st, sg, sb = r["tokens"], r["ner_tags"], r["bboxes"]
        if str(r["id"]) != str(d["source_id"]):
            problems.append(f"{d['id']}: source id mismatch")
        idx = d["source_token_idx"]
        if len(set(idx)) != len(idx):
            problems.append(f"{d['id']}: repeated source index")
        if any(st[j] != t for j, t in zip(idx, d["tokens"])) or any(sb[j] != b for j, b in zip(idx, d["source_bboxes"])):
            problems.append(f"{d['id']}: tokens/boxes differ from source")
        expected_keep = [i for i, g in enumerate(sg) if g not in (10, 11)]
        if sorted(idx) != expected_keep:
            problems.append(f"{d['id']}: kept token set differs (placeholders/loss)")
        # entity values re-derived from the raw source
        exp: dict[str, list[list[str]]] = defaultdict(list)
        n = len(st)
        runs = defaultdict(list)
        s0 = 0
        for i in range(1, n + 1):
            if i == n or sg[i] != sg[s0]:
                runs[sg[s0]].append((s0, i))
                s0 = i
        for s, e in runs[6]:
            exp["VENDOR_NAME"].append(st[s:e])
        for s, e in runs[12]:
            exp["INVOICE_NUMBER"].append([st[e - 1]])
        for s, e in runs[3]:
            exp["INVOICE_DATE"].append([st[e - 1]])
        for s, e in runs[4]:
            exp["DUE_DATE"].append([st[e - 1]])
        for s, e in runs[1]:
            exp["TOTAL_AMOUNT"].append([st[e - 2]])
            exp["CURRENCY"].append([st[e - 1]])
        sub_cur = None
        for k in range(n):
            if sg[k] != 13:
                continue
            if st[k] == "SUB_TOTAL":
                exp["SUBTOTAL"].append([st[k + 1]])
                sub_cur = st[k + 2]
            elif st[k] == "TAX" and k + 1 < n and st[k + 1] == "VAT":
                exp["TAX_AMOUNT"].append([st[k + 3]])
            elif GST_TOK.match(st[k]):
                exp["TAX_AMOUNT"].append([st[k + 1]])
        if not exp["CURRENCY"] and sub_cur:
            exp["CURRENCY"].append([sub_cur])
        got: dict[str, list[list[str]]] = defaultdict(list)
        for lab, ix in spans(d["ner_tags"]):
            got[lab].append([d["tokens"][i] for i in ix])
        for lab in set(exp) | set(got):
            if sorted(map(tuple, exp[lab])) != sorted(map(tuple, got[lab])):
                problems.append(f"{d['id']}: {lab} expected {exp[lab]} got {got[lab]}")
        # value-shape sanity
        for lab, vals in got.items():
            for v in vals:
                if lab in ("INVOICE_DATE", "DUE_DATE") and not DATE.match(v[0]):
                    problems.append(f"{d['id']}: bad date {v}")
                if lab in ("SUBTOTAL", "TAX_AMOUNT", "TOTAL_AMOUNT") and not AMT.match(v[0]):
                    problems.append(f"{d['id']}: bad amount {v}")
                if lab == "CURRENCY" and v[0] not in CURRENCIES:
                    problems.append(f"{d['id']}: bad currency {v}")
        # entity tokens must not include key words
        key_words = {"Invoice", "Date", "Due", "number", "INVOICE", "ID", "#", "TOTAL", "BALANCE", "DUE", "SUB_TOTAL", "TAX", "VAT"}
        for lab, vals in got.items():
            if lab != "VENDOR_NAME" and any(t in key_words for v in vals for t in v):
                problems.append(f"{d['id']}: key word inside {lab}")
        # reading order: field blocks never go up by more than the 10 px tolerance
        prev_y, prev_box = None, None
        for b in d["source_bboxes"]:
            if prev_box is not None and b != prev_box:
                if prev_y is not None and b[1] < prev_y - 9:
                    order_violations += 1
                    break
                prev_y = b[1]
            elif prev_box is None:
                prev_y = b[1]
            prev_box = b
        # quality flags consistent with source
        has_total = bool(runs[1])
        has_due_line = any(t in ("DUE_AMOUNT", "AMOUNT_DUE", "BALANCE_DUE") for t in st)
        want = (["amount_due_duplicates_total"] if has_due_line and has_total else
                ["amount_due_unlabeled_in_source"] if has_due_line else [])
        if d["quality_flags"] != want:
            problems.append(f"{d['id']}: quality_flags {d['quality_flags']} != {want}")
    check("source_crosscheck_entities_tokens_boxes", not problems, problems[:8])
    check("reading_order_monotone_within_tolerance", order_violations == 0, order_violations)

    # ---- loss_mask (independent re-derivation: masked = amount (+ currency) after an unlabeled due key)
    mask_bad = []
    for d in allv:
        t, tg, m = d["tokens"], d["ner_tags"], d.get("loss_mask")
        if not isinstance(m, list):
            mask_bad.append(f"{d['id']}: loss_mask missing")
            continue
        if not (len(t) == len(tg) == len(m)) or any(type(x) is not int or x not in (0, 1) for x in m):
            mask_bad.append(f"{d['id']}: malformed mask")
            continue
        want = set()
        if "amount_due_unlabeled_in_source" in d["quality_flags"]:
            k = next(i for i, x in enumerate(t) if x in ("DUE_AMOUNT", "AMOUNT_DUE", "BALANCE_DUE"))
            want.add(k + 1)
            if k + 2 < len(t) and t[k + 2] in CURRENCIES and tg[k + 2] == "O":
                want.add(k + 2)
        got = {i for i, x in enumerate(m) if x == 0}
        if got != want:
            mask_bad.append(f"{d['id']}: masked {sorted(got)} != {sorted(want)}")
        if any(tg[i] != "O" for i in got):
            mask_bad.append(f"{d['id']}: masked token has entity tag")
    check("loss_mask_matches_flagged_amount_due", not mask_bad, mask_bad[:5])
    masked_docs = [d for d in allv if 0 in d.get("loss_mask", [])]
    check("loss_mask_only_in_12_train_docs",
          len(masked_docs) == 12 and all(d["split"] == "train" for d in masked_docs),
          {"docs": len(masked_docs), "tokens": sum(m == 0 for d in allv for m in d.get("loss_mask", []))})

    # ---- summary numbers for the report
    support = {}
    for n, v in docs.items():
        c = Counter()
        docs_with = Counter()
        for d in v:
            labs = Counter(l for l, _ in spans(d["ner_tags"]))
            c.update(labs)
            docs_with.update(labs.keys())
        support[n] = {"entities": dict(sorted(c.items())), "docs_with_label": dict(sorted(docs_with.items()))}
    lens = [len(d["tokens"]) for d in allv]
    stats = {
        "tokens_per_doc": {"min": min(lens), "mean": round(sum(lens) / len(lens), 1), "max": max(lens)},
        "max_chars_per_doc": max(sum(len(t) for t in d["tokens"]) for d in allv),
        "O_token_share": round(sum(t == "O" for d in allv for t in d["ner_tags"]) / sum(lens), 4),
        "loss_mask": {"masked_docs": len(masked_docs), "masked_tokens": sum(m == 0 for d in allv for m in d.get("loss_mask", [])),
                      "masked_docs_by_template": dict(Counter(d["template_id"] for d in masked_docs))},
        "docs_with_quality_flags": dict(Counter(f for d in allv for f in d["quality_flags"])),
        "docs_with_quality_flags_by_split": {n: dict(Counter(f for d in v for f in d["quality_flags"])) for n, v in docs.items()},
        "templates_per_split": t_by_split,
        "docs_per_template": dict(sorted(actual.items())),
        "label_support": support,
        "templates_without_vendor_label": sorted(
            t for t in tsplits if not any(l == "VENDOR_NAME" for d in allv if d["template_id"] == t for l, _ in spans(d["ner_tags"]))),
    }
    result = {"all_passed": not failures, "checks": checks, "stats": stats}
    (ANN / "validation_results.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    for k, v in checks.items():
        print(("PASS " if v["pass"] else "FAIL ") + k + ("" if v["pass"] else f"  -> {v.get('detail')}"))
    print("\nALL CHECKS PASSED" if not failures else f"\n{len(failures)} CHECK(S) FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
