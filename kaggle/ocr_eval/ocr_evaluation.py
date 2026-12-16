"""Evaluate saved OCR outputs against the FATURA2 ground-truth tokens (pure Python, CPU only).

Inputs  (read only): test.jsonl, <ocr_dir>/<doc id>.json
Outputs (new files in a separate output directory):
    per_document.csv, summary.json, entity_recall.json, unmatched_words.json

Never writes next to the ground truth or the images (see assert_safe_output_dir).
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from ocr_text_metrics import (
    aggregate,
    document_metrics,
    merge_entity_counts,
    overall_entity_recall,
    unmatched_words,
    words_from_lines,
    normalize_text,
)

EXPECTED_DOCS = 45
LIMITATIONS = [
    "Synthetic FATURA2 invoices: clean generator layouts, fixed fonts, a few vendor strings, EUR/USD/$ only. "
    "Results do not transfer to scanned or photographed real invoices.",
    "Ground truth is the generator's text, not human-transcribed OCR labels. Reading order of the stored "
    "tokens is only an approximation (field blocks sorted like PaddleOCR; boxes are per field block). "
    "Standard CER/WER depend on that order, so bag-of-words and order-insensitive numbers are primary.",
    "The ground truth has no 'table' / 'logo' placeholder tokens and does not contain text printed inside "
    "table and logo regions; OCR text from those regions counts as extra OCR words and lowers precision "
    "and raises CER/WER insertions. Recall is not affected by it.",
    "Exact string match: OCR may split or merge words differently from the generator (e.g. 'Total:' vs "
    "'Total'). These count as misses even when the characters are close.",
    "Entity-word recall is an OCR limitation indicator: it says how much of the target text is available "
    "as exact OCR words. It is NOT a ceiling or guarantee for extraction accuracy (a model can use "
    "context to repair near-misses, and a recalled word can still be extracted wrongly).",
    "Only 45 documents from 7 templates: wide uncertainty, especially for rare labels.",
]
DEFINITIONS = {
    "words": "NFKC-normalised text split on whitespace; case kept; punctuation kept.",
    "multiset_matching": "Words are counted; one OCR word instance satisfies at most one ground-truth word. "
                         "matched = sum over distinct words of min(count_gt, count_ocr).",
    "exact_word_match_rate": "matched ground-truth words / ground-truth words (bag-of-words recall).",
    "precision": "matched words / OCR words.",
    "entity_word_recall": "share of ground-truth words inside entity spans that are matched exactly in the OCR "
                          "multiset. Reported with entity-first (optimistic) and others-first (conservative) "
                          "allocation of duplicate strings.",
    "entity_exact_recall": "share of whole entities whose every word is matched.",
    "cer_wer": "Levenshtein distance / reference length on ground-truth words in stored order vs OCR words in "
               "OCR line order.",
    "cer_wer_order_insensitive": "same, after sorting the words of both sides alphabetically.",
}


def sha256_file(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_ground_truth(jsonl: Path, expected: int | None = EXPECTED_DOCS) -> list[dict]:
    """Read the test split; fail loudly unless it is exactly the official test set."""
    docs = [json.loads(x) for x in Path(jsonl).read_text(encoding="utf-8").splitlines() if x.strip()]
    if expected is not None and len(docs) != expected:
        raise ValueError(f"expected {expected} documents, found {len(docs)}")
    ids = [d["id"] for d in docs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate document ids")
    bad = [d["id"] for d in docs if d.get("split") != "test" or not str(d.get("template_id", "")).startswith("test-")]
    if bad:
        raise ValueError(f"not official test documents: {bad[:5]}")
    for d in docs:
        if len(d["tokens"]) != len(d["ner_tags"]):
            raise ValueError(f"{d['id']}: tokens/ner_tags length mismatch")
    return docs


def load_ocr_lines(path: Path) -> list[str]:
    """Texts of one saved OCR output file, in OCR order."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [str(line["text"]) for line in data["lines"]]


def assert_safe_output_dir(out_dir: Path, *protected: Path) -> None:
    """Refuse to write into a protected input folder or a folder holding source data."""
    out = Path(out_dir).resolve()
    for p in protected:
        p = Path(p).resolve()
        root = p.parent if p.is_file() else p  # a protected file protects the folder that holds it
        if out == root or root in out.parents:
            raise ValueError(f"refusing to write results into the input location {root}")
    if out.exists() and any(out.glob("*.jpg")):
        raise ValueError(f"{out} contains images; choose a separate output directory")
    if (out / "test.jsonl").exists():
        raise ValueError(f"{out} contains test.jsonl; choose a separate output directory")


CSV_FIELDS = [
    "id", "template_id", "gt_words", "ocr_words", "matched_words", "exact_word_match_rate", "precision", "f1",
    "f1_casefold", "cer_order_insensitive", "wer_order_insensitive", "cer", "wer",
    "entity_words", "entity_words_matched_entity_first", "entity_words_matched_others_first",
]


def evaluate(gt_docs: list[dict], ocr_dir: Path, out_dir: Path, meta: dict | None = None,
             protected: tuple[Path, ...] = ()) -> dict:
    """Score every document, write the four result files and return the summary dict."""
    ocr_dir, out_dir = Path(ocr_dir), Path(out_dir)
    assert_safe_output_dir(out_dir, *protected)
    missing = [d["id"] for d in gt_docs if not (ocr_dir / f"{d['id']}.json").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} OCR output(s) missing, e.g. {missing[:3]}")

    rows, per_doc, miss_gt, extra_ocr = [], [], Counter(), Counter()
    for d in gt_docs:
        lines = load_ocr_lines(ocr_dir / f"{d['id']}.json")
        m = document_metrics(d["tokens"], d["ner_tags"], lines)
        rows.append(m)
        ent_words = sum(r["entity_words"] for r in m["entity"].values())
        per_doc.append({"id": d["id"], "template_id": d["template_id"],
                        "entity_words": ent_words,
                        "entity_words_matched_entity_first": sum(r["words_matched_entity_first"] for r in m["entity"].values()),
                        "entity_words_matched_others_first": sum(r["words_matched_others_first"] for r in m["entity"].values()),
                        **{k: m[k] for k in CSV_FIELDS if k in m}})
        mg, eo = unmatched_words([normalize_text(w) for w in d["tokens"]], words_from_lines(lines))
        miss_gt.update(mg)
        extra_ocr.update(eo)

    agg = aggregate(rows)
    by_template: dict[str, list[dict]] = defaultdict(list)
    for d, r in zip(gt_docs, rows):
        by_template[d["template_id"]].append(r)
    per_label = merge_entity_counts([r["entity"] for r in rows])
    entity_summary = {"per_label": per_label, "overall": overall_entity_recall(per_label),
                      "per_template": {t: overall_entity_recall(merge_entity_counts([r["entity"] for r in rs]))
                                       for t, rs in sorted(by_template.items())}}
    summary = {
        "documents": len(gt_docs),
        "primary_bag_of_words_and_order_insensitive": {
            "exact_word_match_rate_micro": agg["micro"]["exact_word_match_rate"],
            "precision_micro": agg["micro"]["precision"],
            "f1_micro": agg["micro"]["f1"],
            "cer_order_insensitive_micro": agg["micro"]["cer_order_insensitive"],
            "wer_order_insensitive_micro": agg["micro"]["wer_order_insensitive"],
            "entity_word_recall_entity_first": entity_summary["overall"]["entity_word_recall_entity_first"],
            "entity_word_recall_others_first": entity_summary["overall"]["entity_word_recall_others_first"],
        },
        "secondary_standard_order_dependent": {"cer_micro": agg["micro"]["cer"], "wer_micro": agg["micro"]["wer"]},
        "aggregate": agg,
        "per_template": {t: aggregate(rs) for t, rs in sorted(by_template.items())},
        "worst_documents_by_f1": [{"id": p["id"], "template_id": p["template_id"], "f1": p["f1"]}
                                  for p in sorted(per_doc, key=lambda x: x["f1"])[:5]],
        "definitions": DEFINITIONS,
        "limitations": LIMITATIONS,
        "run_metadata": meta or {},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "per_document.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for p in per_doc:
            w.writerow({k: (round(p[k], 6) if isinstance(p[k], float) else p[k]) for k in CSV_FIELDS})
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_dir / "entity_recall.json").write_text(json.dumps(entity_summary, indent=1), encoding="utf-8")
    (out_dir / "unmatched_words.json").write_text(json.dumps({
        "ground_truth_words_not_found_in_ocr": miss_gt.most_common(40),
        "ocr_words_without_ground_truth_partner": extra_ocr.most_common(40),
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    return summary
