"""Pure-Python text normalisation and OCR metrics (no PaddleOCR, no numpy).

Definitions (also in docs/OCR_EVALUATION_GUIDE.md):

* words        : text normalised with Unicode NFKC, split on whitespace. Case is kept
                 (dates and ids are case-sensitive); a casefolded variant is reported separately.
* multiset     : words are counted, not de-duplicated. One OCR word instance can satisfy at most
                 ONE ground-truth word instance (so "USD" printed 3 times needs 3 OCR "USD").
* matched      : sum over distinct words of min(count_gt, count_ocr).
* exact word match rate (== bag-of-words recall)
               : matched / number of ground-truth words.
* precision    : matched / number of OCR words.   F1 = harmonic mean.
* entity-word recall
               : among ground-truth words that lie inside an entity span (B-/I- tags), the share
                 that is matched exactly in the OCR multiset. Computed per label. Because the same
                 string can appear both inside and outside an entity (e.g. "USD"), two allocations
                 are reported: entity-first (optimistic) and others-first (conservative).
* CER / WER    : Levenshtein distance / reference length. Standard version uses the ground-truth
                 words in the stored order against OCR words in the OCR line order. The
                 order-insensitive version sorts the words of both sides first.
                 Reading order of the ground truth is only approximate, so the order-insensitive
                 numbers and the bag-of-words numbers are the primary results.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from typing import Sequence


# ----------------------------------------------------------------------------- normalisation
def normalize_text(text: str, casefold: bool = False) -> str:
    """NFKC, collapse every whitespace run to one space, strip. Optionally casefold."""
    out = " ".join(unicodedata.normalize("NFKC", text).split())
    return out.casefold() if casefold else out


def split_words(text: str, casefold: bool = False) -> list[str]:
    """Normalise then split on whitespace. Punctuation is never stripped or merged."""
    s = normalize_text(text, casefold)
    return s.split(" ") if s else []


def words_from_lines(lines: Sequence[str], casefold: bool = False) -> list[str]:
    """OCR lines -> words, keeping the OCR line order."""
    out: list[str] = []
    for line in lines:
        out.extend(split_words(line, casefold))
    return out


# ----------------------------------------------------------------------------- edit distance
def levenshtein(a: Sequence, b: Sequence) -> int:
    """Edit distance (insert/delete/substitute = 1) between two sequences (str or list)."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def error_rate(ref: Sequence, hyp: Sequence) -> tuple[int, int, float]:
    """(edit errors, reference length, rate). Empty reference: rate 0.0 if hyp empty else 1.0."""
    errors = levenshtein(ref, hyp)
    n = len(ref)
    if n == 0:
        return errors, 0, 0.0 if len(hyp) == 0 else 1.0
    return errors, n, errors / n


# ----------------------------------------------------------------------------- bag of words
def bag_metrics(gt_words: Sequence[str], ocr_words: Sequence[str]) -> dict:
    """Multiset word matching: precision, recall (= exact word match rate) and F1."""
    g, o = Counter(gt_words), Counter(ocr_words)
    matched = sum((g & o).values())  # & = min of counts
    n_gt, n_ocr = len(gt_words), len(ocr_words)
    recall = matched / n_gt if n_gt else 0.0
    precision = matched / n_ocr if n_ocr else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"gt_words": n_gt, "ocr_words": n_ocr, "matched_words": matched,
            "exact_word_match_rate": recall, "precision": precision, "f1": f1}


def unmatched_words(gt_words: Sequence[str], ocr_words: Sequence[str]) -> tuple[Counter, Counter]:
    """(ground-truth words OCR missed, OCR words with no ground-truth partner), as multisets."""
    g, o = Counter(gt_words), Counter(ocr_words)
    return g - o, o - g


# ----------------------------------------------------------------------------- entities
def entity_spans(tags: Sequence[str]) -> list[tuple[str, list[int]]]:
    """BIO tags -> [(label, [word indices])]. Expects valid BIO (checked by the validator)."""
    spans: list[tuple[str, list[int]]] = []
    for i, t in enumerate(tags):
        if t == "O":
            continue
        prefix, label = t.split("-", 1)
        if prefix == "B" or not spans or spans[-1][0] != label or spans[-1][1][-1] != i - 1:
            spans.append((label, [i]))
        else:
            spans[-1][1].append(i)
    return spans


def allocate_matches(gt_words: Sequence[str], ocr_words: Sequence[str], priority: Sequence[int]) -> list[bool]:
    """Greedy multiset allocation. Each OCR word instance serves at most one ground-truth word.

    `priority` is the order in which ground-truth word indices claim OCR instances.
    Returns matched[i] for every ground-truth index i.
    """
    pool = Counter(ocr_words)
    matched = [False] * len(gt_words)
    for i in priority:
        w = gt_words[i]
        if pool[w] > 0:
            pool[w] -= 1
            matched[i] = True
    return matched


def entity_recall(gt_words: Sequence[str], tags: Sequence[str], ocr_words: Sequence[str]) -> dict:
    """Per-label entity-word recall and whole-entity exact recall, with both allocations.

    entity-first : entity words claim OCR instances before all other words  (optimistic)
    others-first : non-entity words claim first                             (conservative)
    The true value for ambiguous strings lies between the two.
    """
    if len(gt_words) != len(tags):
        raise ValueError("gt_words and tags must have the same length")
    spans = entity_spans(tags)
    ent_idx = {i for _, idxs in spans for i in idxs}
    other = [i for i in range(len(gt_words)) if i not in ent_idx]
    ent = sorted(ent_idx)
    m_first = allocate_matches(gt_words, ocr_words, ent + other)
    m_last = allocate_matches(gt_words, ocr_words, other + ent)
    out: dict[str, dict] = {}
    for label, idxs in spans:
        r = out.setdefault(label, {"entities": 0, "entity_words": 0,
                                   "words_matched_entity_first": 0, "words_matched_others_first": 0,
                                   "entities_exact_entity_first": 0, "entities_exact_others_first": 0})
        r["entities"] += 1
        r["entity_words"] += len(idxs)
        r["words_matched_entity_first"] += sum(m_first[i] for i in idxs)
        r["words_matched_others_first"] += sum(m_last[i] for i in idxs)
        r["entities_exact_entity_first"] += all(m_first[i] for i in idxs)
        r["entities_exact_others_first"] += all(m_last[i] for i in idxs)
    return out


def merge_entity_counts(items: Sequence[dict]) -> dict:
    """Sum per-document entity_recall() dicts and add the recall ratios."""
    tot: dict[str, dict] = {}
    for d in items:
        for label, r in d.items():
            t = tot.setdefault(label, {k: 0 for k in r})
            for k, v in r.items():
                t[k] += v
    for label, t in tot.items():
        w, e = t["entity_words"], t["entities"]
        t["entity_word_recall_entity_first"] = t["words_matched_entity_first"] / w if w else None
        t["entity_word_recall_others_first"] = t["words_matched_others_first"] / w if w else None
        t["entity_exact_recall_entity_first"] = t["entities_exact_entity_first"] / e if e else None
        t["entity_exact_recall_others_first"] = t["entities_exact_others_first"] / e if e else None
    return dict(sorted(tot.items()))


def overall_entity_recall(per_label: dict) -> dict:
    """All labels pooled."""
    keys = ["entities", "entity_words", "words_matched_entity_first", "words_matched_others_first",
            "entities_exact_entity_first", "entities_exact_others_first"]
    t = {k: sum(r[k] for r in per_label.values()) for k in keys}
    w, e = t["entity_words"], t["entities"]
    t["entity_word_recall_entity_first"] = t["words_matched_entity_first"] / w if w else None
    t["entity_word_recall_others_first"] = t["words_matched_others_first"] / w if w else None
    t["entity_exact_recall_entity_first"] = t["entities_exact_entity_first"] / e if e else None
    t["entity_exact_recall_others_first"] = t["entities_exact_others_first"] / e if e else None
    return t


# ----------------------------------------------------------------------------- per document
def document_metrics(gt_words: Sequence[str], tags: Sequence[str], ocr_lines: Sequence[str]) -> dict:
    """All metrics for one document. `gt_words` are in the stored (approximate reading) order."""
    ocr_words = words_from_lines(ocr_lines)
    gt = [normalize_text(w) for w in gt_words]
    bag = bag_metrics(gt, ocr_words)
    bag_cf = bag_metrics([w.casefold() for w in gt], [w.casefold() for w in ocr_words])

    ref_text, hyp_text = " ".join(gt), " ".join(ocr_words)
    c_err, c_n, c_rate = error_rate(ref_text, hyp_text)
    w_err, w_n, w_rate = error_rate(gt, ocr_words)
    sg, so = sorted(gt), sorted(ocr_words)
    sc_err, sc_n, sc_rate = error_rate(" ".join(sg), " ".join(so))
    sw_err, sw_n, sw_rate = error_rate(sg, so)
    return {
        **bag,
        "f1_casefold": bag_cf["f1"],
        "cer": c_rate, "cer_errors": c_err, "ref_chars": c_n,
        "wer": w_rate, "wer_errors": w_err, "ref_words": w_n,
        "cer_order_insensitive": sc_rate, "cer_oi_errors": sc_err,
        "wer_order_insensitive": sw_rate, "wer_oi_errors": sw_err,
        "entity": entity_recall(gt, tags, ocr_words),
    }


def aggregate(rows: Sequence[dict]) -> dict:
    """Micro (pooled counts) and macro (mean of documents) summaries of document_metrics() rows."""
    def micro_rate(err_key: str, len_key: str) -> float:
        n = sum(r[len_key] for r in rows)
        return sum(r[err_key] for r in rows) / n if n else 0.0

    def macro(key: str) -> dict:
        v = sorted(r[key] for r in rows)
        mid = len(v) // 2
        median = v[mid] if len(v) % 2 else (v[mid - 1] + v[mid]) / 2
        return {"mean": sum(v) / len(v), "median": median, "min": v[0], "max": v[-1]}

    matched = sum(r["matched_words"] for r in rows)
    n_gt, n_ocr = sum(r["gt_words"] for r in rows), sum(r["ocr_words"] for r in rows)
    rec = matched / n_gt if n_gt else 0.0
    prec = matched / n_ocr if n_ocr else 0.0
    return {
        "documents": len(rows),
        "micro": {
            "gt_words": n_gt, "ocr_words": n_ocr, "matched_words": matched,
            "exact_word_match_rate": rec, "precision": prec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "cer": micro_rate("cer_errors", "ref_chars"),
            "wer": micro_rate("wer_errors", "ref_words"),
            "cer_order_insensitive": micro_rate("cer_oi_errors", "ref_chars"),
            "wer_order_insensitive": micro_rate("wer_oi_errors", "ref_words"),
        },
        "macro": {k: macro(k) for k in ("exact_word_match_rate", "precision", "f1", "f1_casefold", "cer", "wer",
                                        "cer_order_insensitive", "wer_order_insensitive")},
    }
