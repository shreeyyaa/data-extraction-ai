"""BERT tokenizer compatibility audit for the prepared FATURA2 annotations.

Reads  : data/annotations/{train,val,test}.jsonl, labels.json   (never modified)
Writes : data/annotations/tokenizer_audit.json                  (git-ignored)
Needs  : `transformers` + `tokenizers` (no torch). Downloads only the tokenizer files of
         bert-base-uncased (no model weights).

Policy audited: first-sub-token-only supervision; every sub-token of a word with loss_mask == 0
gets -100; special tokens get -100. See docs/TOKENIZER_AUDIT_REPORT.md.

Run:  .venv\\Scripts\\python scripts\\audit_tokenizer.py
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loss_mask import IGNORE_INDEX, validate_loss_mask, word_labels_to_token_labels  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data" / "annotations"
MODEL = "bert-base-uncased"
MAX_LEN = 512


def load_tokenizer(local_only: bool = False):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=local_only)
    assert tok.is_fast, "a fast tokenizer is required for word_ids()"
    return tok


def encode_words(tok, words: list[str]):
    """Tokenize pre-split words without truncation (the same call the training code must use)."""
    return tok(words, is_split_into_words=True, truncation=False, add_special_tokens=True)


def align_document(tok, doc: dict, label2id: dict[str, int]) -> dict:
    """Encode one document and return sub-token ids/labels plus the word_ids."""
    validate_loss_mask(doc["tokens"], doc["ner_tags"], doc["loss_mask"])
    enc = encode_words(tok, doc["tokens"])
    word_label_ids = [label2id[t] for t in doc["ner_tags"]]
    labels = word_labels_to_token_labels(word_label_ids, doc["loss_mask"], enc.word_ids(), label_all_subtokens=False)
    return {"input_ids": enc["input_ids"], "word_ids": enc.word_ids(), "labels": labels}


def check_document(tok, doc: dict, label2id: dict[str, int], id2label: list[str]) -> tuple[dict, list[str]]:
    """Independent re-check of alignment for one document. Returns (info, problems)."""
    a = align_document(tok, doc, label2id)
    ids, wids, labels = a["input_ids"], a["word_ids"], a["labels"]
    words, tags, mask = doc["tokens"], doc["ner_tags"], doc["loss_mask"]
    pid = doc["id"]
    problems: list[str] = []

    if not (len(ids) == len(wids) == len(labels)):
        problems.append(f"{pid}: length mismatch ids/word_ids/labels")
    if ids[0] != tok.cls_token_id or ids[-1] != tok.sep_token_id or wids[0] is not None or wids[-1] is not None:
        problems.append(f"{pid}: [CLS]/[SEP] not at the ends")
    if sum(w is None for w in wids) != 2:
        problems.append(f"{pid}: unexpected number of special tokens")

    # word_ids: non-decreasing, never skips backwards
    real = [w for w in wids if w is not None]
    if real != sorted(real):
        problems.append(f"{pid}: word_ids not monotone")

    positions: dict[int, list[int]] = {}
    for p, w in enumerate(wids):
        if w is not None:
            positions.setdefault(w, []).append(p)

    # words that produced no sub-token at all
    no_piece = [i for i in range(len(words)) if i not in positions]
    lost_entity = [i for i in no_piece if tags[i] != "O"]
    if lost_entity:
        problems.append(f"{pid}: entity words with no sub-token: {lost_entity}")

    for w, pos in positions.items():
        sub_labels = [labels[p] for p in pos]
        if mask[w] == 0:
            if any(x != IGNORE_INDEX for x in sub_labels):  # every sub-token of a masked word -> -100
                problems.append(f"{pid}: masked word {w} {words[w]!r} has supervised sub-token")
        else:
            if sub_labels[0] != label2id[tags[w]]:  # first sub-token carries the word label
                problems.append(f"{pid}: word {w} first sub-token label {sub_labels[0]} != {label2id[tags[w]]}")
            if any(x != IGNORE_INDEX for x in sub_labels[1:]):  # first-sub-token-only policy
                problems.append(f"{pid}: word {w} has supervised non-first sub-token")
    # special tokens never supervised
    for p, w in enumerate(wids):
        if w is None and labels[p] != IGNORE_INDEX:
            problems.append(f"{pid}: special token at {p} is supervised")

    # reconstruct word-level tags from sub-token labels (unmasked words with sub-tokens)
    rec = {}
    for p, w in enumerate(wids):
        if w is not None and labels[p] != IGNORE_INDEX:
            rec[w] = id2label[labels[p]]
    expect = {w: tags[w] for w in positions if mask[w] == 1}
    if rec != expect:
        problems.append(f"{pid}: reconstructed word tags differ from original")

    unk_words = [w for w, pos in positions.items() if any(ids[p] == tok.unk_token_id for p in pos)]
    info = {
        "length": len(ids),
        "n_words": len(words),
        "n_words_no_subtoken": len(no_piece),
        "n_unk_words": len(unk_words),
        "n_masked_words": mask.count(0),
        "n_masked_subtokens": sum(1 for p, w in enumerate(wids) if w is not None and mask[w] == 0),
        "n_supervised": sum(1 for x in labels if x != IGNORE_INDEX),
        "unk_examples": [words[w] for w in unk_words[:3]],
        "no_piece_examples": [words[w] for w in no_piece[:3]],
    }
    return info, problems


def stats(lengths: list[int]) -> dict:
    return {
        "docs": len(lengths), "min": min(lengths), "max": max(lengths),
        "mean": round(statistics.mean(lengths), 1), "median": statistics.median(lengths),
        "p95": sorted(lengths)[int(0.95 * (len(lengths) - 1))],
        "over_512": sum(n > MAX_LEN for n in lengths),
    }


def main() -> None:
    labels = json.loads((ANN / "labels.json").read_text(encoding="utf-8"))
    label2id = {l: i for i, l in enumerate(labels)}
    tok = load_tokenizer()
    out: dict = {"model": MODEL, "max_len": MAX_LEN, "tokenizer_class": type(tok).__name__,
                 "vocab_size": tok.vocab_size, "do_lower_case": getattr(tok, "do_lower_case", None),
                 "splits": {}, "problems": [], "over_512_docs": []}
    all_problems: list[str] = []
    for split in ("train", "val", "test"):
        docs = [json.loads(l) for l in (ANN / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        infos = []
        for d in docs:
            info, probs = check_document(tok, d, label2id, labels)
            infos.append((d, info))
            all_problems += probs
            if info["length"] > MAX_LEN:
                out["over_512_docs"].append({"id": d["id"], "split": split, "template_id": d["template_id"],
                                             "length": info["length"], "n_words": info["n_words"]})
        lens = [i["length"] for _, i in infos]
        words = [i["n_words"] for _, i in infos]
        ratio = sum(lens) / sum(words)
        out["splits"][split] = {
            "subtoken_length_with_specials": stats(lens),
            "words_per_doc": {"min": min(words), "max": max(words), "mean": round(statistics.mean(words), 1)},
            "subtokens_per_word_mean": round(ratio, 3),
            "words_with_no_subtoken": sum(i["n_words_no_subtoken"] for _, i in infos),
            "words_with_unk": sum(i["n_unk_words"] for _, i in infos),
            "unk_examples": sorted({e for _, i in infos for e in i["unk_examples"]})[:10],
            "no_subtoken_examples": sorted({e for _, i in infos for e in i["no_piece_examples"]})[:10],
            "masked_words": sum(i["n_masked_words"] for _, i in infos),
            "masked_subtokens": sum(i["n_masked_subtokens"] for _, i in infos),
            "supervised_subtokens": sum(i["n_supervised"] for _, i in infos),
            "longest_docs": [{"id": d["id"], "template_id": d["template_id"], "length": i["length"]}
                             for d, i in sorted(infos, key=lambda x: -x[1]["length"])[:3]],
        }
    out["problems"] = all_problems
    out["all_passed"] = not all_problems
    (ANN / "tokenizer_audit.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "problems"}, indent=1, ensure_ascii=False))
    print("PROBLEMS:", len(all_problems))
    for p in all_problems[:20]:
        print("  ", p)
    sys.exit(1 if all_problems else 0)


if __name__ == "__main__":
    main()
