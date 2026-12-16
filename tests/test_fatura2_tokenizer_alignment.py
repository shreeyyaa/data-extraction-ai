"""BERT (bert-base-uncased) word -> sub-token alignment and loss-mask propagation tests.

Needs `transformers` and the cached bert-base-uncased tokenizer files (no torch, no weights).
Tests skip when either is unavailable. Real-data tests also skip when the git-ignored
annotations are absent. Nothing here writes to data/.
"""

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_tokenizer as at  # noqa: E402
from loss_mask import IGNORE_INDEX  # noqa: E402

ANN = ROOT / "data" / "annotations"
FLAG = "amount_due_unlabeled_in_source"
LABELS = ["O", "B-INVOICE_NUMBER", "I-INVOICE_NUMBER", "B-TOTAL_AMOUNT", "B-CURRENCY"]
L2I = {l: i for i, l in enumerate(LABELS)}


@pytest.fixture(scope="module")
def tok():
    try:
        return at.load_tokenizer(local_only=True)
    except Exception as e:  # tokenizer files not cached
        pytest.skip(f"bert-base-uncased tokenizer not available offline: {type(e).__name__}")


def _doc(words, tags, mask, pid="synthetic"):
    return {"id": pid, "tokens": words, "ner_tags": tags, "loss_mask": mask}


# ----------------------------------------------------------------- synthetic documents
def test_tokenizer_is_the_expected_fast_bert(tok):
    assert tok.is_fast and tok.vocab_size == 30522 and tok.do_lower_case


def test_first_subtoken_only_supervision(tok):
    words = ["Invoice", "8Y9M4d-394", "Total", "130.42"]
    tags = ["O", "B-INVOICE_NUMBER", "O", "B-TOTAL_AMOUNT"]
    a = at.align_document(tok, _doc(words, tags, [1, 1, 1, 1]), L2I)
    wids, labels = a["word_ids"], a["labels"]
    assert list(wids).count(1) > 1  # the invoice number really splits into several sub-tokens
    for w in range(len(words)):
        pos = [p for p, x in enumerate(wids) if x == w]
        assert labels[pos[0]] == L2I[tags[w]]
        assert all(labels[p] == IGNORE_INDEX for p in pos[1:])
    assert labels[0] == IGNORE_INDEX and labels[-1] == IGNORE_INDEX  # [CLS] / [SEP]


def test_every_subtoken_of_a_masked_word_is_ignored(tok):
    words = ["BALANCE_DUE", "130.42", "USD"]
    tags = ["O", "O", "O"]
    a = at.align_document(tok, _doc(words, tags, [1, 0, 0]), L2I)
    wids, labels = a["word_ids"], a["labels"]
    masked_pos = [p for p, w in enumerate(wids) if w in (1, 2)]
    assert len([p for p, w in enumerate(wids) if w == 1]) > 1  # "130.42" really is multi sub-token
    assert masked_pos and all(labels[p] == IGNORE_INDEX for p in masked_pos)
    # the unmasked key word keeps its supervised first sub-token
    first_key = next(p for p, w in enumerate(wids) if w == 0)
    assert labels[first_key] == L2I["O"]


def test_unmasked_o_words_are_supervised_on_first_subtoken(tok):
    a = at.align_document(tok, _doc(["Hello", "world"], ["O", "O"], [1, 1]), L2I)
    assert [x for x in a["labels"] if x != IGNORE_INDEX] == [L2I["O"], L2I["O"]]


def test_check_document_accepts_correct_alignment(tok):
    doc = _doc(["Invoice", "8Y9M4d-394", "BALANCE_DUE", "130.42"],
               ["O", "B-INVOICE_NUMBER", "O", "O"], [1, 1, 1, 0])
    info, problems = at.check_document(tok, doc, L2I, LABELS)
    assert problems == [] and info["n_masked_words"] == 1 and info["n_masked_subtokens"] > 1


def test_check_document_detects_buggy_propagation(tok, monkeypatch):
    """If masking were ignored (or all sub-tokens supervised), the audit must say so."""
    real = at.word_labels_to_token_labels

    def ignore_mask(word_label_ids, loss_mask, word_ids, label_all_subtokens=False):
        return real(word_label_ids, [1] * len(loss_mask), word_ids, label_all_subtokens)

    doc = _doc(["BALANCE_DUE", "130.42", "USD"], ["O", "O", "O"], [1, 0, 0])
    monkeypatch.setattr(at, "word_labels_to_token_labels", ignore_mask)
    _, problems = at.check_document(tok, doc, L2I, LABELS)
    assert any("masked word 1 '130.42' has supervised sub-token" in p for p in problems)

    def label_all(word_label_ids, loss_mask, word_ids, label_all_subtokens=False):
        return real(word_label_ids, loss_mask, word_ids, True)

    monkeypatch.setattr(at, "word_labels_to_token_labels", label_all)
    _, problems = at.check_document(tok, _doc(["8Y9M4d-394"], ["B-INVOICE_NUMBER"], [1]), L2I, LABELS)
    assert any("supervised non-first sub-token" in p for p in problems)


def test_no_truncation_and_length_includes_specials(tok):
    words = ["word"] * 600
    enc = at.encode_words(tok, words)
    assert len(enc["input_ids"]) == 602  # 600 + [CLS] + [SEP]; nothing cut at 512


# ----------------------------------------------------------------- real annotations
@pytest.fixture(scope="module")
def real():
    if not (ANN / "train.jsonl").exists():
        pytest.skip("prepared FATURA2 annotations not present (git-ignored)")
    labels = json.loads((ANN / "labels.json").read_text(encoding="utf-8"))
    docs = {s: [json.loads(x) for x in (ANN / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()]
            for s in ("train", "val", "test")}
    return labels, docs


def test_all_300_documents_align_and_propagate_mask(tok, real):
    labels, docs = real
    l2i = {l: i for i, l in enumerate(labels)}
    n, problems = 0, []
    for split_docs in docs.values():
        for d in split_docs:
            _, p = at.check_document(tok, d, l2i, labels)
            problems += p
            n += 1
    assert n == 300 and problems == []


def test_no_document_needs_chunking_and_stats_are_sane(tok, real):
    labels, docs = real
    l2i = {l: i for i, l in enumerate(labels)}
    for split, split_docs in docs.items():
        lens = [at.check_document(tok, d, l2i, labels)[0]["length"] for d in split_docs]
        s = at.stats(lens)
        assert s["docs"] == len(split_docs) and s["over_512"] == 0 and s["max"] <= 512
        assert s["min"] <= s["median"] <= s["max"]


def test_no_word_is_lost_or_unknown(tok, real):
    labels, docs = real
    l2i = {l: i for i, l in enumerate(labels)}
    for split_docs in docs.values():
        for d in split_docs:
            info, _ = at.check_document(tok, d, l2i, labels)
            assert info["n_words_no_subtoken"] == 0 and info["n_unk_words"] == 0


def test_real_masked_words_get_ignore_on_every_subtoken(tok, real):
    labels, docs = real
    l2i = {l: i for i, l in enumerate(labels)}
    flagged = [d for d in docs["train"] if FLAG in d["quality_flags"]]
    assert len(flagged) == 12
    total_masked_pos = 0
    for d in flagged:
        a = at.align_document(tok, d, l2i)
        masked_words = {i for i, m in enumerate(d["loss_mask"]) if m == 0}
        pos = [p for p, w in enumerate(a["word_ids"]) if w in masked_words]
        assert len(masked_words) in (1, 2) and pos
        assert all(a["labels"][p] == IGNORE_INDEX for p in pos)
        total_masked_pos += len(pos)
    assert total_masked_pos == 60  # 24 masked words -> 60 sub-tokens (matches the audit report)
    # documents without a mask never lose supervision on their first sub-tokens
    for d in docs["val"][:5]:
        a = at.align_document(tok, d, l2i)
        firsts = {w for w in set(x for x in a["word_ids"] if x is not None)}
        assert sum(x != IGNORE_INDEX for x in a["labels"]) == len(firsts) == len(d["tokens"])
