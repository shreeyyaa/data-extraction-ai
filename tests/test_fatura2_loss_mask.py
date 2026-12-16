"""Tests for the FATURA2 loss-mask preparation (dataset tooling, not application code)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from loss_mask import (  # noqa: E402
    IGNORE_INDEX,
    unmasked_word_indices,
    validate_loss_mask,
    word_labels_to_token_labels,
)

ANN = ROOT / "data" / "annotations"
FLAG = "amount_due_unlabeled_in_source"


# ----------------------------------------------------------------- reference mask application
def test_masked_word_subtokens_all_ignored_first_only():
    # words: 0=A (2 subtokens) 1=B masked (2 subtokens) 2=C
    word_ids = [None, 0, 0, 1, 1, 2, None]
    labels = word_labels_to_token_labels([1, 0, 2], [1, 0, 1], word_ids)
    assert labels == [IGNORE_INDEX, 1, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 2, IGNORE_INDEX]


def test_masked_word_ignored_even_when_labelling_all_subtokens():
    word_ids = [None, 0, 0, 1, 1, 2, None]
    labels = word_labels_to_token_labels([1, 0, 2], [1, 0, 1], word_ids, label_all_subtokens=True)
    assert labels == [IGNORE_INDEX, 1, 1, IGNORE_INDEX, IGNORE_INDEX, 2, IGNORE_INDEX]


def test_all_ones_mask_is_a_noop():
    word_ids = [None, 0, 1, 1, None]
    assert word_labels_to_token_labels([3, 4], [1, 1], word_ids) == [IGNORE_INDEX, 3, 4, IGNORE_INDEX, IGNORE_INDEX]


def test_validate_rejects_bad_masks():
    validate_loss_mask(["a", "b"], ["O", "B-TOTAL_AMOUNT"], [0, 1])
    with pytest.raises(ValueError):
        validate_loss_mask(["a"], ["O", "O"], [1])  # length mismatch
    with pytest.raises(ValueError):
        validate_loss_mask(["a"], ["O"], [2])  # not 0/1
    with pytest.raises(ValueError):
        validate_loss_mask(["a"], ["B-TOTAL_AMOUNT"], [0])  # hides a real entity


@pytest.mark.parametrize("bad", [True, False, 1.0, 0.0, None, "1", 2])
def test_validate_rejects_non_integer_mask_values(bad):
    with pytest.raises(ValueError):
        validate_loss_mask(["a", "b"], ["O", "O"], [1, bad])


def test_unmasked_word_indices():
    assert unmasked_word_indices([1, 0, 0, 1]) == [0, 3]


# ----------------------------------------------------------------- converter behaviour
def _doc(extra):
    """Minimal synthetic FATURA2 row: seller, invoice no, SUB_TOTAL line, due line (tag 13)."""
    pytest.importorskip("pyarrow")
    from prepare_fatura2 import T_INVNO, T_OTHER

    toks = ["INVOICE", "#", "77"] + extra
    # dummy distinct boxes, one per field block, increasing y
    boxes = [[0, 0, 5, 5]] * 3 + [[0, 20 + 20 * i, 5, 30 + 20 * i] for i in range(len(extra))]
    tags = [T_INVNO] * 3 + [T_OTHER] * len(extra)
    return toks, tags, boxes


def test_converter_masks_unlabeled_amount_due_and_its_currency():
    pytest.importorskip("pyarrow")
    from prepare_fatura2 import convert

    toks, tags, boxes = _doc(["BALANCE_DUE", "130.42", "USD", "SUB_TOTAL", "125.08", "USD"])
    r = convert(toks, tags, boxes)
    assert FLAG in r["quality_flags"]
    mask = dict(zip(range(len(r["tokens"])), r["loss_mask"]))
    zero = [r["tokens"][i] for i, m in mask.items() if m == 0]
    assert zero == ["130.42", "USD"]
    # the key word is not masked, tags are untouched ("O"), and the real entities keep loss
    i_key = r["tokens"].index("BALANCE_DUE")
    assert r["loss_mask"][i_key] == 1 and r["ner_tags"][i_key] == "O"
    assert r["ner_tags"][r["tokens"].index("130.42")] == "O"
    assert r["ner_tags"][r["tokens"].index("125.08")] == "B-SUBTOTAL"
    assert r["loss_mask"][r["tokens"].index("125.08")] == 1
    validate_loss_mask(r["tokens"], r["ner_tags"], r["loss_mask"])


def test_converter_without_amount_due_has_full_mask():
    pytest.importorskip("pyarrow")
    from prepare_fatura2 import convert

    toks, tags, boxes = _doc(["SUB_TOTAL", "125.08", "USD"])
    r = convert(toks, tags, boxes)
    assert r["quality_flags"] == [] and set(r["loss_mask"]) == {1}


def test_converter_duplicate_due_line_is_not_masked():
    """When a labeled total exists, the due line is a duplicate: schema keeps it 'O', no ambiguity."""
    pytest.importorskip("pyarrow")
    from prepare_fatura2 import T_OTHER, T_TOTAL, convert

    toks = ["TOTAL", "130.42", "USD", "BALANCE_DUE", "130.42", "USD"]
    tags = [T_TOTAL] * 3 + [T_OTHER] * 3
    boxes = [[0, 0, 5, 5]] * 3 + [[0, 40, 5, 50]] * 3
    r = convert(toks, tags, boxes)
    assert "amount_due_duplicates_total" in r["quality_flags"]
    assert set(r["loss_mask"]) == {1}


# ----------------------------------------------------------------- generated data
@pytest.fixture(scope="module")
def docs():
    if not (ANN / "train.jsonl").exists():
        pytest.skip("prepared FATURA2 annotations not present (data is git-ignored)")
    out = {}
    for name in ("train", "val", "test"):
        out[name] = [json.loads(line) for line in (ANN / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
    return out


def test_data_every_doc_has_aligned_valid_mask(docs):
    for split, rows in docs.items():
        for d in rows:
            validate_loss_mask(d["tokens"], d["ner_tags"], d["loss_mask"])


def test_data_masked_docs_are_exactly_the_flagged_ones(docs):
    allrows = [d for rows in docs.values() for d in rows]
    flagged = {d["id"] for d in allrows if FLAG in d["quality_flags"]}
    masked = {d["id"] for d in allrows if 0 in d["loss_mask"]}
    assert len(flagged) == 12 and masked == flagged
    assert all(d["split"] == "train" for d in allrows if d["id"] in flagged)
    assert {d["template_id"] for d in allrows if d["id"] in flagged} == {"train-24", "train-25"}


def test_data_masked_tokens_are_the_due_amount_and_currency(docs):
    for d in docs["train"]:
        if FLAG not in d["quality_flags"]:
            continue
        idx = [i for i, m in enumerate(d["loss_mask"]) if m == 0]
        toks = [d["tokens"][i] for i in idx]
        assert len(idx) in (1, 2) and toks[0].replace(",", "").replace(".", "").isdigit()
        assert all(d["ner_tags"][i] == "O" for i in idx)
        # the key word precedes the amount and stays unmasked
        assert d["tokens"][idx[0] - 1] in {"DUE_AMOUNT", "AMOUNT_DUE", "BALANCE_DUE"}
        assert d["loss_mask"][idx[0] - 1] == 1
        assert not any(t.endswith("TOTAL_AMOUNT") for t in d["ner_tags"])


def test_data_split_counts_unchanged(docs):
    assert {k: len(v) for k, v in docs.items()} == {"train": 210, "val": 45, "test": 45}
