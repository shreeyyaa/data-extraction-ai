"""Regression tests: the FATURA2 validator must flag every corrupted loss_mask with a clear error.

Each case copies data/annotations/ into pytest's tmp_path, corrupts the copy, and runs
scripts/validate_fatura2.py against it (ANN is redirected). The real dataset is never written;
a final test proves it by hashing the files. Skipped when the (git-ignored) data is absent.
"""

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "annotations"
PARQUET = ROOT / "data" / "raw" / "invoices" / "fatura2" / "data"
FLAG = "amount_due_unlabeled_in_source"
MATCH = "loss_mask_matches_flagged_amount_due"
ONLY12 = "loss_mask_only_in_12_train_docs"
REQUIRED = "required_fields_present"

pytestmark = pytest.mark.skipif(
    not (SRC / "train.jsonl").exists() or not PARQUET.exists(),
    reason="prepared FATURA2 data is git-ignored and not present",
)


def _hashes() -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SRC.iterdir()) if p.is_file()}


def _load(d: Path, split: str) -> list[dict]:
    return [json.loads(x) for x in (d / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]


def _save(d: Path, split: str, rows: list[dict]) -> None:
    (d / f"{split}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")


def _validate(d: Path):
    """Run the real validator on directory d; return (failed check names, details dict)."""
    spec = importlib.util.spec_from_file_location("validate_fatura2_under_test", ROOT / "scripts" / "validate_fatura2.py")
    vf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vf)
    vf.ANN = d
    try:
        vf.main()  # any exception other than the final sys.exit means a crash, i.e. an unclear error
    except SystemExit as e:
        assert e.code == (1 if vf.failures else 0)
    failed = {n: c.get("detail") for n, c in vf.checks.items() if not c["pass"]}
    return failed, vf


@pytest.fixture()
def work(tmp_path):
    d = tmp_path / "annotations"
    d.mkdir()
    for p in SRC.iterdir():
        if p.is_file():
            shutil.copy(p, d / p.name)
    return d


def _first(rows, pred):
    return next(r for r in rows if pred(r))


def test_baseline_copy_passes(work):
    failed, vf = _validate(work)
    assert failed == {} and vf.failures == []


def test_missing_loss_mask_is_reported_by_name(work):
    rows = _load(work, "train")
    victim = rows[0]["id"]
    del rows[0]["loss_mask"]
    _save(work, "train", rows)
    failed, _ = _validate(work)
    assert REQUIRED in failed and f"{victim}: missing loss_mask" in failed[REQUIRED]
    assert f"{victim}: loss_mask missing" in failed[MATCH]


def test_masked_token_changed_to_one_is_reported(work):
    rows = _load(work, "train")
    d = _first(rows, lambda r: FLAG in r["quality_flags"])
    amount = d["loss_mask"].index(0)
    d["loss_mask"][amount] = 1  # amount unmasked, its currency stays masked
    _save(work, "train", rows)
    failed, _ = _validate(work)
    assert f"{d['id']}: masked [{amount + 1}] != [{amount}, {amount + 1}]" in failed[MATCH]
    assert ONLY12 not in failed  # still 12 documents contain a 0, so only the exact-position check fires


def test_unmasked_token_changed_to_zero_is_reported(work):
    rows = _load(work, "train")
    d = _first(rows, lambda r: FLAG not in r["quality_flags"])
    i = d["ner_tags"].index("O")
    d["loss_mask"][i] = 0
    _save(work, "train", rows)
    failed, _ = _validate(work)
    assert f"{d['id']}: masked [{i}] != []" in failed[MATCH]
    assert failed[ONLY12] == {"docs": 13, "tokens": 25}


@pytest.mark.parametrize("split", ["val", "test"])
def test_mask_added_to_val_or_test_document_is_reported(work, split):
    rows = _load(work, split)
    d = rows[3]
    i = d["ner_tags"].index("O")
    d["loss_mask"][i] = 0
    _save(work, split, rows)
    failed, _ = _validate(work)
    assert f"{d['id']}: masked [{i}] != []" in failed[MATCH]
    assert failed[ONLY12] == {"docs": 13, "tokens": 25}


def test_mask_over_entity_tag_is_reported(work):
    rows = _load(work, "val")
    d = rows[2]
    i = next(k for k, t in enumerate(d["ner_tags"]) if t != "O")
    d["loss_mask"][i] = 0
    _save(work, "val", rows)
    failed, _ = _validate(work)
    assert f"{d['id']}: masked token has entity tag" in failed[MATCH]
    assert ONLY12 in failed


def test_wrong_mask_length_is_reported(work):
    rows = _load(work, "val")
    d = rows[1]
    d["loss_mask"] = d["loss_mask"][:-1]
    _save(work, "val", rows)
    failed, _ = _validate(work)
    assert f"{d['id']}: malformed mask" in failed[MATCH]


@pytest.mark.parametrize("bad", [2, -1, True, False, 1.0, None, "1"])
def test_invalid_mask_value_is_reported(work, bad):
    rows = _load(work, "train")
    d = rows[5]
    d["loss_mask"][0] = bad
    _save(work, "train", rows)
    failed, _ = _validate(work)
    # JSON true/false must be rejected even though bool is an int subclass in Python
    assert f"{d['id']}: malformed mask" in failed[MATCH]


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_integer_zero_and_one_are_accepted(work, split):
    """Plain ints 0/1 must still pass: rewrite every mask through JSON and re-validate."""
    rows = _load(work, split)
    assert all(type(x) is int for r in rows for x in r["loss_mask"])
    _save(work, split, rows)
    failed, vf = _validate(work)
    assert failed == {} and vf.failures == []


def test_real_dataset_untouched_by_these_tests():
    before = _hashes()
    # (the cases above ran earlier in this module; run one more corrupted copy and re-hash)
    import tempfile

    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "a"
        d.mkdir()
        for p in SRC.iterdir():
            if p.is_file():
                shutil.copy(p, d / p.name)
        rows = _load(d, "train")
        rows[0]["loss_mask"] = []
        _save(d, "train", rows)
        failed, _ = _validate(d)
        assert MATCH in failed
    assert _hashes() == before
