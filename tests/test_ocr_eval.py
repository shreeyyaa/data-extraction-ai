"""Tests for the PaddleOCR evaluation code in kaggle/ocr_eval (no PaddleOCR needed)."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle" / "ocr_eval"))

import ocr_evaluation as ev  # noqa: E402
import ocr_text_metrics as m  # noqa: E402
import run_paddleocr_eval as run  # noqa: E402
import stage_kaggle_zip as stage  # noqa: E402

TEST_JSONL = ROOT / "data" / "annotations" / "test.jsonl"
IMAGES = ROOT / "data" / "raw" / "invoices" / "fatura2_selected" / "images"
HAVE_DATA = TEST_JSONL.exists() and IMAGES.exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="git-ignored prepared data not present")


# ----------------------------------------------------------------- normalisation
def test_normalize_collapses_whitespace_and_applies_nfkc():
    assert m.normalize_text("  a \t b\n c  ") == "a b c"
    assert m.normalize_text("ＡＢＣ１２３") == "ABC123"  # full-width -> ASCII
    assert m.normalize_text(" x y") == "x y"  # NBSP / thin space are whitespace
    assert m.normalize_text("Total") == "Total" and m.normalize_text("Total", casefold=True) == "total"


def test_split_words_keeps_case_and_punctuation():
    assert m.split_words("Date: 02-Sep-1995,  USD") == ["Date:", "02-Sep-1995,", "USD"]
    assert m.split_words("   ") == []
    assert m.words_from_lines(["a b", "", "c"]) == ["a", "b", "c"]


# ----------------------------------------------------------------- edit distance / rates
def test_levenshtein_known_values():
    assert m.levenshtein("kitten", "sitting") == 3
    assert m.levenshtein("", "abc") == 3 and m.levenshtein("abc", "") == 3
    assert m.levenshtein(["a", "b"], ["a", "c", "b"]) == 1
    assert m.levenshtein("same", "same") == 0


def test_error_rate_edge_cases():
    assert m.error_rate("abcd", "abcd") == (0, 4, 0.0)
    assert m.error_rate("abcd", "") == (4, 4, 1.0)
    assert m.error_rate("", "") == (0, 0, 0.0)
    assert m.error_rate("", "xy") == (2, 0, 1.0)
    assert m.error_rate(["a", "b", "c"], ["a", "x", "c", "d"])[2] == pytest.approx(2 / 3)  # > 1 possible


# ----------------------------------------------------------------- multiset word matching
def test_bag_metrics_handles_duplicate_words():
    r = m.bag_metrics(["USD", "USD", "USD", "Total"], ["USD", "Total", "extra"])
    assert r["matched_words"] == 2  # one USD + Total, not 3 USD
    assert r["exact_word_match_rate"] == pytest.approx(2 / 4)
    assert r["precision"] == pytest.approx(2 / 3)
    r2 = m.bag_metrics(["a"], ["a", "a", "a"])
    assert r2["matched_words"] == 1 and r2["exact_word_match_rate"] == 1.0 and r2["precision"] == pytest.approx(1 / 3)


def test_bag_metrics_empty_sides():
    assert m.bag_metrics(["a"], [])["f1"] == 0.0
    assert m.bag_metrics([], ["a"])["exact_word_match_rate"] == 0.0


def test_unmatched_words_are_multiset_differences():
    miss, extra = m.unmatched_words(["a", "a", "b"], ["a", "c"])
    assert miss == {"a": 1, "b": 1} and extra == {"c": 1}


# ----------------------------------------------------------------- entities
def test_entity_spans_from_bio():
    tags = ["O", "B-VENDOR_NAME", "I-VENDOR_NAME", "O", "B-TOTAL_AMOUNT", "B-CURRENCY"]
    assert m.entity_spans(tags) == [("VENDOR_NAME", [1, 2]), ("TOTAL_AMOUNT", [4]), ("CURRENCY", [5])]


def test_entity_recall_two_allocations_bound_duplicate_strings():
    gt = ["Total", "10.00", "USD", "x", "USD"]
    tags = ["O", "B-TOTAL_AMOUNT", "B-CURRENCY", "O", "O"]
    one_usd = m.entity_recall(gt, tags, ["10.00", "USD", "Total", "x"])  # only ONE "USD" in the OCR
    c = one_usd["CURRENCY"]
    assert c["words_matched_entity_first"] == 1  # entity claims the single USD (optimistic)
    assert c["words_matched_others_first"] == 0  # the non-entity USD claimed it first (conservative)
    two_usd = m.entity_recall(gt, tags, ["10.00", "USD", "USD"])
    assert two_usd["CURRENCY"]["words_matched_others_first"] == 1
    assert two_usd["TOTAL_AMOUNT"]["entities_exact_entity_first"] == 1


def test_entity_exact_requires_every_word_of_a_multiword_entity():
    gt = ["Acme", "Corp", "x"]
    tags = ["B-VENDOR_NAME", "I-VENDOR_NAME", "O"]
    r = m.entity_recall(gt, tags, ["Acme", "x"])["VENDOR_NAME"]
    assert r["entity_words"] == 2 and r["words_matched_entity_first"] == 1
    assert r["entities_exact_entity_first"] == 0


def test_merge_and_overall_entity_counts():
    a = m.entity_recall(["1", "2"], ["B-SUBTOTAL", "B-TAX_AMOUNT"], ["1"])
    b = m.entity_recall(["1"], ["B-SUBTOTAL"], ["1"])
    per = m.merge_entity_counts([a, b])
    assert per["SUBTOTAL"]["entity_word_recall_entity_first"] == 1.0
    assert per["TAX_AMOUNT"]["entity_word_recall_entity_first"] == 0.0
    ov = m.overall_entity_recall(per)
    assert ov["entity_words"] == 3 and ov["entity_word_recall_entity_first"] == pytest.approx(2 / 3)


# ----------------------------------------------------------------- document metrics
def test_perfect_ocr_gives_perfect_scores():
    gt = ["Invoice", "5852-411", "Total", "10.00", "USD"]
    tags = ["O", "B-INVOICE_NUMBER", "O", "B-TOTAL_AMOUNT", "B-CURRENCY"]
    r = m.document_metrics(gt, tags, ["Invoice 5852-411", "Total 10.00 USD"])
    assert r["f1"] == 1.0 and r["cer"] == 0.0 and r["wer"] == 0.0
    assert r["cer_order_insensitive"] == 0.0 and r["wer_order_insensitive"] == 0.0
    assert all(v["entity_words"] == v["words_matched_entity_first"] for v in r["entity"].values())


def test_order_only_error_hurts_standard_but_not_order_insensitive_metrics():
    gt = ["a1", "b2", "c3", "d4"]
    r = m.document_metrics(gt, ["O"] * 4, ["d4 c3", "b2 a1"])
    assert r["f1"] == 1.0 and r["exact_word_match_rate"] == 1.0
    assert r["cer_order_insensitive"] == 0.0 and r["wer_order_insensitive"] == 0.0
    assert r["wer"] > 0 and r["cer"] > 0


def test_extra_ocr_words_lower_precision_not_recall():
    r = m.document_metrics(["a", "b"], ["O", "O"], ["a b table logo"])
    assert r["exact_word_match_rate"] == 1.0 and r["precision"] == 0.5


def test_one_character_error_costs_one_char_and_one_word():
    r = m.document_metrics(["10.00"], ["B-TOTAL_AMOUNT"], ["10.O0"])
    assert r["cer"] == pytest.approx(1 / 5) and r["wer"] == 1.0 and r["exact_word_match_rate"] == 0.0
    assert r["entity"]["TOTAL_AMOUNT"]["words_matched_entity_first"] == 0


def test_casefold_f1_is_more_lenient():
    r = m.document_metrics(["USD"], ["O"], ["usd"])
    assert r["f1"] == 0.0 and r["f1_casefold"] == 1.0


def test_aggregate_micro_and_macro():
    rows = [m.document_metrics(["a", "b"], ["O", "O"], ["a b"]), m.document_metrics(["c", "d"], ["O", "O"], ["c x"])]
    agg = m.aggregate(rows)
    assert agg["micro"]["matched_words"] == 3 and agg["micro"]["gt_words"] == 4
    assert agg["micro"]["exact_word_match_rate"] == 0.75
    assert agg["macro"]["exact_word_match_rate"]["mean"] == 0.75
    assert agg["macro"]["exact_word_match_rate"]["median"] == 0.75


# ----------------------------------------------------------------- evaluation I/O
def _gt(n=2, **over):
    docs = []
    for i in range(n):
        docs.append({"id": f"fatura2-test-{i:05d}", "split": "test", "template_id": f"test-0{i % 2}",
                     "tokens": ["Total", "10.00", "USD"], "ner_tags": ["O", "B-TOTAL_AMOUNT", "B-CURRENCY"], **over})
    return docs


def _write_ocr(d: Path, docs, lines_for):
    d.mkdir(parents=True, exist_ok=True)
    for doc in docs:
        lines = [{"text": t, "score": 0.9, "poly": None} for t in lines_for(doc)]
        (d / f"{doc['id']}.json").write_text(json.dumps({"id": doc["id"], "lines": lines}), encoding="utf-8")


def test_evaluate_writes_four_result_files_and_correct_numbers(tmp_path):
    docs = _gt(2)
    _write_ocr(tmp_path / "ocr", docs, lambda d: ["Total 10.00", "USD", "logo"])
    s = ev.evaluate(docs, tmp_path / "ocr", tmp_path / "out", meta={"x": 1})
    for f in ("per_document.csv", "summary.json", "entity_recall.json", "unmatched_words.json"):
        assert (tmp_path / "out" / f).exists()
    p = s["primary_bag_of_words_and_order_insensitive"]
    assert p["exact_word_match_rate_micro"] == 1.0 and p["precision_micro"] == pytest.approx(3 / 4)
    assert p["entity_word_recall_entity_first"] == 1.0
    assert s["run_metadata"] == {"x": 1} and len(s["limitations"]) >= 5
    csv_lines = (tmp_path / "out" / "per_document.csv").read_text().splitlines()
    assert len(csv_lines) == 3 and csv_lines[0].startswith("id,template_id")
    unmatched = json.loads((tmp_path / "out" / "unmatched_words.json").read_text())
    assert ["logo", 2] in unmatched["ocr_words_without_ground_truth_partner"]


def test_evaluate_fails_loudly_when_an_ocr_output_is_missing(tmp_path):
    docs = _gt(2)
    _write_ocr(tmp_path / "ocr", docs[:1], lambda d: d["tokens"])
    with pytest.raises(FileNotFoundError, match="1 OCR output"):
        ev.evaluate(docs, tmp_path / "ocr", tmp_path / "out")


def test_evaluate_refuses_to_write_into_inputs(tmp_path):
    data = tmp_path / "data"
    (data / "images").mkdir(parents=True)
    (data / "test.jsonl").write_text("{}\n")
    docs = _gt(1)
    _write_ocr(tmp_path / "ocr", docs, lambda d: d["tokens"])
    for bad in (data, data / "images", data / "results"):
        with pytest.raises(ValueError, match="refusing|choose a separate"):
            ev.evaluate(docs, tmp_path / "ocr", bad, protected=(data / "test.jsonl", data / "images"))
    assert (data / "test.jsonl").read_text() == "{}\n"
    assert not (data / "per_document.csv").exists()


def test_load_ground_truth_validation(tmp_path):
    def write(docs):
        p = tmp_path / "t.jsonl"
        p.write_text("".join(json.dumps(d) + "\n" for d in docs), encoding="utf-8")
        return p

    assert len(ev.load_ground_truth(write(_gt(3)), expected=3)) == 3
    with pytest.raises(ValueError, match="expected 45"):
        ev.load_ground_truth(write(_gt(3)))
    with pytest.raises(ValueError, match="not official test"):
        ev.load_ground_truth(write(_gt(2, split="val")), expected=2)
    with pytest.raises(ValueError, match="not official test"):
        ev.load_ground_truth(write(_gt(2, template_id="train-01")), expected=2)
    dup = _gt(2)
    dup[1]["id"] = dup[0]["id"]
    with pytest.raises(ValueError, match="duplicate"):
        ev.load_ground_truth(write(dup), expected=2)


# ----------------------------------------------------------------- PaddleOCR result parsing / environment
class _NpLike(list):
    def tolist(self):
        return list(self)


def test_extract_lines_from_dict_like_result():
    res = {"rec_texts": ["Total", "10.00"], "rec_scores": _NpLike([0.99, 0.5]),
           "rec_polys": [[[0, 0], [1, 0], [1, 1], [0, 1]]] * 2}
    lines = run.extract_lines(res)
    assert [l["text"] for l in lines] == ["Total", "10.00"] and lines[1]["score"] == 0.5
    assert lines[0]["poly"][0] == [0.0, 0.0]


def test_extract_lines_from_result_with_json_payload():
    class R(dict):
        json = {"res": {"rec_texts": ["a"], "rec_scores": [0.1], "rec_polys": [[[0, 0]] * 4]}}

    assert run.extract_lines(R())[0]["text"] == "a"


def test_extract_lines_handles_empty_and_rejects_ragged():
    assert run.extract_lines({"rec_texts": []}) == []
    with pytest.raises(ValueError):
        run.extract_lines({"rec_texts": ["a", "b"], "rec_scores": [0.1]})
    with pytest.raises(KeyError):
        run.extract_lines({"other": 1})


def test_choose_cuda_tag_and_install_commands():
    assert run.choose_cuda_tag("535.104.05") == "cu126"
    assert run.choose_cuda_tag("525.60") == "cu126"
    assert run.choose_cuda_tag("470.82") == "cu118"
    for bad in (None, "", "abc", "440.1"):
        with pytest.raises(RuntimeError):
            run.choose_cuda_tag(bad)
    cmds = run.install_commands("cu126")
    joined = [" ".join(c) for c in cmds]
    assert f"paddlepaddle-gpu=={run.PADDLEPADDLE_GPU}" in joined[0] and "packages/stable/cu126/" in joined[0]
    assert f"paddleocr=={run.PADDLEOCR}" in joined[1]
    assert run.PADDLEPADDLE_GPU == "3.3.1" and run.PADDLEOCR == "3.8.0" and run.DEFAULT_OCR_VERSION == "PP-OCRv5"


# ----------------------------------------------------------------- real data: staging zip + oracle OCR
def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@needs_data
def test_stage_zip_contains_exact_copies_and_leaves_originals_untouched(tmp_path):
    originals = {p: _sha(p) for p in [TEST_JSONL, *sorted(IMAGES.glob("fatura2-test-*.jpg"))]}
    info = stage.build_zip(TEST_JSONL, IMAGES, tmp_path / "x" / "z.zip")
    assert info["documents"] == 45 and info["files"] == 45 + 1 + 1 + len(stage.CODE_FILES)
    with zipfile.ZipFile(tmp_path / "x" / "z.zip") as z:
        names = set(z.namelist())
        assert z.read("data/test.jsonl") == TEST_JSONL.read_bytes()
        manifest = json.loads(z.read("data/manifest.json"))
        assert len([n for n in names if n.startswith("data/images/")]) == 45
        for doc_id, h in manifest["images"].items():
            assert hashlib.sha256(z.read(f"data/images/{doc_id}.jpg")).hexdigest() == h
        assert {"code/ocr_text_metrics.py", "code/ocr_evaluation.py", "code/run_paddleocr_eval.py"} <= names
    # deterministic bytes
    info2 = stage.build_zip(TEST_JSONL, IMAGES, tmp_path / "y" / "z.zip")
    assert info2["zip_sha256"] == info["zip_sha256"]
    assert {p: _sha(p) for p in originals} == originals


@needs_data
def test_stage_zip_refuses_to_write_inside_source_folders(tmp_path):
    for bad in (TEST_JSONL.parent / "evil.zip", IMAGES / "evil.zip"):
        with pytest.raises(ValueError, match="refusing"):
            stage.build_zip(TEST_JSONL, IMAGES, bad)
        assert not bad.exists()


@needs_data
def test_oracle_ocr_on_real_test_split_scores_perfectly_and_noise_lowers_scores(tmp_path):
    docs = ev.load_ground_truth(TEST_JSONL)
    assert len(docs) == 45
    before = _sha(TEST_JSONL)
    _write_ocr(tmp_path / "oracle", docs, lambda d: [" ".join(d["tokens"])])
    s = ev.evaluate(docs, tmp_path / "oracle", tmp_path / "o1")
    p = s["primary_bag_of_words_and_order_insensitive"]
    assert p["f1_micro"] == 1.0 and p["cer_order_insensitive_micro"] == 0.0
    assert p["entity_word_recall_entity_first"] == 1.0 and p["entity_word_recall_others_first"] == 1.0
    assert set(json.loads((tmp_path / "o1" / "entity_recall.json").read_text())["per_label"]) == {
        "CURRENCY", "DUE_DATE", "INVOICE_DATE", "INVOICE_NUMBER", "SUBTOTAL", "TAX_AMOUNT", "TOTAL_AMOUNT", "VENDOR_NAME"}
    # corrupt every digit '0' -> 'O' in the OCR text: scores must drop, entity recall must drop
    _write_ocr(tmp_path / "noisy", docs, lambda d: [" ".join(d["tokens"]).replace("0", "O")])
    n = ev.evaluate(docs, tmp_path / "noisy", tmp_path / "o2")["primary_bag_of_words_and_order_insensitive"]
    assert n["f1_micro"] < 1.0 and n["entity_word_recall_entity_first"] < 1.0 and n["cer_order_insensitive_micro"] > 0
    assert _sha(TEST_JSONL) == before
