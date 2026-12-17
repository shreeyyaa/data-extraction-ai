"""Model ZIP download: local archives only, no network."""
import hashlib
import io
import zipfile
from pathlib import Path

import pytest

from data_extraction_ai.config import Settings
from data_extraction_ai.models import fetch
from data_extraction_ai.models.fetch import REQUIRED_MODEL_FILES, ModelDownloadError, ensure_model_files

CONTENT = {name: f"content of {name}".encode() for name in REQUIRED_MODEL_FILES}


def make_zip(path: Path, files=None, prefix="") -> str:
    files = CONTENT if files is None else files
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(prefix + name, data)
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def model_dir(tmp_path):
    return tmp_path / "models" / "m"


def url(path: Path) -> str:
    return path.resolve().as_uri()


def test_downloads_verifies_and_validates_all_six(tmp_path, model_dir):
    z = tmp_path / "model.zip"
    digest = make_zip(z)
    assert ensure_model_files(model_dir, url(z), digest) is True
    assert fetch.missing_model_files(model_dir) == []
    assert (model_dir / "model.safetensors").read_bytes() == CONTENT["model.safetensors"]
    assert [p.name for p in model_dir.parent.iterdir()] == ["m"]  # temp folder cleaned up


def test_zip_with_one_top_level_folder_and_extra_files(tmp_path, model_dir):
    z = tmp_path / "model.zip"
    digest = make_zip(z, {**CONTENT, "README.txt": b"x", "other/dir/ignored.bin": b"y"}, prefix="deai_layoutlmv3/")
    assert ensure_model_files(model_dir, url(z), digest)
    assert sorted(p.name for p in model_dir.iterdir()) == sorted(REQUIRED_MODEL_FILES)


def test_nothing_happens_when_files_are_present(model_dir, monkeypatch):
    model_dir.mkdir(parents=True)
    for name, data in CONTENT.items():
        (model_dir / name).write_bytes(data)
    monkeypatch.setattr(fetch, "_download", lambda *a: pytest.fail("must not download"))
    assert ensure_model_files(model_dir, "https://example.invalid/m.zip", "0" * 64) is False


def test_wrong_hash_is_rejected_before_extraction(tmp_path, model_dir, monkeypatch):
    z = tmp_path / "model.zip"
    make_zip(z)
    monkeypatch.setattr(fetch, "_unpack", lambda *a: pytest.fail("must not extract"))
    with pytest.raises(ModelDownloadError, match="SHA-256 mismatch"):
        ensure_model_files(model_dir, url(z), "a" * 64)
    assert fetch.missing_model_files(model_dir) == list(REQUIRED_MODEL_FILES)


@pytest.mark.parametrize("sha", [None, "", "abc", "g" * 64])
def test_sha256_is_required_and_must_be_hex(tmp_path, model_dir, sha):
    z = tmp_path / "model.zip"
    make_zip(z)
    with pytest.raises(ModelDownloadError, match="DEAI_MODEL_SHA256"):
        ensure_model_files(model_dir, url(z), sha)


def test_uppercase_hash_is_accepted(tmp_path, model_dir):
    z = tmp_path / "model.zip"
    assert ensure_model_files(model_dir, url(z), make_zip(z).upper()) is True


def test_zip_missing_a_required_file_leaves_the_directory_untouched(tmp_path, model_dir):
    z = tmp_path / "model.zip"
    digest = make_zip(z, {k: v for k, v in CONTENT.items() if k != "tokenizer.json"})
    with pytest.raises(ModelDownloadError, match="tokenizer.json"):
        ensure_model_files(model_dir, url(z), digest)
    assert not any(model_dir.iterdir())


def test_not_a_zip(tmp_path, model_dir):
    z = tmp_path / "model.zip"
    z.write_bytes(b"not a zip")
    with pytest.raises(ModelDownloadError, match="not a valid ZIP"):
        ensure_model_files(model_dir, url(z), hashlib.sha256(b"not a zip").hexdigest())


def test_path_traversal_entries_cannot_escape(tmp_path, model_dir):
    z = tmp_path / "model.zip"
    digest = make_zip(z, {**CONTENT, "../evil.json": b"x", "a/../../config.json": b"x"})
    ensure_model_files(model_dir, url(z), digest)
    assert not (tmp_path / "evil.json").exists() and not (model_dir.parent.parent / "config.json").exists()
    assert (model_dir / "config.json").read_bytes() == CONTENT["config.json"]


def test_existing_files_are_kept_and_only_missing_ones_filled(tmp_path, model_dir):
    model_dir.mkdir(parents=True)
    (model_dir / "deai_preprocessing.json").write_text('{"local": true}')
    (model_dir / "model.safetensors").write_bytes(b"")  # an empty file counts as missing
    z = tmp_path / "model.zip"
    ensure_model_files(model_dir, url(z), make_zip(z))
    assert (model_dir / "deai_preprocessing.json").read_text() == '{"local": true}'
    assert (model_dir / "model.safetensors").read_bytes() == CONTENT["model.safetensors"]


@pytest.mark.parametrize("bad", ["http://example.com/m.zip", "ftp://example.com/m.zip", "m.zip"])
def test_only_https_or_file_urls(model_dir, bad):
    with pytest.raises(ModelDownloadError, match="https"):
        ensure_model_files(model_dir, bad, "a" * 64)


def test_missing_local_archive_is_a_clear_error(tmp_path, model_dir):
    with pytest.raises(ModelDownloadError, match="Could not download"):
        ensure_model_files(model_dir, url(tmp_path / "nope.zip"), "a" * 64)


def test_without_a_url_existing_behaviour_is_kept(model_dir):
    assert ensure_model_files(model_dir, None, None) is False  # the model loader reports what is missing


def test_oversize_archive_is_aborted(tmp_path, model_dir, monkeypatch):
    z = tmp_path / "model.zip"
    digest = make_zip(z)
    monkeypatch.setattr(fetch, "MAX_ZIP_BYTES", 10)
    with pytest.raises(ModelDownloadError, match="larger than"):
        ensure_model_files(model_dir, url(z), digest)


def test_prepare_models_uses_settings(tmp_path, monkeypatch):
    z = tmp_path / "model.zip"
    digest = make_zip(z)
    target = tmp_path / "models" / "x"
    monkeypatch.setenv("DEAI_NER_PATH", str(target))
    monkeypatch.setenv("DEAI_MODEL_URL", url(z))
    monkeypatch.setenv("DEAI_MODEL_SHA256", digest)
    s = Settings(_env_file=None)
    assert s.model_url == url(z) and fetch.prepare_models(s) is True
    assert fetch.missing_model_files(target) == []
    assert fetch.prepare_models(s) is False  # second start: files present, no download


def test_prepare_models_without_ner_path_does_nothing():
    assert fetch.prepare_models(Settings(_env_file=None)) is False


def test_empty_env_values_mean_unset(monkeypatch):
    monkeypatch.setenv("DEAI_MODEL_URL", "")
    monkeypatch.setenv("DEAI_MODEL_SHA256", "")
    s = Settings(_env_file=None)
    assert s.model_url is None and s.model_sha256 is None


def test_downloaded_directory_passes_the_layoutlmv3_file_check(tmp_path, model_dir):
    from data_extraction_ai.models.layoutlmv3_extractor import check_model_files

    z = tmp_path / "model.zip"
    ensure_model_files(model_dir, url(z), make_zip(z))
    check_model_files(model_dir)  # raises if anything the loader needs is absent


def test_downloader_runs_before_the_pipeline_is_built(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from data_extraction_ai.api import app as api_app

    calls = []
    monkeypatch.setattr(api_app, "prepare_models", lambda s: calls.append("prepare"))
    monkeypatch.setattr(api_app.ExtractionPipeline, "from_settings",
                        classmethod(lambda cls, s: calls.append("pipeline") or object()))
    with TestClient(api_app.create_app(Settings(_env_file=None))):
        pass
    assert calls == ["prepare", "pipeline"]


@pytest.mark.parametrize("path", ["app.py", "src/data_extraction_ai/ui/app.py"])
def test_entrypoints_call_prepare_models_before_from_settings(path):
    src = (Path(__file__).parent.parent / path).read_text(encoding="utf-8")
    assert src.index("prepare_models(settings)") < src.index("ExtractionPipeline.from_settings(settings)")


def test_duplicate_required_names_in_different_folders_are_rejected(tmp_path, model_dir):
    z = tmp_path / "model.zip"
    entries = {f"a/{n}": d for n, d in CONTENT.items()}
    entries["b/config.json"] = b"other"
    digest = make_zip(z, entries)
    with pytest.raises(ModelDownloadError, match=r"config\.json more than once"):
        ensure_model_files(model_dir, url(z), digest)
    assert not any(model_dir.iterdir())  # nothing was moved into place


def test_duplicate_at_root_and_in_a_folder_is_rejected(tmp_path, model_dir):
    z = tmp_path / "model.zip"
    digest = make_zip(z, {**CONTENT, "sub/tokenizer.json": b"other"})
    with pytest.raises(ModelDownloadError, match="more than once"):
        ensure_model_files(model_dir, url(z), digest)


def test_unrelated_duplicates_are_still_ignored(tmp_path, model_dir):
    z = tmp_path / "model.zip"
    digest = make_zip(z, {**CONTENT, "a/notes.txt": b"1", "b/notes.txt": b"2"})
    assert ensure_model_files(model_dir, url(z), digest) is True


def _bert_dir(model_dir, model_type="bert"):
    import json

    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(json.dumps({"model_type": model_type}))
    (model_dir / "model.safetensors").write_bytes(b"x")


def test_non_layoutlmv3_model_gets_no_warning_and_no_download(tmp_path, model_dir, caplog, monkeypatch):
    _bert_dir(model_dir)
    monkeypatch.setattr(fetch, "_download", lambda *a: pytest.fail("must not download"))
    with caplog.at_level("WARNING"):
        assert ensure_model_files(model_dir, None, None) is False
        assert ensure_model_files(model_dir, "https://example.invalid/m.zip", "0" * 64) is False
    assert not caplog.records


def test_layoutlmv3_model_with_missing_files_still_warns(model_dir, caplog):
    _bert_dir(model_dir, "layoutlmv3")
    with caplog.at_level("WARNING"):
        assert ensure_model_files(model_dir, None, None) is False
    assert any("DEAI_MODEL_URL" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("config_text", [None, "not json", "[]"])
def test_unknown_or_unreadable_config_is_treated_as_layoutlmv3(model_dir, caplog, config_text):
    model_dir.mkdir(parents=True)
    if config_text is not None:
        (model_dir / "config.json").write_text(config_text)
    with caplog.at_level("WARNING"):
        ensure_model_files(model_dir, None, None)
    assert any("DEAI_MODEL_URL" in r.getMessage() for r in caplog.records)
