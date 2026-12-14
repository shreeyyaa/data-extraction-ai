from data_extraction_ai.config import Settings


def test_defaults():
    s = Settings(_env_file=None)
    assert s.classifier_path is None and s.ner_path is None
    assert s.max_length == 512


def test_env_override(monkeypatch):
    monkeypatch.setenv("DEAI_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("DEAI_NER_PATH", "")
    s = Settings(_env_file=None)
    assert s.log_level == "DEBUG" and s.ner_path is None
