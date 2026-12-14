import pytest

from data_extraction_ai.models import DocumentClassifier, EntityExtractor


def test_missing_checkpoint_dir_fails_fast(tmp_path):
    for cls in (DocumentClassifier, EntityExtractor):
        with pytest.raises(FileNotFoundError):
            cls(tmp_path / "nope")
