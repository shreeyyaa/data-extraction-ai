"""Pick the entity extractor that matches the checkpoint's architecture."""

import json
from pathlib import Path

from .entity_extractor import EntityExtractor
from .layoutlmv3_extractor import LayoutLMv3EntityExtractor


def load_entity_extractor(model_dir: Path, device: str = "auto", max_length: int = 512):
    config = Path(model_dir) / "config.json"
    if config.is_file() and json.loads(config.read_text(encoding="utf-8")).get("model_type") == "layoutlmv3":
        # max_length comes from the model's own preprocessing file, not from app settings
        return LayoutLMv3EntityExtractor(model_dir, device)
    return EntityExtractor(model_dir, device, max_length)
