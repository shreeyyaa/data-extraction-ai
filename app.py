"""Hugging Face Spaces entrypoint (Gradio SDK)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_extraction_ai.config import get_settings  # noqa: E402
from data_extraction_ai.logging_config import setup_logging  # noqa: E402
from data_extraction_ai.models.fetch import prepare_models  # noqa: E402
from data_extraction_ai.pipeline import ExtractionPipeline  # noqa: E402
from data_extraction_ai.ui.app import build_ui, launch_kwargs  # noqa: E402

settings = get_settings()
setup_logging(settings.log_level)
prepare_models(settings)  # downloads the model ZIP first if DEAI_MODEL_URL is set and files are missing
demo = build_ui(ExtractionPipeline.from_settings(settings), settings)

if __name__ == "__main__":
    demo.launch(**launch_kwargs(settings))
