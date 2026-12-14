"""Gradio UI. Calls the pipeline in-process (works on Hugging Face Spaces).

Run: python -m data_extraction_ai.ui.app
"""

from ..config import get_settings
from ..logging_config import setup_logging
from ..pipeline import ExtractionPipeline, ModelsNotLoadedError


def build_ui(pipeline: ExtractionPipeline):
    import gradio as gr

    def process(image):
        if image is None:
            return {"error": "Please upload an image."}
        try:
            return pipeline.run(image).model_dump()
        except ModelsNotLoadedError as e:
            return {"error": str(e)}

    return gr.Interface(
        fn=process,
        inputs=gr.Image(type="pil", label="Document image"),
        outputs=gr.JSON(label="Extraction result"),
        title="Data Extraction AI",
        flagging_mode="never",
    )


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    build_ui(ExtractionPipeline.from_settings(settings)).launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()
