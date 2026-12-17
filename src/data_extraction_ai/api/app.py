"""FastAPI application."""

import io
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from .. import __version__
from ..config import Settings, get_settings
from ..logging_config import get_logger, setup_logging
from ..models.fetch import prepare_models
from ..pipeline import ExtractionPipeline, ModelsNotLoadedError
from ..schemas import ExtractionResult, HealthResponse

log = get_logger(__name__)


def create_app(settings: Settings | None = None, pipeline: ExtractionPipeline | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if pipeline is None:
            prepare_models(settings)
        app.state.pipeline = pipeline or ExtractionPipeline.from_settings(settings)
        log.info("%s v%s started", settings.app_name, __version__)
        yield

    app = FastAPI(title=settings.app_name, version=__version__, lifespan=lifespan)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        p: ExtractionPipeline = app.state.pipeline
        return HealthResponse(
            status="ok",
            version=__version__,
            classifier_loaded=p.classifier is not None,
            ner_loaded=p.extractor is not None,
        )

    @app.post("/extract", response_model=ExtractionResult)
    async def extract(file: UploadFile = File(...)) -> ExtractionResult:
        data = await file.read()
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB limit")
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, "Uploaded file is not a valid image")
        try:
            return app.state.pipeline.run(image)
        except ModelsNotLoadedError as e:
            raise HTTPException(503, str(e))

    return app
