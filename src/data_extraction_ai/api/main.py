"""ASGI entrypoint: uvicorn data_extraction_ai.api.main:app"""

from .app import create_app

app = create_app()
