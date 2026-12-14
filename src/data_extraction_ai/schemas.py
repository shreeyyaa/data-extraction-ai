"""Shared data structures (API + internal)."""

from pydantic import BaseModel, Field


class OCRWord(BaseModel):
    text: str
    confidence: float
    bbox: list[float] = Field(description="[x_min, y_min, x_max, y_max] in pixels")


class OCRResult(BaseModel):
    words: list[OCRWord] = Field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(w.text for w in self.words)


class Entity(BaseModel):
    label: str
    text: str
    start: int
    end: int
    score: float


class Classification(BaseModel):
    label: str
    score: float


class ExtractionResult(BaseModel):
    text: str
    document_type: Classification | None = None
    entities: list[Entity] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    version: str
    classifier_loaded: bool
    ner_loaded: bool
