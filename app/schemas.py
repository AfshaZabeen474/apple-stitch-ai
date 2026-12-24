from dataclasses import dataclass

from PIL import Image
from pydantic import BaseModel


class PipelineError(Exception):
    pass


class Fabric(BaseModel):
    id: str
    image_data: str
    user_hint: str = ""


class FabricPlacement(BaseModel):
    fabric_id: str
    garment_parts: str


class StylistDraft(BaseModel):
    style_name: str
    category: str
    fabric_mapping: list[FabricPlacement]
    why_it_works: str
    image_prompt: str


class StylistDrafts(BaseModel):
    concepts: list[StylistDraft]


class Concept(BaseModel):
    style_name: str
    category: str
    fabric_mapping: dict[str, str]
    why_it_works: str
    image_prompt: str


@dataclass(frozen=True)
class RenderedConcept:
    concept: Concept
    image: Image.Image | None
    error: str | None = None
    provider: str | None = None  # "gemini", "cloudflare" or "pollinations" when an image was rendered
