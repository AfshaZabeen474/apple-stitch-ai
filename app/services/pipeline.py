from openai import AsyncOpenAI

from app.config import MAX_FABRICS
from app.schemas import Fabric, PipelineError, RenderedConcept
from app.services.analyzer import analyze_fabrics
from app.services.generator import render_concepts
from app.services.stylist import style_fabrics


async def create_looks(
    client: AsyncOpenAI, stylist_model: str, image_model: str, fabrics: list[Fabric]
) -> list[RenderedConcept]:
    expected_ids = [f"fabric_{index}" for index in range(1, len(fabrics) + 1)]
    if not 1 <= len(fabrics) <= MAX_FABRICS or [f.id for f in fabrics] != expected_ids:
        raise PipelineError("Provide 1 to 3 swatches with consecutive fabric IDs.")

    analysis = await analyze_fabrics(client, stylist_model, fabrics)
    concepts = await style_fabrics(client, stylist_model, fabrics, analysis)
    return await render_concepts(client, image_model, fabrics, concepts)
