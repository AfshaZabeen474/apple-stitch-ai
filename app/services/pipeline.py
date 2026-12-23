import httpx
from openai import AsyncOpenAI

from app.config import MAX_FABRICS, Settings
from app.schemas import Fabric, PipelineError, RenderedConcept
from app.services.analyzer import analyze_fabrics
from app.services.generator import render_concepts
from app.services.stylist import style_fabrics


async def create_looks(
    client: AsyncOpenAI, http: httpx.AsyncClient, settings: Settings, fabrics: list[Fabric]
) -> list[RenderedConcept]:
    expected_ids = [f"fabric_{index}" for index in range(1, len(fabrics) + 1)]
    if not 1 <= len(fabrics) <= MAX_FABRICS or [f.id for f in fabrics] != expected_ids:
        raise PipelineError("Provide 1 to 3 swatches with consecutive fabric IDs.")

    analysis = await analyze_fabrics(client, settings.stylist_model, fabrics)
    concepts = await style_fabrics(client, settings.stylist_model, fabrics, analysis)
    return await render_concepts(
        http, fabrics, concepts, api_key=settings.pollinations_api_key, model=settings.image_model
    )
