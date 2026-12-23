import logging

import httpx
from openai import AsyncOpenAI

from app.config import MAX_FABRICS, Settings
from app.schemas import Fabric, PipelineError, RenderedConcept
from app.services.analyzer import analyze_fabrics
from app.services.fallback import default_concepts
from app.services.generator import render_concepts
from app.services.stylist import style_fabrics

logger = logging.getLogger(__name__)


async def create_looks(
    client: AsyncOpenAI, http: httpx.AsyncClient, settings: Settings, fabrics: list[Fabric]
) -> list[RenderedConcept]:
    expected_ids = [f"fabric_{index}" for index in range(1, len(fabrics) + 1)]
    if not 1 <= len(fabrics) <= MAX_FABRICS or [f.id for f in fabrics] != expected_ids:
        raise PipelineError("Provide 1 to 3 swatches with consecutive fabric IDs.")

    try:
        analysis = await analyze_fabrics(client, settings.text_model, fabrics)
        concepts = await style_fabrics(client, settings.text_model, fabrics, analysis)
    except Exception as exc:
        # Any text-stage failure (413, 400, timeout, rate limit, bad JSON) falls back so images still render.
        logger.warning("Text styling failed (%s); using house concepts.", type(exc).__name__)
        concepts = default_concepts(fabrics)
    return await render_concepts(
        http, fabrics, concepts, api_key=settings.api_key, model=settings.image_model
    )
