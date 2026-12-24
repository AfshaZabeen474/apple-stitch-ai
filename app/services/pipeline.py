import logging

import httpx
from openai import APIError, AsyncOpenAI

from app.config import MAX_FABRICS, Settings
from app.schemas import Fabric, PipelineError, RenderedConcept
from app.services.fallback import get_fallback_concepts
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
        # One text-only call: fabric labels and swatch colors are summarized locally, never sent as images.
        concepts = await style_fabrics(client, settings.text_model, fabrics)
    except (APIError, Exception) as exc:
        # Any text-stage failure (413, 400, timeout, rate limit, bad JSON) falls back so images still render.
        cause = exc.__cause__ or exc
        logger.warning(
            "Text analysis/styling failed with %s: %s. Triggering fallback concepts.", type(cause).__name__, cause
        )
        concepts = get_fallback_concepts(fabrics)
    return await render_concepts(
        http, fabrics, concepts, hf_token=settings.hf_token, pollinations_key=settings.api_key
    )
