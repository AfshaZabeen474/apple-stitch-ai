import logging

import httpx
from google import genai

from app.config import MAX_FABRICS, Settings
from app.schemas import Fabric, PipelineError, RenderedConcept
from app.services.fallback import get_fallback_concepts
from app.services.generator import render_concepts
from app.services.stylist import style_fabrics

logger = logging.getLogger(__name__)


async def create_looks(
    gemini: genai.Client | None, http: httpx.AsyncClient, settings: Settings, fabrics: list[Fabric]
) -> list[RenderedConcept]:
    expected_ids = [f"fabric_{index}" for index in range(1, len(fabrics) + 1)]
    if not 1 <= len(fabrics) <= MAX_FABRICS or [f.id for f in fabrics] != expected_ids:
        raise PipelineError("Provide 1 to 3 swatches with consecutive fabric IDs.")

    if gemini is None:
        logger.warning("GEMINI_API_KEY is not set. Triggering fallback concepts.")
        concepts = get_fallback_concepts(fabrics)
    else:
        try:
            # One Gemini call sees the compressed swatch photos and labels and returns the concepts.
            concepts = await style_fabrics(gemini, settings.text_model, fabrics)
        except Exception as exc:
            # Any text-stage failure (quota, bad request, timeout, bad JSON) falls back so images still render.
            cause = exc.__cause__ or exc
            logger.warning(
                "Text analysis/styling failed with %s: %s. Triggering fallback concepts.", type(cause).__name__, cause
            )
            concepts = get_fallback_concepts(fabrics)
    return await render_concepts(
        http,
        fabrics,
        concepts,
        gemini=gemini,
        image_model=settings.image_model,
        cloudflare=settings.cloudflare,
        pollinations_key=settings.pollinations_api_key,
    )