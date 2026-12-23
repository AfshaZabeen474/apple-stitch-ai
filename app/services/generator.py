import asyncio
import logging
from io import BytesIO
from urllib.parse import quote

import httpx
from PIL import Image, UnidentifiedImageError

from app.schemas import Concept, Fabric, RenderedConcept

logger = logging.getLogger(__name__)

BASE_URL = "https://image.pollinations.ai/prompt/"
WIDTH, HEIGHT = 1024, 1280
MAX_PROMPT_CHARS = 1800
REQUEST_TIMEOUT = httpx.Timeout(180.0, connect=15.0)


def build_prompt(concept: Concept, fabrics: list[Fabric]) -> str:
    placement = "; ".join(
        f"{fabric.user_hint or f'fabric {index}'}: {concept.fabric_mapping[fabric.id]}"
        for index, fabric in enumerate(fabrics, start=1)
    )
    suffix = (
        f" Fabric placement: {placement}. Single full-length studio catalog photo, "
        "photorealistic textile detail, no collage, no text."
    )
    description = " ".join(concept.image_prompt.split())
    room = MAX_PROMPT_CHARS - len(suffix)
    if len(description) > room:
        description = description[:room].rsplit(" ", 1)[0]
    return (description + suffix)[:MAX_PROMPT_CHARS]


def _failure_message(status: int) -> str:
    if status in (401, 403):
        return "The image service rejected the Pollinations API key. Check POLLINATIONS_API_KEY."
    if status in (402, 429):
        return "The image service is busy or out of credits. Add a Pollinations API key or retry shortly."
    return "The image service could not render this look."


async def render_concepts(
    http: httpx.AsyncClient,
    fabrics: list[Fabric],
    concepts: list[Concept],
    *,
    api_key: str | None,
    model: str,
) -> list[RenderedConcept]:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    params = {"width": WIDTH, "height": HEIGHT, "model": model, "nologo": "true"}

    async def render(concept: Concept) -> RenderedConcept:
        url = BASE_URL + quote(build_prompt(concept, fabrics), safe="")
        try:
            response = await http.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
        except httpx.HTTPError as exc:
            logger.warning("Image request failed (%s).", type(exc).__name__)
            return RenderedConcept(concept, None, "The image service could not render this look.")

        if response.status_code != 200:
            logger.warning("Image request returned HTTP %d.", response.status_code)
            return RenderedConcept(concept, None, _failure_message(response.status_code))

        try:
            with Image.open(BytesIO(response.content)) as image:
                image.verify()
        except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError):
            logger.warning("Image service returned data that is not a picture.")
            return RenderedConcept(concept, None, "The image service did not return a usable picture.")
        return RenderedConcept(concept, response.content)

    return await asyncio.gather(*(render(concept) for concept in concepts))
