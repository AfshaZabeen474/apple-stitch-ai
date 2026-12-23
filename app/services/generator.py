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
MAX_ATTEMPTS = 5
RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_RETRY_DELAY = 60.0
_sleep = asyncio.sleep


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


def _retry_delay(response: httpx.Response | None, attempt: int) -> float | None:
    """Seconds to wait before retrying, or None when the failure is not transient."""
    fallback = 2.0 * 2**attempt
    if response is None:
        return fallback
    retry_after = response.headers.get("retry-after")
    # The free tier answers 402 with Retry-After (1 image / 45 s); a 402 without it means no credits.
    if response.status_code not in RETRY_STATUSES and not (response.status_code == 402 and retry_after):
        return None
    try:
        delay = float(retry_after) if retry_after else fallback
    except ValueError:
        delay = fallback
    return min(max(delay, 1.0), MAX_RETRY_DELAY)


async def _fetch(
    http: httpx.AsyncClient, url: str, params: dict, headers: dict, retry_lock: asyncio.Lock
) -> httpx.Response:
    async def get() -> httpx.Response | httpx.TransportError:
        try:
            return await http.get(url, params=params, headers=headers, timeout=REQUEST_TIMEOUT)
        except httpx.TransportError as exc:
            return exc

    delay = 0.0
    for attempt in range(MAX_ATTEMPTS):
        if attempt:
            # Retries go out one at a time, each waiting after the previous one, so rate-limited
            # looks don't keep colliding (the free tier serves only one image per 45 s).
            async with retry_lock:
                await _sleep(delay)
                result = await get()
        else:
            result = await get()

        last_attempt = attempt == MAX_ATTEMPTS - 1
        if isinstance(result, httpx.TransportError):
            if last_attempt:
                raise result
            delay = _retry_delay(None, attempt)
            logger.info("Image request failed (%s); retrying in %.0f s.", type(result).__name__, delay)
            continue
        retry_delay = None if result.status_code == 200 or last_attempt else _retry_delay(result, attempt)
        if retry_delay is None:
            return result
        delay = retry_delay
        logger.info("Image request returned HTTP %d; retrying in %.0f s.", result.status_code, delay)
    raise AssertionError("unreachable")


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
    retry_lock = asyncio.Lock()

    async def render(concept: Concept) -> RenderedConcept:
        url = BASE_URL + quote(build_prompt(concept, fabrics), safe="")
        try:
            response = await _fetch(http, url, params, headers, retry_lock)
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
