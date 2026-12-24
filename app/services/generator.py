import asyncio
import logging
from base64 import b64decode
from collections.abc import Awaitable, Callable
from io import BytesIO
from urllib.parse import quote

import httpx
from google import genai
from google.genai import errors, types
from PIL import Image, UnidentifiedImageError

from app.config import DEFAULT_IMAGE_MODEL
from app.schemas import Concept, Fabric, RenderedConcept
from app.services.analyzer import fabric_label, fabric_photos

logger = logging.getLogger(__name__)

GEMINI_TEMPLATE = (
    "Photorealistic full-length fashion catalogue photo of a real Indian woman wearing a stitched {style_name}. "
    "Use the attached fabric photos exactly: {placement}. Keep the real print, colour, border and texture of "
    "each fabric. Natural skin texture, natural pose, soft daylight boutique lighting, shot on a DSLR 85mm lens, "
    "head to toe in frame, plain studio background. Not a painting, not 3D, not a mannequin."
)
GEMINI_IMAGE_CONFIG = types.GenerateContentConfig(
    response_modalities=["IMAGE"], image_config=types.ImageConfig(aspect_ratio="3:4")
)
GEMINI_QUOTA_WAIT = 5.0

CLOUDFLARE_URL = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@cf/black-forest-labs/flux-1-schnell"
CLOUDFLARE_TIMEOUT = httpx.Timeout(60.0, connect=15.0)

POLLINATIONS_IMAGE_URL = "https://image.pollinations.ai/prompt/{prompt}?width=832&height=1216&model=flux&nologo=true"
MAX_PROMPT_CHARS = 1500  # Keeps the Pollinations GET URL a safe length (Cloudflare allows 2,048).
CATALOG_TEMPLATE = (
    "Editorial catalog photograph of an Indian woman wearing {prompt}, crisp zari embroidery, "
    "authentic silk/cotton fabric drape, natural studio lighting, 85mm lens, photorealistic, 8k resolution."
)
POLLINATIONS_TIMEOUT = httpx.Timeout(120.0, connect=15.0)
POLLINATIONS_ATTEMPTS = 4
# Pollinations' anonymous tier answers 402 with Retry-After when it is queueing requests.
POLLINATIONS_RETRY_STATUSES = frozenset({402, 429, 500, 502, 503, 504})
MAX_RETRY_DELAY = 30.0
_sleep = asyncio.sleep


class RenderFailure(Exception):
    """A look could not be rendered; the message is shown on that look's card."""


def gemini_prompt(concept: Concept, fabrics: list[Fabric]) -> str:
    placement = ", ".join(
        f"fabric {index}" + (f" ({label})" if (label := fabric_label(fabric)) else "")
        + f" = {concept.fabric_mapping[fabric.id]}"
        for index, fabric in enumerate(fabrics, start=1)
    )
    return GEMINI_TEMPLATE.format(style_name=concept.style_name, placement=placement)


def build_prompt(concept: Concept, fabrics: list[Fabric]) -> str:
    """Text-only prompt for the backup services, which never see the fabric photos."""
    placement = "; ".join(
        f"{fabric.user_hint or f'fabric {index}'}: {concept.fabric_mapping[fabric.id]}"
        for index, fabric in enumerate(fabrics, start=1)
    )
    details = f" (fabric placement: {placement}; single model, no collage, no text)"
    description = " ".join(concept.image_prompt.split()).rstrip(" .")
    room = MAX_PROMPT_CHARS - len(CATALOG_TEMPLATE.format(prompt="")) - len(details)
    if len(description) > room:
        description = description[:room].rsplit(" ", 1)[0]
    return CATALOG_TEMPLATE.format(prompt=description + details)[:MAX_PROMPT_CHARS]


def _failure_message(status: int) -> str:
    if status in (401, 403):
        return "Pollinations.ai rejected the API key. Check POLLINATIONS_API_KEY."
    if status in (402, 429, 503):
        return "The image service is busy right now. Retry in a moment."
    if status == 400:
        return "The image service could not render this look description."
    return "The image service could not render this look."


def _retry_delay(response: httpx.Response | None, attempt: int) -> float | None:
    """Seconds to wait before retrying, or None when the failure is not transient."""
    fallback = 2.0 * 2**attempt
    if response is None:
        return fallback
    if response.status_code not in POLLINATIONS_RETRY_STATUSES:
        return None
    try:
        delay = float(response.headers.get("retry-after") or fallback)
    except ValueError:
        delay = fallback
    return min(max(delay, 1.0), MAX_RETRY_DELAY)


async def _send_with_retries(
    send: Callable[[], Awaitable[httpx.Response]], retry_lock: asyncio.Lock
) -> httpx.Response:
    async def attempt_once() -> httpx.Response | httpx.TransportError:
        try:
            return await send()
        except httpx.TransportError as exc:
            return exc

    delay = 0.0
    for attempt in range(POLLINATIONS_ATTEMPTS):
        if attempt:
            # Retries go out one at a time so throttled looks don't keep colliding.
            async with retry_lock:
                await _sleep(delay)
                result = await attempt_once()
        else:
            result = await attempt_once()

        last_attempt = attempt == POLLINATIONS_ATTEMPTS - 1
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


def _decode(data: bytes) -> Image.Image:
    try:
        image = Image.open(BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise RenderFailure("The image service did not return a usable picture.") from exc
    return image


def _describe_error(exc: BaseException) -> str:
    status = getattr(exc, "code", None) if isinstance(exc, errors.APIError) else None
    status = status or getattr(getattr(exc, "response", None), "status_code", None)
    message = " ".join(str(exc).split())[:300]
    return f"{type(exc).__name__}" + (f" (HTTP {status})" if status else "") + (f": {message}" if message else "")


async def _render_gemini(
    client: genai.Client, model: str, prompt: str, photos: list[Image.Image]
) -> Image.Image:
    for attempt in range(2):
        try:
            response = await client.aio.models.generate_content(
                model=model, contents=[prompt, *photos], config=GEMINI_IMAGE_CONFIG
            )
            break
        except errors.APIError as exc:
            if exc.code != 429 or attempt:
                raise
            logger.info("Gemini quota reached (HTTP 429); retrying once in %.0f s.", GEMINI_QUOTA_WAIT)
            await _sleep(GEMINI_QUOTA_WAIT)
    candidate = (response.candidates or [None])[0]
    parts = (candidate.content.parts if candidate and candidate.content else None) or []
    for part in parts:
        if part.inline_data and part.inline_data.data:
            return _decode(part.inline_data.data)
    reason = getattr(candidate, "finish_reason", None) or getattr(response.prompt_feedback, "block_reason", None)
    raise RenderFailure(f"Gemini returned no image (reason: {reason}).")


async def _render_cloudflare(http: httpx.AsyncClient, credentials: tuple[str, str], prompt: str) -> Image.Image:
    account_id, token = credentials
    response = await http.post(
        CLOUDFLARE_URL.format(account_id=account_id),
        headers={"Authorization": f"Bearer {token}"},
        json={"prompt": prompt},
        timeout=CLOUDFLARE_TIMEOUT,
    )
    response.raise_for_status()
    image = ((response.json() or {}).get("result") or {}).get("image")
    if not image:
        raise RenderFailure("Cloudflare returned no image.")
    return _decode(b64decode(image))


async def _render_pollinations(
    http: httpx.AsyncClient, prompt: str, pollinations_key: str | None, retry_lock: asyncio.Lock
) -> Image.Image:
    url = POLLINATIONS_IMAGE_URL.format(prompt=quote(prompt, safe=""))
    headers = {"Authorization": f"Bearer {pollinations_key}"} if pollinations_key else {}
    response = await _send_with_retries(
        lambda: http.get(url, headers=headers, timeout=POLLINATIONS_TIMEOUT), retry_lock
    )
    if response.status_code != 200:
        logger.warning("Pollinations.ai image returned HTTP %d.", response.status_code)
        raise RenderFailure(_failure_message(response.status_code))
    return _decode(response.content)


async def render_concepts(
    http: httpx.AsyncClient,
    fabrics: list[Fabric],
    concepts: list[Concept],
    *,
    gemini: genai.Client | None = None,
    image_model: str = DEFAULT_IMAGE_MODEL,
    cloudflare: tuple[str, str] | None = None,
    pollinations_key: str | None = None,
) -> list[RenderedConcept]:
    """Render every look concurrently. Per look: Gemini (with the fabric photos), then Cloudflare, then Pollinations."""
    retry_lock = asyncio.Lock()
    photos = fabric_photos(fabrics) if gemini is not None else []

    async def render(concept: Concept) -> RenderedConcept:
        if gemini is not None:
            try:
                image = await _render_gemini(gemini, image_model, gemini_prompt(concept, fabrics), photos)
                return RenderedConcept(concept, image, provider="gemini")
            except Exception as exc:
                logger.warning("Gemini render of %r failed with %s.", concept.style_name, _describe_error(exc))
        prompt = build_prompt(concept, fabrics)
        if cloudflare is not None:
            try:
                return RenderedConcept(concept, await _render_cloudflare(http, cloudflare, prompt), provider="cloudflare")
            except Exception as exc:
                logger.warning("Cloudflare render of %r failed with %s.", concept.style_name, _describe_error(exc))
        try:
            image = await _render_pollinations(http, prompt, pollinations_key, retry_lock)
        except RenderFailure as exc:
            return RenderedConcept(concept, None, str(exc))
        except httpx.HTTPError as exc:
            logger.warning("Image request failed (%s).", type(exc).__name__)
            return RenderedConcept(concept, None, "The image service could not render this look.")
        return RenderedConcept(concept, image, provider="pollinations")

    return await asyncio.gather(*(render(concept) for concept in concepts))