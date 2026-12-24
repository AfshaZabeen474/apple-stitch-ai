import asyncio
import logging
from base64 import b64decode
from binascii import Error as Base64Error
from collections.abc import Awaitable, Callable
from io import BytesIO
from typing import Any

import httpx
from PIL import Image, UnidentifiedImageError

from app.schemas import Concept, Fabric, RenderedConcept

logger = logging.getLogger(__name__)

PIXAZO_URL = "https://gateway.pixazo.ai/flux-1-schnell/v1/getData"
# Pixazo renders non-1024x1024 sizes with FLUX-2 Klein 4B; the portrait catalog frame is worth it.
WIDTH, HEIGHT = 832, 1216
NUM_STEPS = 4
MAX_PROMPT_CHARS = 2048  # Pixazo's limit for `prompt`.
LOOKBOOK_TEMPLATE = (
    "High-end Indian boutique catalog lookbook photograph, full body shot of an Indian female fashion model "
    "wearing {prompt}. Authentic fabric drape, crisp embroidery details, subtle zari work, natural skin texture, "
    "warm studio lighting, 85mm portrait lens, 8k resolution, photorealistic."
)
REQUEST_TIMEOUT = httpx.Timeout(120.0, connect=15.0)
MAX_ATTEMPTS = 4
RETRY_STATUSES = {429, 500, 502, 503, 504}
MAX_RETRY_DELAY = 30.0
_sleep = asyncio.sleep


class RenderFailure(Exception):
    """A look could not be rendered; the message is shown on that look's card."""


def build_prompt(concept: Concept, fabrics: list[Fabric]) -> str:
    placement = "; ".join(
        f"{fabric.user_hint or f'fabric {index}'}: {concept.fabric_mapping[fabric.id]}"
        for index, fabric in enumerate(fabrics, start=1)
    )
    details = f" (fabric placement: {placement}; single model, no collage, no text)"
    description = " ".join(concept.image_prompt.split()).rstrip(" .")
    room = MAX_PROMPT_CHARS - len(LOOKBOOK_TEMPLATE.format(prompt="")) - len(details)
    if len(description) > room:
        description = description[:room].rsplit(" ", 1)[0]
    return LOOKBOOK_TEMPLATE.format(prompt=description + details)[:MAX_PROMPT_CHARS]


def _failure_message(status: int) -> str:
    if status in (401, 403):
        return "Pixazo rejected the API key. Check PIXAZO_API_KEY."
    if status == 402:
        return "The Pixazo account is out of credits."
    if status in (429, 503):
        return "Pixazo is busy right now. Retry in a moment."
    if status == 400:
        return "Pixazo could not render this look description."
    return "The image service could not render this look."


def _retry_delay(response: httpx.Response | None, attempt: int) -> float | None:
    """Seconds to wait before retrying, or None when the failure is not transient."""
    fallback = 2.0 * 2**attempt
    if response is None:
        return fallback
    if response.status_code not in RETRY_STATUSES:
        return None
    try:
        delay = float(response.headers.get("retry-after") or fallback)
    except ValueError:
        delay = fallback
    return min(max(delay, 1.0), MAX_RETRY_DELAY)


async def _send_with_retries(send: Callable[[], Awaitable[httpx.Response]], retry_lock: asyncio.Lock) -> httpx.Response:
    async def attempt_once() -> httpx.Response | httpx.TransportError:
        try:
            return await send()
        except httpx.TransportError as exc:
            return exc

    delay = 0.0
    for attempt in range(MAX_ATTEMPTS):
        if attempt:
            # Retries go out one at a time so throttled looks don't keep colliding.
            async with retry_lock:
                await _sleep(delay)
                result = await attempt_once()
        else:
            result = await attempt_once()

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


def _find_image_ref(payload: Any) -> str | None:
    """Pull the image URL (or data URI) out of Pixazo's JSON, e.g. {"output": "https://...png"}."""
    if isinstance(payload, str):
        return payload if payload.startswith(("https://", "http://", "data:image/")) else None
    if isinstance(payload, list):
        return next((ref for item in payload if (ref := _find_image_ref(item))), None)
    if isinstance(payload, dict):
        for key in ("output", "media_url", "image_url", "url", "images", "image", "data"):
            if key in payload and (ref := _find_image_ref(payload[key])):
                return ref
    return None


def _decode(data: bytes) -> Image.Image:
    try:
        image = Image.open(BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise RenderFailure("The image service did not return a usable picture.") from exc
    return image


async def _render_image(
    http: httpx.AsyncClient, prompt: str, headers: dict[str, str], retry_lock: asyncio.Lock
) -> Image.Image:
    body = {"prompt": prompt, "num_steps": NUM_STEPS, "width": WIDTH, "height": HEIGHT}
    response = await _send_with_retries(
        lambda: http.post(PIXAZO_URL, json=body, headers=headers, timeout=REQUEST_TIMEOUT), retry_lock
    )
    if response.status_code != 200:
        logger.warning("Pixazo returned HTTP %d.", response.status_code)
        raise RenderFailure(_failure_message(response.status_code))

    if response.headers.get("content-type", "").startswith("image/"):
        return _decode(response.content)
    try:
        ref = _find_image_ref(response.json())
    except ValueError:
        ref = None
    if not ref:
        logger.warning("Pixazo response had no image URL.")
        raise RenderFailure("The image service did not return a usable picture.")

    if ref.startswith("data:image/"):
        try:
            return _decode(b64decode(ref.split(",", 1)[1], validate=True))
        except (IndexError, Base64Error) as exc:
            raise RenderFailure("The image service did not return a usable picture.") from exc

    # The CDN link is public; the API key is not sent with the download.
    download = await _send_with_retries(lambda: http.get(ref, timeout=REQUEST_TIMEOUT), retry_lock)
    if download.status_code != 200:
        logger.warning("Image download returned HTTP %d.", download.status_code)
        raise RenderFailure("The generated picture could not be downloaded.")
    return _decode(download.content)


async def render_concepts(
    http: httpx.AsyncClient,
    fabrics: list[Fabric],
    concepts: list[Concept],
    *,
    api_key: str,
) -> list[RenderedConcept]:
    headers = {
        "Content-Type": "application/json",
        "Cache-Control": "no-cache",
        # Pixazo's gateway documents Ocp-Apim-Subscription-Key; Bearer is sent too for compatibility.
        "Ocp-Apim-Subscription-Key": api_key,
        "Authorization": f"Bearer {api_key}",
    }
    retry_lock = asyncio.Lock()

    async def render(concept: Concept) -> RenderedConcept:
        try:
            image = await _render_image(http, build_prompt(concept, fabrics), headers, retry_lock)
        except RenderFailure as exc:
            return RenderedConcept(concept, None, str(exc))
        except httpx.HTTPError as exc:
            logger.warning("Image request failed (%s).", type(exc).__name__)
            return RenderedConcept(concept, None, "The image service could not render this look.")
        return RenderedConcept(concept, image)

    return await asyncio.gather(*(render(concept) for concept in concepts))
