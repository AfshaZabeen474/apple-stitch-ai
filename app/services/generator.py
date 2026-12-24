import asyncio
import logging
from collections.abc import Awaitable, Callable
from io import BytesIO
from urllib.parse import quote

import httpx
from PIL import Image, UnidentifiedImageError

from app.schemas import Concept, Fabric, RenderedConcept

logger = logging.getLogger(__name__)

HF_URL = "https://api-inference.huggingface.co/models/black-forest-labs/FLUX.1-schnell"
# Hugging Face now serves the same model through its router; used only when HF_URL's host can't be reached.
HF_ROUTER_URL = "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell"
POLLINATIONS_IMAGE_URL = "https://image.pollinations.ai/prompt/{prompt}?width=832&height=1216&model=flux&nologo=true"
WIDTH, HEIGHT = 832, 1216
NUM_STEPS = 4
MAX_PROMPT_CHARS = 1500  # Keeps the Pollinations GET URL a safe length.
CATALOG_TEMPLATE = (
    "Editorial catalog photograph of an Indian woman wearing {prompt}, crisp zari embroidery, "
    "authentic silk/cotton fabric drape, natural studio lighting, 85mm lens, photorealistic, 8k resolution."
)
HF_TIMEOUT = httpx.Timeout(60.0, connect=15.0)
POLLINATIONS_TIMEOUT = httpx.Timeout(120.0, connect=15.0)
HF_ATTEMPTS = 2  # One retry (e.g. a 503 while the model loads), then Pollinations takes over.
POLLINATIONS_ATTEMPTS = 4
HF_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
# Pollinations' anonymous tier answers 402 with Retry-After when it is queueing requests.
POLLINATIONS_RETRY_STATUSES = HF_RETRY_STATUSES | {402}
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


def _retry_delay(response: httpx.Response | None, attempt: int, statuses: frozenset[int]) -> float | None:
    """Seconds to wait before retrying, or None when the failure is not transient."""
    fallback = 2.0 * 2**attempt
    if response is None:
        return fallback
    if response.status_code not in statuses:
        return None
    try:
        delay = float(response.headers.get("retry-after") or fallback)
    except ValueError:
        delay = fallback
    return min(max(delay, 1.0), MAX_RETRY_DELAY)


async def _send_with_retries(
    send: Callable[[], Awaitable[httpx.Response]],
    retry_lock: asyncio.Lock,
    *,
    attempts: int,
    statuses: frozenset[int],
    retry_connect_errors: bool = True,
) -> httpx.Response:
    async def attempt_once() -> httpx.Response | httpx.TransportError:
        try:
            return await send()
        except httpx.ConnectError as exc:
            if not retry_connect_errors:
                raise
            return exc
        except httpx.TransportError as exc:
            return exc

    delay = 0.0
    for attempt in range(attempts):
        if attempt:
            # Retries go out one at a time so throttled looks don't keep colliding.
            async with retry_lock:
                await _sleep(delay)
                result = await attempt_once()
        else:
            result = await attempt_once()

        last_attempt = attempt == attempts - 1
        if isinstance(result, httpx.TransportError):
            if last_attempt:
                raise result
            delay = _retry_delay(None, attempt, statuses)
            logger.info("Image request failed (%s); retrying in %.0f s.", type(result).__name__, delay)
            continue
        retry_delay = None if result.status_code == 200 or last_attempt else _retry_delay(result, attempt, statuses)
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


async def _render_hf(http: httpx.AsyncClient, prompt: str, hf_token: str, retry_lock: asyncio.Lock) -> Image.Image:
    headers = {"Authorization": f"Bearer {hf_token}"}
    payload = {
        "inputs": prompt,
        "parameters": {"width": WIDTH, "height": HEIGHT, "num_inference_steps": NUM_STEPS},
    }
    def send(url: str) -> Callable[[], Awaitable[httpx.Response]]:
        return lambda: http.post(url, headers=headers, json=payload, timeout=HF_TIMEOUT)

    try:
        response = await _send_with_retries(
            send(HF_URL), retry_lock, attempts=HF_ATTEMPTS, statuses=HF_RETRY_STATUSES, retry_connect_errors=False
        )
    except httpx.ConnectError as exc:
        logger.info("%s is unreachable (%s); using the Hugging Face router.", HF_URL, type(exc).__name__)
        response = await _send_with_retries(
            send(HF_ROUTER_URL), retry_lock, attempts=HF_ATTEMPTS, statuses=HF_RETRY_STATUSES
        )
    if response.status_code != 200:
        raise RenderFailure(f"Hugging Face returned HTTP {response.status_code}")
    return _decode(response.content)


async def _render_pollinations(
    http: httpx.AsyncClient, prompt: str, pollinations_key: str | None, retry_lock: asyncio.Lock
) -> Image.Image:
    url = POLLINATIONS_IMAGE_URL.format(prompt=quote(prompt, safe=""))
    headers = {"Authorization": f"Bearer {pollinations_key}"} if pollinations_key else {}
    response = await _send_with_retries(
        lambda: http.get(url, headers=headers, timeout=POLLINATIONS_TIMEOUT),
        retry_lock,
        attempts=POLLINATIONS_ATTEMPTS,
        statuses=POLLINATIONS_RETRY_STATUSES,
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
    hf_token: str | None,
    pollinations_key: str | None = None,
) -> list[RenderedConcept]:
    """Render every look concurrently: Hugging Face FLUX.1-schnell first, Pollinations.ai as the fallback."""
    retry_lock = asyncio.Lock()

    async def render(concept: Concept) -> RenderedConcept:
        prompt = build_prompt(concept, fabrics)
        if hf_token:
            try:
                return RenderedConcept(concept, await _render_hf(http, prompt, hf_token, retry_lock))
            except (RenderFailure, httpx.HTTPError) as exc:
                logger.warning(
                    "Hugging Face render failed (%s); falling back to Pollinations.ai.", str(exc) or type(exc).__name__
                )
        try:
            image = await _render_pollinations(http, prompt, pollinations_key, retry_lock)
        except RenderFailure as exc:
            return RenderedConcept(concept, None, str(exc))
        except httpx.HTTPError as exc:
            logger.warning("Image request failed (%s).", type(exc).__name__)
            return RenderedConcept(concept, None, "The image service could not render this look.")
        return RenderedConcept(concept, image)

    return await asyncio.gather(*(render(concept) for concept in concepts))
