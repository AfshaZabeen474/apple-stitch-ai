import json
import re
from typing import Any

from google import genai
from google.genai import types

from app.schemas import PipelineError

_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


class TextServiceError(PipelineError):
    """Any failure of a Gemini text call; the pipeline answers it with fallback concepts."""


def parse_json_reply(text: str) -> Any:
    """Parse a JSON object or array from a model reply, tolerating code fences and surrounding prose."""
    text = _FENCE.sub("", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if starts:
        start = min(starts)
        end = text.rfind("}" if text[start] == "{" else "]")
        if end > start:
            return json.loads(text[start:end + 1])
    raise ValueError("no JSON value in reply")


async def generate_json(
    client: genai.Client, model: str, instructions: str, contents: list[str | types.Part]
) -> Any:
    """Gemini call in JSON mode, returning the parsed JSON value (object or array)."""
    try:
        response = await client.aio.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=instructions, response_mime_type="application/json"
            ),
        )
        text = response.text or ""
        if not text.strip():
            raise TextServiceError("The AI service returned no usable response.")
        return parse_json_reply(text)
    except TextServiceError:
        raise
    except Exception as exc:
        # API errors (400/403/429/5xx), timeouts, connection errors and invalid JSON all surface as one type.
        raise TextServiceError(f"Text service call failed: {type(exc).__name__}: {exc}") from exc