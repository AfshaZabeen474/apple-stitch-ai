import json
import re
from typing import Any

from openai import AsyncOpenAI

from app.schemas import PipelineError

_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


class TextServiceError(PipelineError):
    """Any failure of a Pollinations text call; the pipeline answers it with fallback concepts."""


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


async def complete_json(client: AsyncOpenAI, model: str, instructions: str, content: str) -> Any:
    """Chat-completions call in JSON mode, returning the parsed JSON value (object or array).

    Pollinations' OpenAI-compatible endpoint supports JSON mode but not strict structured outputs,
    so callers describe the expected shape in `instructions` and validate the result themselves.
    """
    system = f"{instructions}\n\nReply with JSON only, no prose or code fences."
    try:
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
            response_format={"type": "json_object"},
        )
        text = (response.choices[0].message.content or "") if response.choices else ""
        if not text.strip():
            raise TextServiceError("The AI service returned no usable response.")
        return parse_json_reply(text)
    except TextServiceError:
        raise
    except Exception as exc:
        # APIStatusError (400/413/429/5xx), timeouts, connection errors and invalid JSON all surface as one type.
        raise TextServiceError(f"Text service call failed: {type(exc).__name__}") from exc
