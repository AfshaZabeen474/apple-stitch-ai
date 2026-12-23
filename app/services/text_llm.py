import json
from typing import Any, TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel

from app.schemas import PipelineError

T = TypeVar("T", bound=BaseModel)


class TextServiceError(PipelineError):
    """Any failure of a Pollinations text call; the pipeline answers it with fallback concepts."""


async def complete_json(
    client: AsyncOpenAI, model: str, instructions: str, content: str | list[dict[str, Any]], schema: type[T]
) -> T:
    """Chat-completions call returning JSON validated against `schema`.

    Pollinations' OpenAI-compatible endpoint supports JSON mode but not strict structured outputs,
    so the schema goes in the system prompt and the reply is validated here.
    """
    system = (
        f"{instructions}\n\nReply with a single JSON object only, no prose or code fences, "
        f"matching this JSON schema:\n{json.dumps(schema.model_json_schema())}"
    )
    try:
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
            response_format={"type": "json_object"},
        )
        text = (response.choices[0].message.content or "") if response.choices else ""
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start:
            raise TextServiceError("The AI service returned no usable response.")
        return schema.model_validate_json(text[start:end + 1])
    except TextServiceError:
        raise
    except Exception as exc:
        # APIStatusError (400/413/429/5xx), timeouts, connection errors and invalid JSON all surface as one type.
        raise TextServiceError(f"Text service call failed: {type(exc).__name__}") from exc
