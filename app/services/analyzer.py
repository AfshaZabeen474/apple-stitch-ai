import json
from typing import Any

from openai import AsyncOpenAI

from app.config import load_prompt
from app.schemas import Fabric, FabricAnalysis, PipelineError
from app.services.text_llm import complete_json


async def analyze_fabrics(
    client: AsyncOpenAI, model: str, fabrics: list[Fabric]
) -> FabricAnalysis:
    content: list[dict[str, Any]] = []
    for fabric in fabrics:
        content.extend([
            {
                "type": "text",
                "text": json.dumps({"id": fabric.id, "user_hint": fabric.user_hint}),
            },
            {"type": "image_url", "image_url": {"url": fabric.image_data, "detail": "high"}},
        ])

    analysis = await complete_json(client, model, load_prompt("fabric_analysis.txt"), content, FabricAnalysis)
    if sorted(item.id for item in analysis.fabrics) != sorted(f.id for f in fabrics):
        raise PipelineError("Fabric analysis did not match the uploaded swatches.")
    return analysis
