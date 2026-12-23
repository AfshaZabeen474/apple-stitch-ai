import json

from openai import AsyncOpenAI
from openai.types.responses import ResponseInputContentParam

from app.config import load_prompt
from app.schemas import Fabric, FabricAnalysis, PipelineError


async def analyze_fabrics(
    client: AsyncOpenAI, model: str, fabrics: list[Fabric]
) -> FabricAnalysis:
    content: list[ResponseInputContentParam] = []
    for fabric in fabrics:
        content.extend([
            {
                "type": "input_text",
                "text": json.dumps({"id": fabric.id, "user_hint": fabric.user_hint}),
            },
            {"type": "input_image", "image_url": fabric.image_data, "detail": "high"},
        ])

    response = await client.responses.parse(
        model=model,
        instructions=load_prompt("fabric_analysis.txt"),
        input=[{"role": "user", "content": content}],
        text_format=FabricAnalysis,
        store=False,
    )
    analysis = response.output_parsed
    if analysis is None:
        raise PipelineError("Fabric analysis returned no usable observations.")
    if sorted(item.id for item in analysis.fabrics) != sorted(f.id for f in fabrics):
        raise PipelineError("Fabric analysis did not match the uploaded swatches.")
    return analysis
