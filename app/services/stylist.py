from openai import AsyncOpenAI

from app.config import load_prompt
from app.schemas import Concept, Fabric, PipelineError, StylistDrafts
from app.services.analyzer import summarize_fabrics
from app.services.text_llm import complete_json


def stylist_request(fabrics: list[Fabric]) -> str:
    return (
        f"Fabrics: {summarize_fabrics(fabrics)}. "
        "Suggest 3 distinct Indian ethnic stitched outfits in valid JSON format."
    )


async def style_fabrics(client: AsyncOpenAI, model: str, fabrics: list[Fabric]) -> list[Concept]:
    drafts = await complete_json(
        client, model, load_prompt("stylist_engine.txt"), stylist_request(fabrics), StylistDrafts
    )
    if not 2 <= len(drafts.concepts) <= 3:
        raise PipelineError("The stylist did not return 2 or 3 outfit concepts.")

    expected_ids = sorted(fabric.id for fabric in fabrics)
    concepts = []
    names: set[str] = set()
    for draft in drafts.concepts:
        if sorted(p.fabric_id for p in draft.fabric_mapping) != expected_ids:
            raise PipelineError("A stylist concept did not map each uploaded fabric exactly once.")
        name = draft.style_name.strip().casefold()
        if name in names:
            raise PipelineError("The stylist returned duplicate outfit names.")
        names.add(name)
        if not all(value.strip() for value in (
            draft.style_name, draft.category, draft.why_it_works, draft.image_prompt,
            *(placement.garment_parts for placement in draft.fabric_mapping),
        )):
            raise PipelineError("The stylist returned an incomplete outfit concept.")
        concepts.append(Concept(
            style_name=draft.style_name,
            category=draft.category,
            fabric_mapping={p.fabric_id: p.garment_parts for p in draft.fabric_mapping},
            why_it_works=draft.why_it_works,
            image_prompt=draft.image_prompt,
        ))
    return concepts
