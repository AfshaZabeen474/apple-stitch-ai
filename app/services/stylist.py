import json
import logging
from typing import Any

from google import genai
from pydantic import ValidationError

from app.config import load_prompt
from app.schemas import Concept, Fabric, PipelineError, StylistDraft, StylistDrafts
from app.services.analyzer import fabric_names, styling_contents
from app.services.fallback import get_fallback_concepts
from app.services.text_llm import generate_json

logger = logging.getLogger(__name__)

CONCEPT_COUNT = 3
LIST_KEYS = ("concepts", "outfits", "looks")


def stylist_request(fabrics: list[Fabric]) -> str:
    return (
        f"Fabrics: {fabric_names(fabrics)}. Their photos follow in the same order. "
        "Suggest 3 distinct Indian ethnic stitched outfits in valid JSON format. "
        "Return EXACTLY 3 concepts in a JSON object with key 'concepts'."
    )


def _concept_list(reply: Any) -> list[Any]:
    if isinstance(reply, list):
        return reply
    if isinstance(reply, dict):
        for key in LIST_KEYS:
            if isinstance(reply.get(key), list):
                return reply[key]
    return []


def _to_concept(raw: Any, expected_ids: list[str]) -> Concept | None:
    """A validated concept, or None if the item is malformed, incomplete, or doesn't map every fabric once."""
    try:
        draft = StylistDraft.model_validate(raw)
    except ValidationError:
        return None
    if sorted(p.fabric_id for p in draft.fabric_mapping) != expected_ids:
        return None
    if not all(value.strip() for value in (
        draft.style_name, draft.category, draft.why_it_works, draft.image_prompt,
        *(placement.garment_parts for placement in draft.fabric_mapping),
    )):
        return None
    return Concept(
        style_name=draft.style_name.strip(),
        category=draft.category.strip(),
        fabric_mapping={p.fabric_id: p.garment_parts for p in draft.fabric_mapping},
        why_it_works=draft.why_it_works,
        image_prompt=draft.image_prompt,
    )


async def style_fabrics(client: genai.Client, model: str, fabrics: list[Fabric]) -> list[Concept]:
    instructions = (
        f"{load_prompt('stylist_engine.txt')}\n\nThe JSON object must match this JSON schema:\n"
        f"{json.dumps(StylistDrafts.model_json_schema())}"
    )
    contents = styling_contents(fabrics, stylist_request(fabrics))
    items = _concept_list(await generate_json(client, model, instructions, contents))

    expected_ids = sorted(fabric.id for fabric in fabrics)
    concepts: list[Concept] = []
    names: set[str] = set()
    for item in items:
        concept = _to_concept(item, expected_ids)
        if concept is None or concept.style_name.casefold() in names:
            continue
        names.add(concept.style_name.casefold())
        concepts.append(concept)
    logger.info("Stylist returned %d concepts, %d valid.", len(items), len(concepts))

    if not concepts:
        raise PipelineError("The stylist returned no valid outfit concepts.")
    concepts = concepts[:CONCEPT_COUNT]
    if len(concepts) < CONCEPT_COUNT:
        fillers = [c for c in get_fallback_concepts(fabrics) if c.style_name.casefold() not in names]
        logger.info("Filling %d of %d looks with house concepts.", CONCEPT_COUNT - len(concepts), CONCEPT_COUNT)
        concepts += fillers[:CONCEPT_COUNT - len(concepts)]
    return concepts
