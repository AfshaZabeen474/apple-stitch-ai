import asyncio
import logging
from base64 import b64decode
from binascii import Error as Base64Error

from openai import APIError, AsyncOpenAI

from app.schemas import Concept, Fabric, RenderedConcept

logger = logging.getLogger(__name__)


async def render_concepts(
    client: AsyncOpenAI, model: str, fabrics: list[Fabric], concepts: list[Concept]
) -> list[RenderedConcept]:
    swatches = [
        (f"{fabric.id}.jpg", b64decode(fabric.image_data.split(",", 1)[1]), "image/jpeg")
        for fabric in fabrics
    ]

    async def render(concept: Concept) -> RenderedConcept:
        mapping = "\n".join(
            f"Reference image {index} ({fabric.id}): {concept.fabric_mapping[fabric.id]}"
            for index, fabric in enumerate(fabrics, start=1)
        )
        prompt = (
            f"{concept.image_prompt}\n\nUse these reference photos as fabric swatches, "
            f"not backgrounds. Follow this placement exactly:\n{mapping}\n"
            "Preserve the visible colors, motifs, textures, and borders. "
            "Return one full-length studio catalog photo, not a collage or swatch board."
        )
        try:
            result = await client.images.edit(
                model=model,
                image=swatches,
                prompt=prompt,
                input_fidelity="high",
                quality="high",
                size="1024x1536",
            )
        except APIError as exc:
            logger.warning("Image request failed (%s).", type(exc).__name__)
            return RenderedConcept(concept, None, "The image service could not render this look.")

        encoded = result.data[0].b64_json if result.data else None
        if encoded:
            try:
                return RenderedConcept(concept, b64decode(encoded, validate=True))
            except Base64Error:
                logger.warning("Image service returned invalid base64 data.")
        else:
            logger.warning("Image service returned no picture.")
        return RenderedConcept(concept, None, "The image service did not return a usable picture.")

    return await asyncio.gather(*(render(concept) for concept in concepts))
