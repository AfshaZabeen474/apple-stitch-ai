"""House outfit concepts used when the text styling service is unavailable."""

import re

from app.schemas import Concept, Fabric
from app.utils.image_helpers import NAMED_COLORS, dominant_colors

_COLOR_WORDS = {name.split()[-1] for name in NAMED_COLORS} | {
    "silver", "cream", "golden", "navy", "magenta", "wine", "mauve", "indigo", "turquoise", "coral",
    "copper", "mustard", "fuchsia", "multicolor", "multicolour",
}

# Garment parts per concept, keyed by how many fabrics were supplied (fabric_1, fabric_2, fabric_3 in order).
_LOOKS = (
    {
        "style_name": "A-Line Embroidered Kurti Suit",
        "category": "Classic Ethnic",
        "silhouette": "a knee-length A-line kurti with a softly embroidered yoke, straight pants and a light dupatta",
        "why": "A clean A-line cut lets {main} lead the look and suits everyday and office wear{rest}.",
        "parts": {
            1: ("A-line kurti with embroidered yoke, straight pants and dupatta",),
            2: ("A-line kurti with embroidered yoke", "Straight pants and dupatta"),
            3: ("A-line kurti with embroidered yoke", "Straight pants", "Dupatta"),
        },
    },
    {
        "style_name": "Festive Anarkali with Draped Dupatta",
        "category": "Ethnic Festive",
        "silhouette": "a flared floor-length Anarkali with fitted sleeves, churidar and a dupatta draped over one shoulder",
        "why": "The flared Anarkali shows off the full width and fall of {main} for weddings and festive evenings{rest}.",
        "parts": {
            1: ("Flared Anarkali, churidar and draped dupatta",),
            2: ("Flared Anarkali body and sleeves", "Churidar and draped dupatta"),
            3: ("Flared Anarkali body and sleeves", "Churidar and sleeve cuffs", "Draped dupatta"),
        },
    },
    {
        "style_name": "Contemporary Indo-Western Coord Set",
        "category": "Indo-Western Fusion",
        "silhouette": "a structured cropped top with wide-leg palazzo pants and an optional open-front layer",
        "why": "A coord set gives {main} a modern, easy-to-wear shape for parties and travel{rest}.",
        "parts": {
            1: ("Cropped top and wide-leg palazzo pants",),
            2: ("Structured cropped top", "Wide-leg palazzo pants"),
            3: ("Structured cropped top", "Wide-leg palazzo pants", "Open-front jacket"),
        },
    },
)


def _describe(fabric: Fabric, number: int) -> str:
    hint = fabric.user_hint.strip()
    if hint and _COLOR_WORDS & set(re.findall(r"[a-z]+", hint.lower())):
        return hint
    color = next(iter(dominant_colors(fabric.image_data, limit=1)), "")
    if hint:
        return f"{color} {hint}" if color else hint
    return f"{color} fabric" if color else f"fabric {number}"


def get_fallback_concepts(fabrics: list[Fabric]) -> list[Concept]:
    names = [_describe(fabric, number) for number, fabric in enumerate(fabrics, start=1)]
    concepts = []
    for look in _LOOKS:
        parts = look["parts"][len(fabrics)]
        rest = "" if len(names) == 1 else ", while " + " and ".join(names[1:]) + " add contrast and balance"
        details = "; ".join(f"{part.lower()} in {name}" for part, name in zip(parts, names))
        concepts.append(Concept(
            style_name=look["style_name"],
            category=look["category"],
            fabric_mapping={fabric.id: part for fabric, part in zip(fabrics, parts)},
            why_it_works=look["why"].format(main=names[0], rest=rest),
            image_prompt=(
                f"{look['silhouette']}, with {details}; natural drape, true-to-fabric colors and texture, "
                "minimal jewelry, plain light backdrop"
            ),
        ))
    return concepts
