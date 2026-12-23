"""House outfit concepts used when the text styling service is unavailable."""

import re
from base64 import b64decode
from io import BytesIO

from PIL import Image

from app.schemas import Concept, Fabric

_COLORS = {
    "black": (20, 20, 20), "charcoal grey": (70, 70, 75), "silver grey": (170, 170, 175),
    "ivory": (240, 234, 214), "white": (250, 250, 250), "beige": (215, 195, 160),
    "gold": (205, 165, 60), "mustard yellow": (215, 175, 40), "lemon yellow": (245, 230, 90),
    "orange": (235, 130, 40), "rust": (170, 80, 40), "brown": (110, 70, 40),
    "red": (200, 30, 40), "maroon": (110, 20, 35), "rani pink": (215, 40, 120),
    "blush pink": (240, 185, 190), "peach": (245, 180, 140), "purple": (110, 50, 140),
    "lavender": (180, 160, 215), "navy blue": (25, 35, 90), "royal blue": (40, 80, 190),
    "sky blue": (135, 195, 235), "teal": (20, 120, 120), "emerald green": (20, 130, 70),
    "bottle green": (20, 75, 45), "olive green": (110, 115, 50), "mint green": (165, 220, 185),
}

_COLOR_WORDS = {name.split()[-1] for name in _COLORS} | {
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


def _dominant_color(image_data: str) -> str:
    try:
        raw = b64decode(image_data.split(",", 1)[-1])
        with Image.open(BytesIO(raw)) as image:
            small = image.convert("RGB").resize((48, 48))
    except (ValueError, OSError, Image.DecompressionBombError):
        return ""
    palette = small.quantize(colors=4)
    _, index = max(palette.getcolors())
    r, g, b = palette.getpalette()[index * 3:index * 3 + 3]
    return min(_COLORS, key=lambda name: sum((c - t) ** 2 for c, t in zip((r, g, b), _COLORS[name])))


def _describe(fabric: Fabric, number: int) -> str:
    hint = fabric.user_hint.strip()
    if hint and _COLOR_WORDS & set(re.findall(r"[a-z]+", hint.lower())):
        return hint
    color = _dominant_color(fabric.image_data)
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
                "Professional full-length studio catalog photograph of an adult Indian woman model wearing "
                f"{look['silhouette']}. Fabrics: {details}. Natural drape, true-to-fabric colors and texture, "
                "soft boutique lighting, plain light backdrop, minimal jewelry."
            ),
        ))
    return concepts
