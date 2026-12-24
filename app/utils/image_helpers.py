from base64 import b64decode, b64encode
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import MAX_UPLOAD_MB

MAX_IMAGE_PIXELS = 24_000_000
FORMATS = ("JPEG", "PNG", "WEBP")

NAMED_COLORS = {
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


def dominant_colors(image_data: str, limit: int = 2, min_share: float = 0.15) -> list[str]:
    """Name the main colors of a prepared swatch data URL, most prominent first."""
    try:
        raw = b64decode(image_data.split(",", 1)[-1])
        with Image.open(BytesIO(raw)) as image:
            small = image.convert("RGB").resize((48, 48))
    except (ValueError, OSError, Image.DecompressionBombError):
        return []
    palette = small.quantize(colors=4)
    rgb = palette.getpalette() or []
    total = small.width * small.height
    names: list[str] = []
    for count, index in sorted(palette.getcolors() or [], reverse=True):
        if names and count / total < min_share:
            break
        r, g, b = rgb[index * 3:index * 3 + 3]
        name = min(NAMED_COLORS, key=lambda n: sum((c - t) ** 2 for c, t in zip((r, g, b), NAMED_COLORS[n])))
        if name not in names:
            names.append(name)
        if len(names) == limit:
            break
    return names


def prepare_swatch(raw: bytes) -> str:
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"Swatch photos must be at most {MAX_UPLOAD_MB} MB.")

    try:
        with Image.open(BytesIO(raw), formats=FORMATS) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ValueError("Swatch photos must be at most 24 megapixels.")
            if getattr(source, "is_animated", False):
                raise ValueError("Upload a still swatch photo, not an animation.")
            image = ImageOps.exif_transpose(source)
            image.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
            rgba = image.convert("RGBA")
            opaque = Image.new("RGB", rgba.size, "white")
            opaque.paste(rgba, mask=rgba.getchannel("A"))
            buffer = BytesIO()
            opaque.save(buffer, format="JPEG", quality=92)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Choose a readable JPEG, PNG, or WebP swatch photo.") from exc

    return "data:image/jpeg;base64," + b64encode(buffer.getvalue()).decode("ascii")
