from base64 import b64decode
from io import BytesIO

from google.genai import types
from PIL import Image

from app.schemas import Fabric

MAX_HINT_CHARS = 60
MAX_PHOTO_PX = 768
JPEG_QUALITY = 85


def fabric_label(fabric: Fabric) -> str:
    hint = " ".join(fabric.user_hint.split())
    if len(hint) > MAX_HINT_CHARS:
        hint = hint[:MAX_HINT_CHARS].rsplit(" ", 1)[0]
    return hint


def fabric_photo(fabric: Fabric) -> Image.Image | None:
    """The swatch as an RGB PIL image no larger than 768 px, or None if the fabric has no readable photo."""
    try:
        with Image.open(BytesIO(b64decode(fabric.image_data.split(",", 1)[-1]))) as source:
            image = source.convert("RGB")
    except (ValueError, OSError, Image.DecompressionBombError):
        return None
    image.thumbnail((MAX_PHOTO_PX, MAX_PHOTO_PX), Image.Resampling.LANCZOS)
    return image


def photo_part(image: Image.Image) -> types.Part:
    """A JPEG part; the SDK would otherwise re-encode PIL images as much larger PNGs."""
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return types.Part.from_bytes(data=buffer.getvalue(), mime_type="image/jpeg")


def fabric_photos(fabrics: list[Fabric]) -> list[Image.Image]:
    """Swatch photos as PIL images (max 768 px) in fabric order; fabrics without a readable photo are skipped."""
    return [image for image in map(fabric_photo, fabrics) if image is not None]


def fabric_names(fabrics: list[Fabric]) -> str:
    return "; ".join(f"{fabric.id} = {fabric_label(fabric) or 'unlabeled'}" for fabric in fabrics)


def styling_contents(fabrics: list[Fabric], request: str) -> list[str | types.Part]:
    """The request text, then each fabric's ID and label followed by its compressed photo."""
    contents: list[str | types.Part] = [request]
    for fabric in fabrics:
        image = fabric_photo(fabric)
        if image is not None:
            contents += [f"Photo of {fabric.id} ({fabric_label(fabric) or 'unlabeled'}):", photo_part(image)]
    return contents