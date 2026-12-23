from base64 import b64encode
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import MAX_UPLOAD_MB

MAX_IMAGE_PIXELS = 24_000_000
FORMATS = ("JPEG", "PNG", "WEBP")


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
