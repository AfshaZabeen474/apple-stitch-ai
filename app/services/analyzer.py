from app.schemas import Fabric
from app.utils.image_helpers import dominant_colors

MAX_HINT_CHARS = 60


def summarize_fabrics(fabrics: list[Fabric]) -> str:
    """Short text-only fabric summary (ID, label, swatch colors) for the text API.

    Swatch photos are never sent: base64 images blew past Pollinations' 16,000-character limit (HTTP 413).
    """
    parts = []
    for fabric in fabrics:
        hint = " ".join(fabric.user_hint.split())
        if len(hint) > MAX_HINT_CHARS:
            hint = hint[:MAX_HINT_CHARS].rsplit(" ", 1)[0]
        colors = dominant_colors(fabric.image_data)
        parts.append(f"{fabric.id} = {hint or 'unlabeled'}" + (f" ({', '.join(colors)})" if colors else ""))
    return "; ".join(parts)
