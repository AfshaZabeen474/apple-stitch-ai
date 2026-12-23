import sys
from pathlib import Path

# `streamlit run app/main.py` only puts app/ on sys.path; add the project root so `app.*` imports resolve.
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import asyncio
import logging
import re
from base64 import b64decode

import httpx
import streamlit as st
from openai import APIError, AsyncOpenAI
from pydantic import ValidationError

from app.config import MAX_FABRICS, MAX_UPLOAD_MB, Settings, load_config
from app.schemas import Fabric, PipelineError, RenderedConcept
from app.services.pipeline import create_looks
from app.utils.image_helpers import prepare_swatch
from app.utils.share_card import build_share_card
from app.utils.swatch_library import DEMO_COMBOS, PRESETS, PRESETS_BY_SLUG

logger = logging.getLogger(__name__)


def load_combo(slugs: tuple[str, ...]) -> None:
    for index in range(1, MAX_FABRICS + 1):
        st.session_state[f"preset_{index}"] = slugs[index - 1] if index <= len(slugs) else None
        st.session_state[f"hint_{index}"] = ""


async def generate_looks(settings: Settings, fabrics: list[Fabric]) -> list[RenderedConcept]:
    async with (
        AsyncOpenAI(api_key=settings.openai_api_key, timeout=180.0, max_retries=0) as client,
        httpx.AsyncClient(follow_redirects=True) as http,
    ):
        return await create_looks(client, http, settings, fabrics)


def main() -> None:
    st.set_page_config(page_title="Apple Stitch AI", page_icon=":material/checkroom:", layout="wide")
    st.caption("APPLE CUT PIECE CENTER")
    st.title("Apple Stitch AI")
    st.subheader("See what your fabrics could become.")
    st.write("Upload one to three swatch photos, or pick rolls from the shop library, to preview stitched outfit ideas.")

    st.markdown("**Quick demo combinations**")
    for column, (title, slugs) in zip(st.columns(len(DEMO_COMBOS)), DEMO_COMBOS, strict=True):
        column.button(title, on_click=load_combo, args=(slugs,), width="stretch")

    with st.form("swatches"):
        slots = []
        for index, tile in enumerate(st.columns(MAX_FABRICS), start=1):
            with tile:
                st.markdown(f"**Fabric {index}**")
                photo = st.file_uploader(
                    f"Fabric {index} photo",
                    type=["jpg", "jpeg", "png", "webp"],
                    max_upload_size=MAX_UPLOAD_MB,
                    label_visibility="collapsed",
                )
                preset = st.selectbox(
                    f"Fabric {index} shop roll",
                    [None, *(p.slug for p in PRESETS)],
                    format_func=lambda slug: "Or pick a shop roll…" if slug is None else PRESETS_BY_SLUG[slug].name,
                    key=f"preset_{index}",
                    label_visibility="collapsed",
                )
                hint = st.text_input(
                    f"Fabric {index} label",
                    placeholder="Optional: e.g. Katan silk",
                    max_chars=120,
                    key=f"hint_{index}",
                    label_visibility="collapsed",
                )
                slots.append((index, photo, preset, hint.strip()))
        st.caption(
            "An uploaded photo takes priority over a shop roll. Submitting sends the swatch photos "
            "and labels to OpenAI, and text outfit descriptions to Pollinations.ai for rendering. "
            "Upload fabric photos only."
        )
        submitted = st.form_submit_button("Style My Fabric", type="primary", width="stretch")

    if not submitted:
        return

    fabrics: list[Fabric] = []
    labels: dict[str, str] = {}
    for index, photo, preset, hint in slots:
        if photo is not None:
            raw = photo.getvalue()
        elif preset is not None:
            roll = PRESETS_BY_SLUG[preset]
            raw = roll.path.read_bytes()
            hint = hint or roll.hint
        else:
            continue
        try:
            image_data = prepare_swatch(raw)
        except ValueError as exc:
            st.error(f"Fabric {index}: {exc}")
            return
        fabric_id = f"fabric_{len(fabrics) + 1}"
        fabrics.append(Fabric(id=fabric_id, image_data=image_data, user_hint=hint))
        labels[fabric_id] = f"Fabric {index}" + (f" ({hint})" if hint else "")

    if not fabrics:
        st.warning("Add at least one fabric photo to get started.")
        return

    settings = load_config()
    if not settings.openai_api_key:
        st.error(
            "OPENAI_API_KEY is not set. Add it to the app's Secrets on Streamlit Cloud, "
            "or to the local .env file, before generating looks."
        )
        return
    if not settings.pollinations_api_key:
        st.info(
            "No POLLINATIONS_API_KEY is set, so images use the free Pollinations tier, which renders "
            "one image at a time. Some looks may show only their styling notes."
        )

    try:
        with st.spinner("Analyzing fabrics and rendering your looks. This can take a few minutes."):
            looks = asyncio.run(generate_looks(settings, fabrics))
    except PipelineError as exc:
        st.error(f"{exc} Try again with clear swatch photos.")
        return
    except APIError as exc:
        logger.warning("Styling request failed (%s).", type(exc).__name__)
        st.error("OpenAI could not complete the styling request. Check model access and billing, then retry.")
        return
    except ValidationError:
        logger.warning("OpenAI returned an invalid structured styling response.")
        st.error("The styling response was incomplete. Please try again.")
        return

    st.header("Your outfit concepts")
    st.caption("AI previews are illustrative. Confirm color, drape, and yardage before cutting.")
    swatches = [(labels[f.id], b64decode(f.image_data.split(",", 1)[1])) for f in fabrics]
    for number, (column, look) in enumerate(zip(st.columns(len(looks)), looks, strict=True), start=1):
        with column, st.container(border=True):
            st.caption(look.concept.category)
            st.subheader(look.concept.style_name)
            if look.image is not None:
                st.image(look.image, width="stretch")
            else:
                st.warning(look.error)
            st.markdown("**Why this works**")
            st.text(look.concept.why_it_works)
            st.markdown("**Fabric placement**")
            for fabric_id, placement in look.concept.fabric_mapping.items():
                st.text(f"{labels[fabric_id]}: {placement}")
            if look.image is not None:
                try:
                    card = build_share_card(look.image, look.concept.style_name, look.concept.category, swatches)
                except (OSError, ValueError):
                    logger.warning("Could not build share card for look %d.", number)
                    continue
                slug = re.sub(r"[^a-z0-9]+", "-", look.concept.style_name.lower()).strip("-") or f"look-{number}"
                st.download_button(
                    "Save for WhatsApp",
                    card,
                    file_name=f"apple-stitch-{slug[:60]}.jpg",
                    mime="image/jpeg",
                    on_click="ignore",
                    icon=":material/share:",
                    width="stretch",
                    key=f"share_{number}",
                )


if __name__ == "__main__":
    main()
