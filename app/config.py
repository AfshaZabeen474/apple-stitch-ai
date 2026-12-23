import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
STATIC_DIR = PROJECT_ROOT / "static"
MAX_FABRICS = 3
MAX_UPLOAD_MB = 10


def _setting(name: str) -> str | None:
    """Read a setting from Streamlit secrets (Cloud), falling back to the environment / local .env."""
    try:
        value = st.secrets.get(name)
    except FileNotFoundError:
        # No secrets.toml locally: st.secrets raises StreamlitSecretNotFoundError, a FileNotFoundError.
        value = None
    if value is None or not str(value).strip():
        value = os.getenv(name)
    return str(value).strip() if value and str(value).strip() else None


def load_config() -> tuple[str | None, str, str]:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = _setting("OPENAI_API_KEY")
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key
    return (
        api_key,
        _setting("OPENAI_STYLIST_MODEL") or "gpt-4o",
        _setting("OPENAI_IMAGE_MODEL") or "gpt-image-1",
    )


def load_prompt(name: str) -> str:
    return (APP_DIR / "prompts" / name).read_text(encoding="utf-8").strip()
