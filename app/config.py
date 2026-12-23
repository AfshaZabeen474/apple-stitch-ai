import os
from dataclasses import dataclass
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


TEXT_BASE_URL = "https://text.pollinations.ai/openai/v1"
MISSING_KEY_MESSAGE = (
    "POLLINATIONS_API_KEY is not set. Add it to the app's Secrets on Streamlit Cloud, "
    "or to the local .env file, before generating looks."
)


@dataclass(frozen=True)
class Settings:
    pollinations_api_key: str | None
    text_model: str
    image_model: str


def load_config() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = _setting("POLLINATIONS_API_KEY")
    if api_key:
        os.environ["POLLINATIONS_API_KEY"] = api_key
    return Settings(
        pollinations_api_key=api_key,
        text_model=_setting("POLLINATIONS_TEXT_MODEL") or "openai",
        image_model=_setting("POLLINATIONS_MODEL") or "flux",
    )


def load_prompt(name: str) -> str:
    return (APP_DIR / "prompts" / name).read_text(encoding="utf-8").strip()
