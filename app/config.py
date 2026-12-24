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

__all__ = [
    "APP_DIR",
    "MAX_FABRICS",
    "MAX_UPLOAD_MB",
    "MISSING_KEY_MESSAGE",
    "PROJECT_ROOT",
    "STATIC_DIR",
    "TEXT_BASE_URL",
    "Settings",
    "load_config",
    "load_prompt",
]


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
    "HF_TOKEN is not set, so looks will render on the free Pollinations.ai service, which can be slower. "
    "Add HF_TOKEN to Secrets on Streamlit Cloud or to your local .env file."
)


@dataclass(frozen=True)
class Settings:
    api_key: str | None = None  # Pollinations key (optional; text and image calls also work anonymously).
    hf_token: str | None = None  # Hugging Face token for FLUX.1-schnell; without it images use Pollinations.
    text_model: str = "openai"
    max_fabrics: int = MAX_FABRICS
    max_upload_mb: int = MAX_UPLOAD_MB


def load_config() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    keys = {name: _setting(name) for name in ("POLLINATIONS_API_KEY", "HF_TOKEN")}
    for name, value in keys.items():
        if value:
            os.environ[name] = value
    return Settings(api_key=keys["POLLINATIONS_API_KEY"], hf_token=keys["HF_TOKEN"])


def load_prompt(name: str) -> str:
    return (APP_DIR / "prompts" / name).read_text(encoding="utf-8").strip()
