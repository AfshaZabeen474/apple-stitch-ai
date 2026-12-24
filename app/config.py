import logging
import os
from dataclasses import dataclass
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
STATIC_DIR = PROJECT_ROOT / "static"
MAX_FABRICS = 3
MAX_UPLOAD_MB = 10
DEFAULT_IMAGE_MODEL = "gemini-2.5-flash-image"
DEFAULT_TEXT_MODEL = "gemini-2.5-flash"

__all__ = [
    "APP_DIR",
    "DEFAULT_IMAGE_MODEL",
    "DEFAULT_TEXT_MODEL",
    "MAX_FABRICS",
    "MAX_UPLOAD_MB",
    "MISSING_KEY_MESSAGE",
    "PROJECT_ROOT",
    "STATIC_DIR",
    "Settings",
    "load_config",
    "load_prompt",
]

MISSING_KEY_MESSAGE = (
    "GEMINI_API_KEY is not set, so the app will use its house designs and the backup image services, "
    "which look less realistic. Add GEMINI_API_KEY to Secrets on Streamlit Cloud or to your local .env file."
)


def _clean(value: object) -> str | None:
    """Strip surrounding spaces and quotes, which are easy to paste into Secrets or .env by mistake."""
    text = str(value).strip().strip("\"'").strip() if value is not None else ""
    return text or None


def _setting(name: str) -> str | None:
    """Read a setting from Streamlit secrets (Cloud), falling back to the environment / local .env."""
    try:
        value = _clean(st.secrets.get(name))
    except FileNotFoundError:
        # No secrets.toml locally: st.secrets raises StreamlitSecretNotFoundError, a FileNotFoundError.
        value = None
    return value or _clean(os.getenv(name))


@dataclass(frozen=True)
class Settings:
    api_key: str | None = None  # GEMINI_API_KEY; without it the app uses house concepts and backup image services.
    image_model: str = DEFAULT_IMAGE_MODEL
    text_model: str = DEFAULT_TEXT_MODEL
    cloudflare_account_id: str | None = None
    cloudflare_api_token: str | None = None
    pollinations_api_key: str | None = None  # Optional; Pollinations images also work anonymously.
    max_fabrics: int = MAX_FABRICS
    max_upload_mb: int = MAX_UPLOAD_MB

    @property
    def cloudflare(self) -> tuple[str, str] | None:
        if self.cloudflare_account_id and self.cloudflare_api_token:
            return self.cloudflare_account_id, self.cloudflare_api_token
        return None


SECRET_NAMES = ("GEMINI_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "POLLINATIONS_API_KEY")


def load_config() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    keys = {name: _setting(name) for name in SECRET_NAMES}
    for name, value in keys.items():
        if value:
            os.environ[name] = value
    # Only whether each key is present is logged, never its value.
    logger.info("Keys configured: %s", ", ".join(f"{name}={bool(value)}" for name, value in keys.items()))
    return Settings(
        api_key=keys["GEMINI_API_KEY"],
        image_model=_setting("GEMINI_IMAGE_MODEL") or DEFAULT_IMAGE_MODEL,
        text_model=_setting("GEMINI_TEXT_MODEL") or DEFAULT_TEXT_MODEL,
        cloudflare_account_id=keys["CLOUDFLARE_ACCOUNT_ID"],
        cloudflare_api_token=keys["CLOUDFLARE_API_TOKEN"],
        pollinations_api_key=keys["POLLINATIONS_API_KEY"],
    )


def load_prompt(name: str) -> str:
    return (APP_DIR / "prompts" / name).read_text(encoding="utf-8").strip()