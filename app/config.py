import os
from pathlib import Path

from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
STATIC_DIR = PROJECT_ROOT / "static"
MAX_FABRICS = 3
MAX_UPLOAD_MB = 10


def load_config() -> tuple[str | None, str, str]:
    load_dotenv(PROJECT_ROOT / ".env")
    return (
        os.getenv("OPENAI_API_KEY"),
        os.getenv("OPENAI_STYLIST_MODEL", "gpt-4o"),
        os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1"),
    )


def load_prompt(name: str) -> str:
    return (APP_DIR / "prompts" / name).read_text(encoding="utf-8").strip()
