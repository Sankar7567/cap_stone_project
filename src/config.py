"""Environment configuration, model catalog, and reference pricing."""

from __future__ import annotations

import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# The Llama IDs in the original course handout were retired in 2026.
# These current IDs keep a fresh setup working against the supported API.
MODEL_CATALOG: dict[str, dict[str, dict[str, Any]]] = {
    "groq": {
        "openai/gpt-oss-20b": {
            "label": "GPT-OSS 20B",
            "context_window": 131_072,
            "default_max_tokens": 512,
            "input_usd_per_million": 0.17,
            "output_usd_per_million": 0.36,
        },
        "openai/gpt-oss-120b": {
            "label": "GPT-OSS 120B",
            "context_window": 131_072,
            "default_max_tokens": 512,
            "input_usd_per_million": 0.33,
            "output_usd_per_million": 0.71,
        },
    },
    "gemini": {
        "gemini-3.7-flash": {
            "label": "Gemini 3.7 Flash",
            "context_window": 1_048_576,
            "default_max_tokens": 512,
            "input_usd_per_million": 0.75,
            "output_usd_per_million": 3.75,
        },
        "gemini-3.1-flash-lite": {
            "label": "Gemini 3.1 Flash-Lite",
            "context_window": 1_048_576,
            "default_max_tokens": 512,
            "input_usd_per_million": 0.25,
            "output_usd_per_million": 1.50,
        },
    },
    "mock": {
        "mock-chat": {
            "label": "Offline Mock Demo",
            "context_window": 50_000,
            "default_max_tokens": 512,
            "input_usd_per_million": 0.0,
            "output_usd_per_million": 0.0,
        }
    },
}


def load_environment(env_path: str | Path | None = None) -> None:
    """Load a local .env without replacing values already set by the host."""
    path = Path(env_path) if env_path else PROJECT_ROOT / ".env"
    load_dotenv(dotenv_path=path, override=False)


def get_api_key(provider: str, override: str | None = None) -> str | None:
    """Resolve a one-time caller override first, then the matching environment value."""
    if override and override.strip():
        return override.strip()
    name = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}.get(provider)
    if not name:
        return None
    load_environment()
    value = os.getenv(name)
    return value.strip() if value and value.strip() else None


def get_model_info(provider: str, model: str) -> dict[str, Any]:
    """Return catalog metadata, falling back to neutral prices for unknown IDs."""
    info = MODEL_CATALOG.get(provider, {}).get(model)
    if info:
        result = dict(info)
        # Google's published Gemini 3.7 Flash per-token rates change on 2027-01-01.
        if provider == "gemini" and model == "gemini-3.7-flash" and datetime.now(timezone.utc).date() >= date(2027, 1, 1):
            result["input_usd_per_million"] = 1.50
            result["output_usd_per_million"] = 7.50
        return result
    return {
        "label": model,
        "context_window": 32_000,
        "default_max_tokens": 512,
        "input_usd_per_million": 0.0,
        "output_usd_per_million": 0.0,
    }


load_environment()
