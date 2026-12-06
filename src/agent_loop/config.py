"""Settings read from environment variables or a local ``.env`` file."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_MAX_STEPS = 8


class ConfigError(Exception):
    """Raised when a required setting is missing or invalid."""


@dataclass(frozen=True, slots=True)
class Settings:
    groq_api_key: str
    model: str = DEFAULT_MODEL
    max_steps: int = DEFAULT_MAX_STEPS

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = True) -> Settings:
        if load_dotenv_file:
            load_dotenv()

        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise ConfigError(
                "GROQ_API_KEY is not set. Copy .env.example to .env and add your key "
                "from https://console.groq.com/keys."
            )

        model = os.getenv("GROQ_MODEL", "").strip() or DEFAULT_MODEL
        raw_steps = os.getenv("AGENT_MAX_STEPS", "").strip() or str(DEFAULT_MAX_STEPS)
        try:
            max_steps = int(raw_steps)
        except ValueError:
            raise ConfigError(
                f"AGENT_MAX_STEPS must be a whole number, got {raw_steps!r}."
            ) from None
        if max_steps < 1:
            raise ConfigError("AGENT_MAX_STEPS must be at least 1.")

        return cls(groq_api_key=api_key, model=model, max_steps=max_steps)
