"""Application configuration, model pricing, and prompt version registry."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FIXTURES_DIR = PROJECT_ROOT / "data" / "fixtures"
KB_DIR = FIXTURES_DIR / "kb"
INVOICES_DIR = FIXTURES_DIR / "invoices"
ERP_SEED_PATH = FIXTURES_DIR / "erp_seed.json"
SKILLS_DIR = PROJECT_ROOT / "skills"

PROMPT_VERSION = "v1.0"

# USD per 1M tokens (input, output). Unknown models return None (never counted as 0!).
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "mock": (0.0, 0.0),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    primary_provider: str = Field(default="openai")
    primary_model: str = Field(default="gpt-4o-mini")
    fallback_provider: str = Field(default="gemini")
    fallback_model: str = Field(default="gemini-2.5-flash")

    openai_api_key: str = Field(default="")
    gemini_api_key: str = Field(default="")
    anthropic_api_key: str = Field(default="")

    langfuse_public_key: str = Field(default="")
    langfuse_secret_key: str = Field(default="")
    langfuse_host: str = Field(default="https://cloud.langfuse.com")

    hitl_threshold_kzt: float = Field(default=200_000.0)
    max_agent_steps: int = Field(default=10)
    max_task_budget_usd: float = Field(default=0.10)
    llm_timeout_seconds: float = Field(default=30.0)

    runtime_dir: str = Field(default="data/runtime")
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)

    @property
    def runtime_path(self) -> Path:
        p = Path(self.runtime_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Return USD cost for known models, or None when model pricing is unknown (never 0)."""
    pricing = MODEL_PRICING_USD_PER_1M.get(model)
    if pricing is None:
        return None
    in_rate, out_rate = pricing
    return round((input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0, 8)


def get_settings() -> Settings:
    return Settings()
