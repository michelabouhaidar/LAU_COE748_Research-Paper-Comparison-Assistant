"""Validated application settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_DIMENSIONS = [
    "research problem",
    "methodology",
    "experimental setup",
    "findings",
    "limitations",
    "comparability",
]


REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = REPO_ROOT / ".env"


class Settings(BaseSettings):
    """Application settings read from the environment and .env, with validated limits."""
    model_config = SettingsConfigDict(env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore")

    llm_provider: str = "google_genai"
    llm_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    data_dir: Path = Path("data")

    max_papers: int = Field(5, ge=2)
    max_file_mb: float = Field(20, gt=0)
    max_pages: int = Field(60, gt=0)
    chunk_chars: int = Field(1800, gt=0)
    chunk_overlap: int = Field(250, ge=0)
    retrieval_k: int = Field(4, ge=1, le=8)
    max_tool_rounds: int = Field(3, ge=1)
    max_revisions: int = Field(2, ge=0)
    max_llm_calls: int = Field(40, ge=1)

    # At most two counted retries for transient provider errors.
    transient_retries: int = Field(2, ge=0)

    @model_validator(mode="after")
    def _check_overlap(self) -> "Settings":
        """Reject an overlap not smaller than the chunk size and make DATA_DIR absolute."""
        if self.chunk_overlap >= self.chunk_chars:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_CHARS")
        if not self.data_dir.is_absolute():  # relative paths are relative to the repo root
            self.data_dir = REPO_ROOT / self.data_dir
        return self

    @property
    def max_file_bytes(self) -> int:
        """Maximum upload size in bytes."""
        return int(self.max_file_mb * 1024 * 1024)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the settings, loaded once per process."""
    return Settings()
