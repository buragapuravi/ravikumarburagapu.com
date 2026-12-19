"""
Configuration for the Medical Evidence Assistant.

Reads settings from a .env file at the project root, then falls back to
environment variables. All paths are resolved relative to the project root
so the app works regardless of where it is launched from.

Author: Ravikumar Buragapu
"""

import os
from dataclasses import dataclass
from pathlib import Path

# Project root is two levels up from this file (app/config.py -> app/ -> project root)
ROOT = Path(__file__).resolve().parents[1]


def _load_env(path: Path) -> None:
    """Parse a simple KEY=VALUE .env file and populate os.environ.

    Only sets values that are not already present, so environment variables
    always take precedence over the .env file.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'\"")  # remove optional surrounding quotes
        if key:
            os.environ.setdefault(key, value)


_load_env(ROOT / ".env")

# Keep models offline once they have been downloaded to the local HuggingFace cache.
# Remove these two lines if you want the app to check for model updates on startup.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _resolve_path(env_key: str, default: str) -> Path:
    """Return an absolute Path, treating relative values as relative to ROOT."""
    raw = os.getenv(env_key, default)
    p = Path(raw)
    return p if p.is_absolute() else ROOT / p


@dataclass(frozen=True)
class Config:
    """All tuneable settings in one place.

    Most of these have sensible defaults so you only need to set the ones that
    differ from your environment.  See .env.example for a minimal configuration.
    """

    # --- Paths ---
    chroma_path: Path = _resolve_path("CHROMA_PATH", "data/index/chroma")
    collection:  str  = os.getenv("CHROMA_COLLECTION", "medical_evidence")
    demo_dir:    Path = _resolve_path("DEMO_DATA_DIR", "data/demo")
    raw_dir:     Path = _resolve_path("RAW_DATA_DIR",  "data/raw")
    manifest:    Path = _resolve_path("MANIFEST_PATH", "data/index/ingestion-manifest.json")

    # --- Embedding model ---
    # all-MiniLM-L6-v2 is a good balance of speed and accuracy for biomedical text.
    # Switch to pritamdeka/S-PubMedBert-MS-MARCO for better clinical domain performance.
    embedding_model:  str = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    embedding_device: str = os.getenv("EMBEDDING_DEVICE", "cpu")

    # --- Retrieval ---
    dense_top_k:   int = int(os.getenv("DENSE_TOP_K",   "12"))
    lexical_top_k: int = int(os.getenv("LEXICAL_TOP_K", "12"))
    final_top_k:   int = int(os.getenv("FINAL_TOP_K",   "6"))

    # --- Evidence quality gates ---
    # Keep these low for a demo; tighten them for production use.
    min_score:    float = float(os.getenv("MIN_SCORE",    "0.08"))
    min_coverage: float = float(os.getenv("MIN_COVERAGE", "0.15"))

    # How old (in days) an official guideline source is allowed to be before the
    # system refuses to answer drug-dosing questions.
    max_guideline_age_days: int = int(os.getenv("MAX_GUIDELINE_AGE_DAYS", "365"))

    # --- LLM (optional) ---
    # Set LLM_PROVIDER=ollama (or openai-compatible) to enable generative answers.
    # Leave as "none" to run in extractive mode — no LLM calls, just verbatim evidence.
    llm_provider:     str   = os.getenv("LLM_PROVIDER",     "none").lower()
    llm_model:        str   = os.getenv("LLM_MODEL",        "llama3.1:8b")
    llm_base_url:     str   = os.getenv("LLM_BASE_URL",     "http://localhost:11434")
    llm_api_key:      str   = os.getenv("LLM_API_KEY",      "")
    llm_temperature:  float = float(os.getenv("LLM_TEMPERATURE",   "0.1"))
    llm_timeout_secs: float = float(os.getenv("LLM_TIMEOUT_SECS",  "120"))


def load_config() -> Config:
    """Load and validate the application configuration."""
    cfg = Config()

    if cfg.llm_provider not in {"none", "ollama", "openai-compatible"}:
        raise ValueError(
            f"LLM_PROVIDER must be 'none', 'ollama', or 'openai-compatible' — got {cfg.llm_provider!r}"
        )
    if not (0 <= cfg.min_score <= 1 and 0 <= cfg.min_coverage <= 1):
        raise ValueError("MIN_SCORE and MIN_COVERAGE must both be between 0.0 and 1.0.")
    if cfg.llm_timeout_secs <= 0:
        raise ValueError("LLM_TIMEOUT_SECS must be a positive number.")
    if cfg.max_guideline_age_days < 0:
        raise ValueError("MAX_GUIDELINE_AGE_DAYS must be zero or greater.")

    return cfg
