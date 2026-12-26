"""Configuration loaded from environment variables and an optional .env file.

No API keys are required to run the pipeline. The AI layer degrades to a
deterministic extractive fallback until OPENROUTER_API_KEY is provided later.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"


def load_dotenv(path: Path = DEFAULT_ENV_FILE) -> None:
    """Tiny stdlib .env loader. Real environment variables always win."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


load_dotenv()


def _get_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass
class Settings:
    """Runtime settings. Change via environment variables or .env file."""

    project_root: Path = field(default_factory=lambda: PROJECT_ROOT)

    # --- Paths -----------------------------------------------------------
    raw_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "raw")
    processed_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "processed")
    db_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "db")
    sqlite_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "db" / "pipeline.sqlite3"
    )

    # --- Storage ---------------------------------------------------------
    # sqlite (default, zero setup) or postgres (requires psycopg + pgvector)
    database_backend: str = "sqlite"
    postgres_dsn: str = ""

    # --- Parse + clean ---------------------------------------------------
    # auto | unstructured | builtin
    parse_backend: str = "auto"
    # fast | hi_res (hi_res needs extra ML/OCR dependencies)
    parse_strategy: str = "fast"
    ocr_languages: str = "eng"
    drop_categories: tuple[str, ...] = ("Header", "Footer", "PageBreak")
    min_element_chars: int = 12

    # --- Normalize -------------------------------------------------------
    normalize_with_llm: bool = False
    schema_name: str = "generic_document"

    # --- Chunk -----------------------------------------------------------
    chunk_size: int = 1500
    chunk_overlap: int = 150

    # --- RAG: embed + rerank ---------------------------------------------
    # auto | local | hash | api
    embedding_backend: str = "auto"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 256
    embeddings_base_url: str = "https://openrouter.ai/api/v1"
    embeddings_model: str = "nvidia/nemotron-3.5-embed-8b:free"
    rerank_model: str = "nvidia/nemotron-3.5-rerank-8b:free"
    rerank_candidates: int = 12

    # --- AI models (one per task) ----------------------------------------
    llm_provider: str = "openrouter"
    # Legacy/default text model; prefer the task-specific fields below.
    llm_model: str = "google/gemma-4-26b-a4b-it:free"
    normalize_model: str = "google/gemma-4-26b-a4b-it:free"
    qa_model: str = "nvidia/nemotron-3-ultra-550b-a55b:free"
    vision_model: str = "nvidia/nemotron-3.5-super-vl:free"
    vision_max_tokens: int = 1000
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_api_key: str = ""
    request_timeout: int = 60
    retrieval_top_k: int = 4

    def __post_init__(self) -> None:
        self.parse_backend = os.getenv("PIPELINE_PARSE_BACKEND", self.parse_backend).lower()
        self.parse_strategy = os.getenv("PIPELINE_PARSE_STRATEGY", self.parse_strategy).lower()
        self.database_backend = os.getenv("PIPELINE_DB_BACKEND", self.database_backend).lower()
        self.embedding_backend = os.getenv(
            "PIPELINE_EMBEDDING_BACKEND", self.embedding_backend
        ).lower()
        self.normalize_with_llm = _get_bool("PIPELINE_NORMALIZE_WITH_LLM", self.normalize_with_llm)
        self.ocr_languages = os.getenv("PIPELINE_OCR_LANGUAGES", self.ocr_languages)

        self.chunk_size = _get_int("PIPELINE_CHUNK_SIZE", self.chunk_size)
        self.chunk_overlap = _get_int("PIPELINE_CHUNK_OVERLAP", self.chunk_overlap)
        self.min_element_chars = _get_int("PIPELINE_MIN_ELEMENT_CHARS", self.min_element_chars)

        self.embedding_model = os.getenv("PIPELINE_EMBEDDING_MODEL", self.embedding_model)
        self.embedding_dim = _get_int("PIPELINE_EMBEDDING_DIM", self.embedding_dim)
        self.embeddings_base_url = os.getenv(
            "PIPELINE_EMBEDDINGS_BASE_URL", self.embeddings_base_url
        )
        self.embeddings_model = os.getenv("PIPELINE_EMBEDDINGS_MODEL", self.embeddings_model)
        self.rerank_model = os.getenv("PIPELINE_RERANK_MODEL", self.rerank_model)
        self.rerank_candidates = _get_int("PIPELINE_RERANK_CANDIDATES", self.rerank_candidates)

        self.llm_provider = os.getenv("PIPELINE_LLM_PROVIDER", self.llm_provider)
        self.llm_model = os.getenv("PIPELINE_LLM_MODEL", self.llm_model)
        self.normalize_model = os.getenv("PIPELINE_NORMALIZE_MODEL", self.normalize_model)
        self.qa_model = os.getenv("PIPELINE_QA_MODEL", self.qa_model)
        self.llm_base_url = os.getenv("PIPELINE_LLM_BASE_URL", self.llm_base_url)
        self.llm_api_key = os.getenv("OPENROUTER_API_KEY", os.getenv("QWEN_API_KEY", self.llm_api_key))
        self.vision_model = os.getenv("PIPELINE_VISION_MODEL", self.vision_model)
        self.vision_max_tokens = _get_int("PIPELINE_VISION_MAX_TOKENS", self.vision_max_tokens)
        self.request_timeout = _get_int("PIPELINE_REQUEST_TIMEOUT", self.request_timeout)
        self.retrieval_top_k = _get_int("PIPELINE_TOP_K", self.retrieval_top_k)
        self.postgres_dsn = os.getenv("PIPELINE_POSTGRES_DSN", self.postgres_dsn)

        self.drop_categories = tuple(
            c.strip()
            for c in os.getenv(
                "PIPELINE_DROP_CATEGORIES", ",".join(self.drop_categories)
            ).split(",")
            if c.strip()
        )

        for directory in (self.raw_dir, self.processed_dir, self.db_dir):
            directory.mkdir(parents=True, exist_ok=True)

    @property
    def has_llm_key(self) -> bool:
        return bool(self.llm_api_key.strip())

    def model_map(self) -> dict[str, str]:
        """Which model is responsible for each task (for the GUI / doctor)."""
        return {
            "Normalize + store schema": self.normalize_model,
            "RAG embeddings": self.embeddings_model,
            "RAG rerank": self.rerank_model,
            "Q&A / reasoning": self.qa_model,
            "Image parsing / vision": self.vision_model,
        }

    def summary(self) -> dict[str, object]:
        return {
            "project_root": str(self.project_root),
            "database_backend": self.database_backend,
            "parse_backend": self.parse_backend,
            "parse_strategy": self.parse_strategy,
            "embedding_backend": self.embedding_backend,
            "embedding_dim": self.embedding_dim,
            "models": self.model_map(),
            "normalize_with_llm": self.normalize_with_llm,
            "llm_key_configured": self.has_llm_key,
            "retrieval_top_k": self.retrieval_top_k,
            "rerank_candidates": self.rerank_candidates,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings instance for the current process."""
    return Settings()
