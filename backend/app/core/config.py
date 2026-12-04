"""Application settings and configuration."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ``backend/app/core/config.py`` → parents[3] is the repository root (sibling of ``backend/``).
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _default_upload_dir() -> Path:
    return _REPO_ROOT / "data" / "uploads"


def _default_cost_log_path() -> Path:
    return _REPO_ROOT / "data" / "cost_log.jsonl"


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=(_REPO_ROOT / ".env", Path(".env")),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_name: str = Field(default="document-intelligence-agent", alias="APP_NAME")
    app_env: str = Field(default="dev", alias="APP_ENV")
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    postgres_host: str = Field(default="localhost", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, alias="POSTGRES_PORT")
    postgres_db: str = Field(default="document_intelligence", alias="POSTGRES_DB")
    postgres_user: str = Field(default="app", alias="POSTGRES_USER")
    postgres_password: str = Field(default="app", alias="POSTGRES_PASSWORD")

    redis_host: str = Field(default="localhost", alias="REDIS_HOST")
    redis_port: int = Field(default=6379, alias="REDIS_PORT")
    redis_db: int = Field(default=0, alias="REDIS_DB")

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    generation_model: str = Field(default="gpt-4o", alias="GENERATION_MODEL")
    eval_judge_model: str = Field(default="gpt-4o-mini", alias="EVAL_JUDGE_MODEL")
    eval_embedding_score_proxy: bool = Field(default=True, alias="EVAL_EMBEDDING_SCORE_PROXY")
    embedding_model: str = Field(default="text-embedding-3-large", alias="EMBEDDING_MODEL")
    embedding_fallback_enabled: bool = Field(default=True, alias="EMBEDDING_FALLBACK_ENABLED")
    upload_dir: Path = Field(default_factory=_default_upload_dir, alias="UPLOAD_DIR")
    chunk_size: int = Field(default=1200, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, alias="CHUNK_OVERLAP")
    retrieval_top_k: int = Field(default=20, alias="RETRIEVAL_TOP_K")
    rerank_top_n: int = Field(default=8, alias="RERANK_TOP_N")
    cohere_api_key: str = Field(default="", alias="COHERE_API_KEY")
    cohere_rerank_model: str = Field(default="rerank-v4.0-fast", alias="COHERE_RERANK_MODEL")
    cohere_rerank_timeout_seconds: float = Field(
        default=120.0,
        ge=5.0,
        le=600.0,
        alias="COHERE_RERANK_TIMEOUT_SECONDS",
        description="HTTP read/connect timeout for Cohere rerank API calls.",
    )
    external_dispatch_enabled: bool = Field(default=False, alias="EXTERNAL_DISPATCH_ENABLED")
    slack_bot_token: str = Field(default="", alias="SLACK_BOT_TOKEN")
    slack_default_channel: str = Field(default="", alias="SLACK_DEFAULT_CHANNEL")
    monday_api_token: str = Field(default="", alias="MONDAY_API_TOKEN")
    monday_board_id: str = Field(default="", alias="MONDAY_BOARD_ID")
    langsmith_api_key: str = Field(default="", alias="LANGSMITH_API_KEY")
    langsmith_project: str = Field(default="document-intelligence-agent", alias="LANGSMITH_PROJECT")
    cost_log_path: Path = Field(default_factory=_default_cost_log_path, alias="COST_LOG_PATH")
    hard_budget_usd: float = Field(default=3.0, alias="HARD_BUDGET_USD")
    cache_ttl_seconds: int = Field(default=900, alias="CACHE_TTL_SECONDS")
    agent_max_internal_steps: int = Field(default=8, ge=1, le=32, alias="AGENT_MAX_INTERNAL_STEPS")

    #: Max UTF-8 characters of prior /chat dialogue injected into planner + generation per turn.
    chat_history_max_chars: int = Field(default=12000, ge=500, le=100000, alias="CHAT_HISTORY_MAX_CHARS")
    #: Max prior user+assistant blocks (each block is one role line) included in that budget.
    chat_history_max_turns: int = Field(default=24, ge=2, le=200, alias="CHAT_HISTORY_MAX_TURNS")

    # PDF OCR (local Tesseract + PyMuPDF render). Requires Tesseract on PATH or TESSERACT_CMD.
    ocr_enabled: bool = Field(default=True, alias="OCR_ENABLED")
    ocr_lang: str = Field(default="eng", alias="OCR_LANG")
    ocr_dpi: int = Field(default=200, ge=72, le=400, alias="OCR_DPI")
    ocr_min_native_chars: int = Field(
        default=40,
        ge=0,
        le=500,
        alias="OCR_MIN_NATIVE_CHARS",
        description="Pages with fewer stripped characters than this may run OCR (unless native looks dense).",
    )
    ocr_min_native_density: float = Field(
        default=0.12,
        ge=0.0,
        le=1.0,
        alias="OCR_MIN_NATIVE_DENSITY",
        description="If (alnum count / len) is below this for short native text, treat page as weak and OCR.",
    )
    tesseract_cmd: str = Field(default="", alias="TESSERACT_CMD")

    # Benchmark: isolated = golden contexts injected into the real LangGraph (no in-graph vector search);
    # e2e = same graph with real pgvector + rerank in initial retrieval.
    benchmark_retrieval_mode: str = Field(
        default="isolated",
        alias="BENCHMARK_RETRIEVAL_MODE",
        description="isolated | e2e (legacy: synthetic | live)",
    )

    # Online eval: sample rate 0..1 for persisting successful /chat and /query turns (deterministic hash on run_id).
    online_eval_sample_rate: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        alias="ONLINE_EVAL_SAMPLE_RATE",
    )

    @field_validator("upload_dir", mode="after")
    @classmethod
    def _resolve_upload_dir(cls, value: Path) -> Path:
        """Relative paths are from the repository root, not process CWD (e.g. ``backend/``)."""
        if value.is_absolute():
            return value
        return (_REPO_ROOT / value).resolve()

    @field_validator("cost_log_path", mode="after")
    @classmethod
    def _resolve_cost_log_path(cls, value: Path) -> Path:
        if value.is_absolute():
            return value
        return (_REPO_ROOT / value).resolve()

    @field_validator("benchmark_retrieval_mode", mode="before")
    @classmethod
    def _normalize_benchmark_retrieval_mode_env(cls, value: object) -> str:
        if value is None:
            return "isolated"
        s = str(value).strip().lower()
        if s in ("synthetic", "isolated", "generation_only"):
            return "isolated"
        if s in ("live", "e2e", "end_to_end"):
            return "e2e"
        return "isolated"

    @property
    def postgres_dsn(self) -> str:
        """Build an async SQLAlchemy Postgres DSN."""
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def redis_dsn(self) -> str:
        """Build a Redis DSN."""
        return f"redis://{self.redis_host}:{self.redis_port}/{self.redis_db}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
