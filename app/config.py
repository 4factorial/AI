from typing import Literal

from pydantic import Field, HttpUrl, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

type AnswerMode = Literal[
    "off",
    "basic",
    "few_shot",
    "structured",
    "evidence",
    "calculation",
    "adaptive",
    "hybrid",
]

type LinkingMode = Literal[
    "off", "keywords", "fuzzy", "semantic", "reranker", "metadata", "adaptive"
]

type RecoveryMode = Literal[
    "off", "adjacent", "parent", "aliases", "year", "flexible", "adaptive"
]

type QueryMode = Literal[
    "off", "rules", "morphology", "embedding", "hybrid", "conditions", "multi"
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    ai_api_key: SecretStr | None = Field(default=None, min_length=1)
    embedding_model: str = Field(default="Qwen/Qwen3-Embedding-0.6B", min_length=1)
    embedding_device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    local_embeddings: bool = False

    database_url: SecretStr | None = Field(default=None, min_length=1)
    database_pool_size: int = Field(default=4, ge=1, le=32)
    database_timeout_seconds: int = Field(default=5, ge=1, le=60)
    crawl_source_id: str = Field(default="kau-main", min_length=1)
    bm25_cache_seconds: int = Field(default=60, ge=0, le=3600)
    reranker_mode: Literal["off", "fixed", "adaptive"] = "off"
    reranker_candidates: int = Field(default=20, ge=1, le=50)
    query_mode: QueryMode = "off"
    entity_linking: LinkingMode = "off"
    evidence_recovery: RecoveryMode = "off"

    answer_mode: AnswerMode = "off"
    ollama_url: HttpUrl = HttpUrl("http://127.0.0.1:11434")
    ollama_model: str = Field(
        default="gemma4:26b", pattern=r"^[a-zA-Z0-9._-]+(?::[a-zA-Z0-9._-]+)?$"
    )
    answer_timeout_seconds: float = Field(default=8.0, gt=0, le=120)

    @field_validator("ollama_url")
    @classmethod
    def local_only(cls, url: HttpUrl) -> HttpUrl:
        if (
            url.host not in {"localhost", "127.0.0.1", "[::1]"}
            or url.username
            or url.password
            or url.path not in (None, "/")
            or url.query
            or url.fragment
        ):
            raise ValueError("Use a local Ollama server origin")
        return url
