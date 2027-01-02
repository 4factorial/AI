from typing import Literal, Self

from pydantic import Field, HttpUrl, SecretStr, field_validator, model_validator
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
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,
    )

    ai_api_key: SecretStr | None = Field(default=None, min_length=1)
    embedding_model: str = Field(default="Qwen/Qwen3-Embedding-0.6B", min_length=1)
    embedding_device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    local_embeddings: bool = False
    embedding_provider: Literal["local", "openrouter"] = "local"
    reranker_provider: Literal["local", "openrouter"] = "local"
    retrieval_timeout_seconds: float = Field(default=5.0, gt=0, le=60)
    openrouter_rerank_chars: int = Field(default=384, ge=64, le=4096)
    adaptive_candidates: int | None = Field(default=None, ge=1, le=50)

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
    llm_provider: Literal["ollama", "openrouter"] = "ollama"
    openrouter_api_key: SecretStr | None = Field(default=None, repr=False)
    openrouter_model: str = Field(
        default="google/gemma-4-26b-a4b-it",
        pattern=r"^[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+(?::[a-zA-Z0-9._-]+)?$",
        max_length=160,
    )
    openrouter_max_retries: int = Field(default=1, ge=0, le=2)
    openrouter_concurrency: int = Field(default=2, ge=1, le=16)
    openrouter_input_usd_per_million: float | None = Field(default=None, ge=0, le=1e6)
    openrouter_output_usd_per_million: float | None = Field(default=None, ge=0, le=1e6)

    ollama_url: HttpUrl = HttpUrl("http://127.0.0.1:11434")
    ollama_model: str = Field(
        default="gemma4:26b", pattern=r"^[a-zA-Z0-9._-]+(?::[a-zA-Z0-9._-]+)?$"
    )
    answer_timeout_seconds: float = Field(default=8.0, gt=0, le=120)

    @property
    def active_embedding_model(self) -> str:
        return (
            "baai/bge-m3"
            if self.embedding_provider == "openrouter"
            else self.embedding_model
        )

    @property
    def vector_model(self) -> str:
        if self.embedding_provider == "openrouter":
            return "openrouter:" + self.active_embedding_model
        return self.embedding_model

    @model_validator(mode="after")
    def external_settings(self) -> Self:
        if self.embedding_provider == "openrouter" and self.local_embeddings:
            raise ValueError(
                "Disable LOCAL_EMBEDDINGS when using OpenRouter embeddings"
            )
        if self.reranker_provider == "openrouter" and self.entity_linking == "reranker":
            raise ValueError(
                "Reranker-only entity linking requires calibrated local logits"
            )
        if self.embedding_model.lower().startswith("openrouter:"):
            raise ValueError("Reserved model namespace")
        if (
            (self.llm_provider == "openrouter" and self.answer_mode != "off")
            or self.embedding_provider == "openrouter"
            or (self.reranker_provider == "openrouter" and self.reranker_mode != "off")
        ):
            secret = self.openrouter_api_key
            key = secret.get_secret_value() if secret else ""
            if not key or not key.isascii() or not key.isprintable() or " " in key:
                raise ValueError("Set OPENROUTER_API_KEY to a valid bearer token")
            if secret == self.ai_api_key:
                raise ValueError("Use separate credentials for BE and OpenRouter")
        if (
            self.llm_provider == "openrouter"
            and self.answer_mode != "off"
            and (
                (self.openrouter_input_usd_per_million is None)
                != (self.openrouter_output_usd_per_million is None)
            )
        ):
            raise ValueError("Set both OpenRouter token prices or neither")
        return self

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
