from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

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
