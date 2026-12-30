from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    ai_api_key: SecretStr | None = Field(default=None, min_length=1)
    embedding_model: str = Field(default="Qwen/Qwen3-Embedding-0.6B", min_length=1)
    embedding_device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    local_embeddings: bool = False
