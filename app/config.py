from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["openai", "azure_openai", "gemini"] = "openai"
    openai_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    azure_openai_api_key: str | None = None
    azure_openai_endpoint: str | None = None
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_deployment: str | None = None
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    database_url: str = "postgresql+psycopg://claims_app:claims_app_pw@localhost:5434/insurance_claims"
    env: str = "local"

    # RAG / document ingestion
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_embedding_dim: int = 768
    rag_chunk_size: int = 1000
    rag_chunk_overlap: int = 150
    rag_top_k: int = 5
    rag_min_score: float = 0.0  # cosine similarity floor for retrieved chunks
    rag_max_evidence: int = 12  # max evidence items (warehouse + documents) per answer
    rag_upload_dir: str = "data/uploads"
    rag_faiss_dir: str = "artifacts/faiss"
    rag_max_upload_mb: int = 25

    # Guardrails
    fraud_score_requires_investigation: float = 0.6  # >= this always routes to human fraud review
    settlement_auto_approve_max: float = 75000.0  # settlements above this always require approval
    low_confidence_threshold: float = 0.75

    def gemini_configured(self) -> bool:
        return bool(self.llm_provider == "gemini" and self.gemini_api_key)

    def llm_config_error(self) -> str | None:
        if self.llm_provider == "openai" and not self.openai_api_key:
            return "OPENAI_API_KEY is required when LLM_PROVIDER=openai"
        if self.llm_provider == "gemini" and not self.gemini_api_key:
            return "GEMINI_API_KEY is required when LLM_PROVIDER=gemini"
        if self.llm_provider == "azure_openai":
            missing = [
                name
                for name, value in (
                    ("AZURE_OPENAI_API_KEY", self.azure_openai_api_key),
                    ("AZURE_OPENAI_ENDPOINT", self.azure_openai_endpoint),
                    ("AZURE_OPENAI_DEPLOYMENT", self.azure_openai_deployment),
                )
                if not value or str(value).startswith("<") or "your-resource-name" in str(value)
            ]
            if missing:
                return "Azure OpenAI not configured (missing/placeholder): " + ", ".join(missing)
        return None

    def require_llm_configuration(self) -> None:
        err = self.llm_config_error()
        if err:
            raise ValueError(err)


@lru_cache
def get_settings() -> Settings:
    return Settings()
