from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # LLM
    openai_api_key: str = Field(default="")

    # LangSmith
    langchain_tracing_v2: bool = False
    langchain_api_key: str = Field(default="")
    langchain_project: str = "gutengraph"

    # AWS
    aws_access_key_id: str = Field(default="")
    aws_secret_access_key: str = Field(default="")
    aws_default_region: str = "us-east-1"

    # Storage — local ingestion paths
    s3_bucket_name: str = "dual-brain-rag-corpus-2026"
    lancedb_uri: str = "s3://dual-brain-rag-corpus-2026/vectors"
    kuzu_db_path: str = "./data/kuzu"
    local_lancedb_path: str = "./data/lancedb"
    data_dir: str = "./data"
    checkpoints_dir: str = "./checkpoints"


    # Ingestion
    tei_base_url: str = "http://localhost:8080"
    embedding_model: str = "nomic-ai/nomic-embed-text-v1.5"
    embedding_dim: int = 256
    batch_size: int = 256
    chunk_size: int = 300              # ← already added in previous step
    chunk_overlap: int = 30            # ← already added in previous step
    dry_run: bool = False
    dry_run_limit: int = 100


    # Entity extraction
    extraction_llm_model: str = "mistral"          # Ollama model name
    extraction_ollama_url: str = "http://localhost:11434"
    extraction_section_tokens: int = 3000          # tokens per section; full book is split into N sections of this size

    # Query-time LLM (supervisor + answer synthesis)
    query_llm_model: str = "gpt-4o-mini"


@lru_cache
def get_settings() -> Settings:
    return Settings()