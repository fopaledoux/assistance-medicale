from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    PROJECT_NAME: str = "Assistant Medical RAG avec LLMs"
    PROJECT_VERSION: str = "0.1.0"
    API_PREFIX: str = ""

    POSTGRES_USER: str = "medical_user"
    POSTGRES_PASSWORD: str = "medical_password"
    POSTGRES_DB: str = "medical_rag"
    POSTGRES_HOST: str = "postgres"
    POSTGRES_PORT: int = 5432

    SECRET_KEY: str = "change-me-in-production"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    STORAGE_BACKEND: str = "local"
    STORAGE_LOCAL_ROOT: str = "/app/data"
    RAW_DOCUMENTS_PATH: str = "/app/data/raw"
    UPLOAD_DOCUMENTS_PATH: str = "/app/data/raw"
    PROCESSED_DOCUMENTS_PATH: str = "/app/data/processed"
    CHUNKS_PATH: str = "/app/data/processed/chunks.jsonl"
    INGESTION_MANIFEST_PATH: str = "/app/data/processed/ingestion_manifest.jsonl"
    CHROMA_DB_PATH: str = "/app/data/chroma"
    DOCUMENT_AUTO_PROCESSING_ENABLED: bool = True
    S3_ENDPOINT_URL: str | None = None
    S3_ACCESS_KEY_ID: str | None = None
    S3_SECRET_ACCESS_KEY: str | None = None
    S3_BUCKET_NAME: str = "medical-rag-documents"
    S3_REGION_NAME: str = "us-east-1"

    INGESTION_CHUNK_SIZE: int = 1200
    INGESTION_CHUNK_OVERLAP: int = 200

    CHROMA_PERSIST_DIR: str = "/app/data/chroma"
    CHROMA_COLLECTION_NAME: str = "medical_rag_chunks"
    EMBEDDING_MODEL_NAME: str = "hashing-mvp-384"
    EMBEDDING_DIMENSIONS: int = 384
    BIOBERT_MODEL_NAME: str = "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb"
    BIOBERT_DEVICE: str = "cpu"
    BIOBERT_BATCH_SIZE: int = 16
    BIOBERT_NORMALIZE_EMBEDDINGS: bool = True
    RAG_MIN_SIMILARITY: float = 0.2
    RAG_RETRIEVER_BACKEND: str = "wikipedia"
    WIKIPEDIA_LANG: str = "fr"
    WIKIPEDIA_TOP_K_RESULTS: int = 3
    WIKIPEDIA_MAX_CHARS_PER_DOC: int = 2500
    WIKIPEDIA_MEDICAL_ONLY: bool = True
    WIKIPEDIA_MEDICAL_SEARCH_MULTIPLIER: int = 4
    GOOGLE_SCHOLAR_ENABLED: bool = True
    GOOGLE_SCHOLAR_SERPAPI_KEY: str | None = None
    GOOGLE_SCHOLAR_TOP_K_RESULTS: int = 2
    GOOGLE_SCHOLAR_LANG: str = "fr"
    GOOGLE_SCHOLAR_TIMEOUT_SECONDS: float = 15.0
    GOOGLE_SCHOLAR_MEDICAL_ONLY: bool = True

    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.2:3b"
    OLLAMA_TIMEOUT_SECONDS: float = 600.0
    OLLAMA_KEEP_ALIVE: str = "30m"
    OLLAMA_TEMPERATURE: float = 0.2
    OLLAMA_NUM_PREDICT: int = 512
    LLM_REFORMULATION_ENABLED: bool = True
    OLLAMA_REFORMULATION_MODEL: str = "llama3.2:3b"

    MLFLOW_TRACKING_ENABLED: bool = False
    MLFLOW_TRACKING_URI: str = "http://mlflow:5000"
    MLFLOW_EXPERIMENT_NAME: str = "medical-rag"
    MLFLOW_VERSION: str = "v3.13.0"
    MLFLOW_BACKEND_STORE_URI: str = "sqlite:////mlflow/mlflow.db"
    MLFLOW_ARTIFACT_ROOT: str = "/mlflow/artifacts"
    MLFLOW_ALLOWED_HOSTS: str = (
        "localhost,localhost:5000,127.0.0.1,127.0.0.1:5000,"
        "mlflow,mlflow:5000,"
        "medical_rag_mlflow,medical_rag_mlflow:5000"
    )

    CORS_ORIGINS: list[str] = ["http://localhost:5173"]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
    )

    @property
    def DATABASE_URL(self) -> str:
        return (
            "postgresql+psycopg://"
            f"{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
