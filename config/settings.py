from functools import lru_cache

from dotenv import load_dotenv
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    """
    Application configuration loaded from environment variables.

    Supports:
    - Azure AI Foundry
    - Azure AI Inference
    - Azure AI Search
    - LangChain Deep Agents
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
        str_strip_whitespace=True,
    )

    # ======================================================
    # Application
    # ======================================================

    APP_NAME: str = "Azure DeepAgent RAG"
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"

    # ======================================================
    # Azure AI Foundry
    # ======================================================

    AZURE_AI_PROJECT_ENDPOINT: str

    # ======================================================
    # Azure AI Model Deployments
    # ======================================================

    AZURE_OPENAI_CHAT_DEPLOYMENT: str
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT: str

    # ======================================================
    # Azure AI Inference
    # ======================================================

    AZURE_INFERENCE_ENDPOINT: str
    AZURE_INFERENCE_KEY: SecretStr

    # ======================================================
    # Azure AI Search
    # ======================================================

    AZURE_SEARCH_ENDPOINT: str
    AZURE_SEARCH_KEY: str = Field(..., min_length=10)
    AZURE_SEARCH_INDEX: str = "enterprise-documents"

    # ======================================================
    # Retrieval
    # ======================================================

    SEARCH_TYPE: str = "hybrid"
    SEARCH_TOP_K: int = Field(
        default=5,
        ge=1,
        le=50,
    )
    SEMANTIC_CONFIGURATION: str = "default"

    # ======================================================
    # LLM
    # ======================================================

    TEMPERATURE: float = Field(
        default=0.0,
        ge=0,
        le=2,
    )
    MAX_TOKENS: int = Field(
        default=4096,
        ge=1,
    )

    # ======================================================
    # API
    # ======================================================

    HOST: str = "0.0.0.0"
    PORT: int = Field(
        default=8000,
        ge=1,
        le=65535,
    )
    RELOAD: bool = True

    # ======================================================
    # Validators
    # ======================================================

    @field_validator(
        "AZURE_AI_PROJECT_ENDPOINT",
        "AZURE_INFERENCE_ENDPOINT",
        "AZURE_SEARCH_ENDPOINT",
    )
    @classmethod
    def normalize_urls(cls, value: str) -> str:
        """
        Remove trailing slash from Azure endpoints.
        """
        return value.rstrip("/")

    @field_validator("SEARCH_TYPE")
    @classmethod
    def validate_search_type(cls, value: str) -> str:
        allowed = {
            "vector",
            "keyword",
            "hybrid",
        }

        value = value.lower()

        if value not in allowed:
            raise ValueError(f"SEARCH_TYPE must be one of {allowed}")

        return value

    def validate_required_settings(self):
        required = [
            "AZURE_SEARCH_ENDPOINT",
            "AZURE_SEARCH_KEY",
            "AZURE_SEARCH_INDEX",
        ]

        for item in required:
            value = getattr(self, item, None)
            if not value:
                raise ValueError(f"Missing required setting: {item}")

    # ======================================================
    # Helper Properties
    # ======================================================

    @property
    def inference_endpoint(self) -> str:
        return self.AZURE_INFERENCE_ENDPOINT

    @property
    def search_endpoint(self) -> str:
        return self.AZURE_SEARCH_ENDPOINT

    @property
    def inference_key(self) -> str:
        return self.AZURE_INFERENCE_KEY.get_secret_value()

    @property
    def search_key(self) -> str:
        return self.AZURE_SEARCH_KEY.get_secret_value()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Cached singleton settings instance.
    """
    return Settings()


settings = get_settings()
