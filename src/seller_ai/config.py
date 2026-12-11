from pathlib import Path
from typing import Literal, Self

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DATA = Path(__file__).parent / "data"
NOTICE = "Synthetic demonstration data and marketplace policies. Advisory use only."


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SELLER_",
        env_file=".env",
        extra="ignore",
        hide_input_in_errors=True,
        populate_by_name=True,
    )
    mode: Literal["offline", "live"] = "offline"
    home: Path = Path(".seller-ai")
    policy_dir: Path = DATA / "policies"
    model: str = "gpt-4o-mini"
    api_key: SecretStr | None = None
    base_url: str | None = None
    samples: int = Field(5, ge=1, le=9)
    consistency: bool = True
    temperature: float = Field(0.7, ge=0, le=2)
    agreement: float = Field(0.6, gt=0.5, le=1)
    top_k: int = Field(3, ge=1, le=9)
    iterations: int = Field(
        10, ge=1, le=20, validation_alias=AliasChoices("MAX_AGENT_ITERATIONS", "SELLER_ITERATIONS")
    )
    enable_reflexion: bool = Field(True, validation_alias="ENABLE_REFLEXION")
    max_reflexion_attempts: int = Field(2, ge=0, le=5, validation_alias="MAX_REFLEXION_ATTEMPTS")
    max_memory_items: int = Field(8, ge=1, le=100, validation_alias="MAX_MEMORY_ITEMS")
    enable_persistent_memory: bool = Field(True, validation_alias="ENABLE_PERSISTENT_MEMORY")
    max_total_model_calls: int = Field(32, ge=0, le=200, validation_alias="MAX_TOTAL_MODEL_CALLS")
    max_execution_time: float = Field(90, gt=0, le=600, validation_alias="MAX_EXECUTION_TIME")
    max_total_tool_calls: int = Field(30, ge=1, le=200, validation_alias="MAX_TOTAL_TOOL_CALLS")
    seller_id: str = Field("demo", min_length=1, max_length=80, validation_alias="SELLER_ID")
    memory_days: int = Field(30, ge=1, le=365)
    timeout: float = Field(25, gt=0, le=120)
    chunk_size: int = Field(800, ge=400, le=4000)
    overlap: int = Field(80, ge=0)

    @model_validator(mode="after")
    def check_options(self) -> Self:
        if self.overlap >= self.chunk_size:
            raise ValueError("Overlap must be smaller than chunk size")
        if self.mode == "live" and not (self.api_key and self.api_key.get_secret_value().strip()):
            raise ValueError("Live mode requires SELLER_API_KEY")
        return self
