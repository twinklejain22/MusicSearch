import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Config:
    api_key: str = os.getenv("OPENAI_API_KEY", "")
    model_name: str = os.getenv("MODEL_NAME", "gpt-4o-mini")
    temperature: float = float(os.getenv("TEMPERATURE", "0"))
    api_base: str | None = os.getenv("OPENAI_API_BASE") or None
    port: int = int(os.getenv("PORT", "7860"))
    host: str = os.getenv("HOST", "127.0.0.1")


config = Config()