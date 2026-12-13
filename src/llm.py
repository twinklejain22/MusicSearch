from langchain_openai import ChatOpenAI

from src.config import config


def get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=config.model_name,
        temperature=config.temperature,
        api_key=config.api_key,
        base_url=config.api_base,
        timeout=60,
        max_retries=2,
    )