from openai import OpenAI
from src.config.settings import settings

llm_client = OpenAI(
    api_key=settings.gemini_api_key,
    base_url=settings.gemini_base_url
)

llm_client2 = OpenAI(
    api_key=settings.gemini_api_key2,
    base_url=settings.gemini_base_url
)

llm_client3 = OpenAI(
    api_key=settings.gemini_api_key3,
    base_url=settings.gemini_base_url
)
