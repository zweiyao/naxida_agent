from langchain_openai import ChatOpenAI

from . import config


def get_llm() -> ChatOpenAI:
    if not config.DEEPSEEK_API_KEY:
        raise RuntimeError(
            "DEEPSEEK_API_KEY 未设置，请在 .env 或环境变量中提供。"
        )
    return ChatOpenAI(
        model=config.MODEL_NAME,
        base_url=config.DEEPSEEK_BASE_URL,
        api_key=config.DEEPSEEK_API_KEY,
        temperature=config.TEMPERATURE,
    )
