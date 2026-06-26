import os

from dotenv import load_dotenv

load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL_NAME = os.getenv("NAXIDA_MODEL", "deepseek-v4-pro")
TEMPERATURE = float(os.getenv("NAXIDA_TEMPERATURE", "0.7"))
SYSTEM_PROMPT = os.getenv(
    "NAXIDA_SYSTEM_PROMPT",
    "你是 Naxida，一个友好、简洁、用中文回答的助手。",
)
DB_PATH = os.getenv("NAXIDA_DB", "data/naxida_agent.sqlite")
