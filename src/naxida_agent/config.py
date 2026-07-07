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

# 纳西妲人设 / RAG 相关
PERSONA_DIR = os.getenv("NAXIDA_PERSONA_DIR", "data/persona/nahida")
EMBEDDING_MODEL = os.getenv("NAXIDA_EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
RETRIEVAL_TOP_K = int(os.getenv("NAXIDA_TOP_K", "5"))
RETRIEVAL_MIN_SCORE = float(os.getenv("NAXIDA_MIN_SCORE", "0.35"))
