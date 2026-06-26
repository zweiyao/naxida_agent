import os
import sys
from pathlib import Path

# 让 src/ 进入 sys.path，避免依赖 pip install -e .
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# 确保不会因为缺少 .env 而让 config 抛错
os.environ.setdefault("DEEPSEEK_API_KEY", "test-key-not-used")
