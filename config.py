import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

PROVIDER = os.getenv("LLM_PROVIDER", "openai").strip().lower()

if PROVIDER == "openai":
    API_KEY = os.getenv("OPENAI_API_KEY", "sk-your-key-here")
    BASE_URL = os.getenv("OPENAI_BASE_URL") or None
    MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
    REASONING_EFFORT = os.getenv("OPENAI_REASONING_EFFORT", "none")
elif PROVIDER == "ollama":
    API_KEY = "ollama"
    BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
    MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
    REASONING_EFFORT = os.getenv("OLLAMA_REASONING_EFFORT", "")
else:
    raise ValueError(f"LLM_PROVIDER should be 'openai' or 'ollama', got '{PROVIDER}'")

MAX_TOKENS = int(os.getenv("MAX_TOKENS", "150"))
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "10"))

LATENCY_TARGET_MS = int(os.getenv("LATENCY_TARGET_MS", "800"))
LOG_FILE = BASE_DIR / os.getenv("LOG_FILE", "logs/route_intent.log")
