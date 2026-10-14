import os
from pathlib import Path
from dotenv import load_dotenv

# Base directory of the project
BASE_DIR = Path(__file__).resolve().parent

# Load .env file if available
env_path = BASE_DIR / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path)

# HuggingFace Token
HF_TOKEN = os.getenv("HF_TOKEN", "")

# Audio Settings
AUDIO_SAMPLE_RATE = int(os.getenv("AUDIO_SAMPLE_RATE", "16000"))
AUDIO_DIR = BASE_DIR / os.getenv("AUDIO_DIR", "data/audio")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# Faster-Whisper Settings
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "large-v3")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto")  # 'cuda', 'cpu', or 'auto'
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "default")  # 'float16', 'int8', or 'default'
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", None)

# Ollama LLM Settings
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma:2b")

# Database Path
DB_DIR = BASE_DIR / "data" / "database"
DB_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_PATH = DB_DIR / "imhear_memory.db"

# Memory Categories
MEMORY_CATEGORIES = [
    "Project",
    "Academic",
    "Task",
    "Reminder",
    "Decision",
    "Idea",
    "Person",
    "Event",
    "General",
]
