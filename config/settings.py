"""
Application configuration — Research Paper Assistant.
All values loaded from environment / .env file with defaults.
Application works correctly even if .env is missing.
"""

from dotenv import load_dotenv
import os

load_dotenv()

# ── Base Directory (project root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── Ollama Configuration
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL       = os.getenv("LLM_MODEL",       "llama3.2")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")

# ── Chunking Configuration
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE",    "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

# ── Retrieval Configuration
TOP_K_RESULTS        = int(os.getenv("TOP_K_RESULTS",        "8"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.3"))

# ── ChromaDB Configuration
CHROMA_PERSIST_DIR     = os.path.join(BASE_DIR, "data", "chroma_db")
CHROMA_COLLECTION_NAME = "research_papers"

# ── Paths
UPLOAD_DIR = os.path.join(BASE_DIR, "data", "uploads")
LOGS_DIR   = os.path.join(BASE_DIR, "logs")
LOG_FILE   = os.path.join(LOGS_DIR, "app.log")

# ── UI Configuration
APP_TITLE         = "Research Paper Assistant"
APP_ICON          = "🧠"
MAX_FILE_SIZE_MB  = 50
SUPPORTED_FORMATS = [".pdf"]

# ── Logging Configuration
LOG_LEVEL        = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT       = "%(asctime)s — %(name)s — %(levelname)s — %(message)s"
LOG_MAX_BYTES    = 5 * 1024 * 1024    # 5 MB
LOG_BACKUP_COUNT = 3

# ── Auto-create required directories
os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR,         exist_ok=True)
os.makedirs(LOGS_DIR,           exist_ok=True)
