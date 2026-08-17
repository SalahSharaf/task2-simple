"""Configuration for retrieval optimization project."""
import os
from pathlib import Path

# Base directories
PROJECT_DIR = Path(__file__).parent
DATA_DIR = PROJECT_DIR / "data"
CHROMA_DB_PATH = PROJECT_DIR / "chroma_db"
EVAL_DIR = PROJECT_DIR / "eval"

# Chunk settings (tuned from Day 2 experiments)
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50

# Retrieval settings
DEFAULT_TOP_K = 3
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Local embedding model
EMBEDDING_PROVIDER = "local"

# Create directories if they don't exist
for d in [DATA_DIR, CHROMA_DB_PATH, EVAL_DIR]:
    d.mkdir(exist_ok=True)

print(f"Project root: {PROJECT_DIR}")
print(f"Data directory: {DATA_DIR}")
print(f"Chroma DB path: {CHROMA_DB_PATH}")
