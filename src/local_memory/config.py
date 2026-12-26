from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _default_data_dir() -> Path:
    env = os.environ.get("LOCAL_MEMORY_DATA_DIR")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".local" / "share" / "local-memory"


@dataclass(frozen=True)
class MemorySettings:
    data_dir: Path = _default_data_dir()
    ollama_base_url: str = os.environ.get("LOCAL_MEMORY_OLLAMA_URL", "http://localhost:11434")
    llm_model: str = os.environ.get("LOCAL_MEMORY_LLM_MODEL", "gemma4:e4b-it-qat")
    embed_model: str = os.environ.get("LOCAL_MEMORY_EMBED_MODEL", "nomic-embed-text")
    embed_dims: int = int(os.environ.get("LOCAL_MEMORY_EMBED_DIMS", "768"))
    collection_name: str = os.environ.get("LOCAL_MEMORY_COLLECTION", "memories")
    batch_size: int = int(os.environ.get("LOCAL_MEMORY_BATCH_SIZE", "6"))
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2000

    @property
    def raw_log_path(self) -> Path:
        return self.data_dir / "raw_turns.db"

    @property
    def history_db_path(self) -> Path:
        return self.data_dir / "history.db"

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"

    @property
    def entities_collection_name(self) -> str:
        return f"{self.collection_name}_entities"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.qdrant_path.mkdir(parents=True, exist_ok=True)

    def to_mem0_config(self) -> dict[str, Any]:
        return {
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": self.collection_name,
                    "path": str(self.qdrant_path),
                    "on_disk": True,
                    "embedding_model_dims": self.embed_dims,
                },
            },
            "llm": {
                "provider": "ollama",
                "config": {
                    "model": self.llm_model,
                    "temperature": self.llm_temperature,
                    "max_tokens": self.llm_max_tokens,
                    "ollama_base_url": self.ollama_base_url,
                },
            },
            "embedder": {
                "provider": "ollama",
                "config": {
                    "model": self.embed_model,
                    "embedding_dims": self.embed_dims,
                    "ollama_base_url": self.ollama_base_url,
                },
            },
            "history_db_path": str(self.history_db_path),
        }
