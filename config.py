"""All tunables in one place. Override any value with an environment variable."""
import os
from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    llm_model: str = os.getenv("LLM_MODEL", "llama3.2:3b")
    vision_model: str = os.getenv("VISION_MODEL", "qwen2.5vl:3b")
    eval_embed_model: str = "nomic-embed-text"
    dense_model: str = "BAAI/bge-small-en-v1.5"
    dense_dim: int = 384
    sparse_model: str = "Qdrant/bm25"
    rerank_model: str = "ms-marco-MiniLM-L-12-v2"
    qdrant_path: str = "./qdrant_data"
    collection: str = "docs"
    chunk_size: int = 1200      # characters, safely under the 512-token embedder limit
    chunk_overlap: int = 150
    candidates: int = 20        # per dense and sparse branch
    top_k: int = 5
    max_rewrites: int = 2

CFG = Config()
