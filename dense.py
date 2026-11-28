"""Optional dense embedder for the hybrid strategy.

The memory core stays standard-library only. This module imports
sentence-transformers lazily and returns None when it is not installed, so the
benchmark can still run the lexical and graph methods.
"""

from __future__ import annotations

import sys

MODEL_NAME = "BAAI/bge-small-en-v1.5"
# Instruction recommended by the BGE authors for short queries against passages.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class BgeEmbedder:
    """Normalised sentence embeddings; cosine similarity is a dot product."""

    name = MODEL_NAME

    def __init__(self, model_name: str = MODEL_NAME, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.name = model_name

    def documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def query(self, text: str) -> list[float]:
        return self.model.encode(QUERY_INSTRUCTION + text, normalize_embeddings=True).tolist()


def load_default() -> BgeEmbedder | None:
    try:
        return BgeEmbedder()
    except ImportError:
        print("sentence-transformers is not installed; skipping the hybrid method.", file=sys.stderr)
    except Exception as error:  # e.g. the model is not cached and there is no network
        print(f"Could not load {MODEL_NAME} ({type(error).__name__}: {error}); skipping the hybrid method.", file=sys.stderr)
    return None
