"""Encodeur sémantique multilingue (BAAI/bge-m3) avec mise en cache disque."""
from pathlib import Path
import hashlib
import numpy as np
from sentence_transformers import SentenceTransformer

from src.utils.config import EMBEDDING_MODEL_NAME, MODELS_DIR, ensure_directories


class BGEEmbedder:
    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        cache_name: str | None = None,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        if not texts:
            return np.empty((0, 1024), dtype=np.float32)

        cache_path: Path | None = None
        if cache_name:
            ensure_directories()
            digest = hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()[:12]
            cache_path = MODELS_DIR / f"{cache_name}_{digest}.npy"
            if cache_path.exists():
                return np.load(cache_path)

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=True,
        )
        if cache_path is not None:
            np.save(cache_path, embeddings)
        return embeddings