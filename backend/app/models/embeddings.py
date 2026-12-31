"""BGE-small sentence embeddings (384-d, L2-normalized, so cosine similarity = dot product).

BGE expects an instruction prefix on short *queries* (not on passages) for retrieval.
"""

from __future__ import annotations

from functools import cached_property

import numpy as np

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 32) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size

    @cached_property
    def _model(self):
        from sentence_transformers import SentenceTransformer

        m = SentenceTransformer(self.model_name, device=self.device)
        m.max_seq_length = 512
        return m

    @property
    def dim(self) -> int:
        return self._model.get_sentence_embedding_dimension()

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        )

    def embed_query(self, query: str) -> np.ndarray:
        prefix = BGE_QUERY_PREFIX if "bge" in self.model_name.lower() else ""
        return self._model.encode(prefix + query, normalize_embeddings=True)
