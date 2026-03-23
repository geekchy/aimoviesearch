"""Tests for deterministic mock embeddings."""

import numpy as np

from app.services.embedding_service import EmbeddingService


def test_embedding_service_returns_consistent_text_vectors() -> None:
    service = EmbeddingService()
    vector_a = service.embed_texts(["torch-lit stone hall"])[0]
    vector_b = service.embed_texts(["torch-lit stone hall"])[0]

    assert vector_a.shape == vector_b.shape
    assert np.allclose(vector_a, vector_b)
