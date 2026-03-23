"""Vector storage and search service."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.config import get_settings
from app.core.logging import get_logger
from app.utils.file_utils import read_json, write_json

logger = get_logger(__name__)

try:
    import faiss  # type: ignore

    FAISS_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    FAISS_AVAILABLE = False


@dataclass(slots=True)
class VectorRecord:
    """Embedding payload persisted to the vector index."""

    frame_id: int
    vector: np.ndarray
    metadata: dict[str, Any]


@dataclass(slots=True)
class SearchHit:
    """Single nearest-neighbor result."""

    frame_id: int
    score: float
    metadata: dict[str, Any]


class VectorStoreService:
    """Persist frame embeddings and search them by cosine similarity."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.use_faiss = self.settings.use_faiss and FAISS_AVAILABLE
        self._vectors = np.empty((0, 0), dtype=np.float32)
        self._metadata: list[dict[str, Any]] = []
        self._faiss_index = None
        self._load()

    @property
    def backend_name(self) -> str:
        return "faiss" if self.use_faiss else "numpy"

    def clear(self) -> None:
        """Remove all vectors from disk and memory."""

        self._vectors = np.empty((0, 0), dtype=np.float32)
        self._metadata = []
        self._faiss_index = None
        for path in (
            self.settings.vector_index_path,
            self.settings.vector_metadata_path,
            self.settings.vector_numpy_path,
        ):
            if path.exists():
                path.unlink()

    def upsert_embeddings(self, records: list[VectorRecord]) -> None:
        """Insert or replace frame embeddings."""

        if not records:
            return

        ordered: dict[int, VectorRecord] = {
            int(item["frame_id"]): VectorRecord(
                frame_id=int(item["frame_id"]),
                vector=np.asarray(item["vector"], dtype=np.float32),
                metadata=item["metadata"],
            )
            for item in self._as_serializable_records()
        }
        for record in records:
            ordered[record.frame_id] = VectorRecord(
                frame_id=record.frame_id,
                vector=np.asarray(record.vector, dtype=np.float32),
                metadata=record.metadata,
            )

        rebuilt = list(ordered.values())
        self._metadata = [{"frame_id": item.frame_id, **item.metadata} for item in rebuilt]
        self._vectors = np.vstack(
            [self._normalize(item.vector.reshape(1, -1))[0] for item in rebuilt]
        ).astype(np.float32)
        self._persist()

    def search(
        self,
        query_vector: np.ndarray,
        *,
        top_n: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Search the vector index."""

        if self._vectors.size == 0 or not self._metadata:
            return []

        normalized_query = self._normalize(query_vector.reshape(1, -1)).astype(np.float32)
        effective_filters = filters or {}

        if self.use_faiss and self._faiss_index is not None and not effective_filters:
            scores, indices = self._faiss_index.search(
                normalized_query,
                min(top_n, len(self._metadata)),
            )
            hits: list[SearchHit] = []
            for index, score in zip(indices[0].tolist(), scores[0].tolist()):
                if index < 0:
                    continue
                metadata = self._metadata[index]
                hits.append(
                    SearchHit(
                        frame_id=int(metadata["frame_id"]),
                        score=float(score),
                        metadata=metadata,
                    )
                )
            return hits

        candidate_indices = [
            index
            for index, metadata in enumerate(self._metadata)
            if self._matches_filters(metadata, effective_filters)
        ]
        if not candidate_indices:
            return []

        matrix = self._vectors[candidate_indices]
        scores = matrix @ normalized_query[0]
        order = np.argsort(scores)[::-1][:top_n]
        return [
            SearchHit(
                frame_id=int(self._metadata[candidate_indices[index]]["frame_id"]),
                score=float(scores[index]),
                metadata=self._metadata[candidate_indices[index]],
            )
            for index in order.tolist()
        ]

    def _load(self) -> None:
        self._metadata = read_json(self.settings.vector_metadata_path, default=[])
        if self.settings.vector_numpy_path.exists():
            self._vectors = np.load(self.settings.vector_numpy_path).astype(np.float32)

        if self.use_faiss and self.settings.vector_index_path.exists():
            try:
                self._faiss_index = faiss.read_index(str(self.settings.vector_index_path))
            except Exception:
                logger.exception("Failed to load FAISS index; rebuilding from numpy vectors")
                self._build_faiss_index()
        elif self.use_faiss and self._vectors.size > 0:
            self._build_faiss_index()

    def _persist(self) -> None:
        np.save(self.settings.vector_numpy_path, self._vectors.astype(np.float32))
        write_json(self.settings.vector_metadata_path, self._metadata)
        if self.use_faiss:
            self._build_faiss_index()
            if self._faiss_index is not None:
                faiss.write_index(self._faiss_index, str(self.settings.vector_index_path))

    def _build_faiss_index(self) -> None:
        if not self.use_faiss or self._vectors.size == 0:
            self._faiss_index = None
            return
        dimension = self._vectors.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(self._vectors.astype(np.float32))
        self._faiss_index = index

    def _as_serializable_records(self) -> list[dict[str, Any]]:
        if self._vectors.size == 0 or not self._metadata:
            return []
        return [
            {
                "frame_id": metadata["frame_id"],
                "vector": self._vectors[index].tolist(),
                "metadata": {
                    key: value for key, value in metadata.items() if key != "frame_id"
                },
            }
            for index, metadata in enumerate(self._metadata)
        ]

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    @staticmethod
    def _matches_filters(metadata: dict[str, Any], filters: dict[str, Any]) -> bool:
        if not filters:
            return True

        genre = filters.get("genre")
        if genre:
            genre_tags = metadata.get("genre_tags") or []
            if genre != metadata.get("genre") and genre not in genre_tags:
                return False

        source_title = filters.get("source_title")
        if source_title and source_title.lower() not in str(
            metadata.get("video_title", "")
        ).lower():
            return False

        time_period = filters.get("time_period")
        if time_period and time_period != metadata.get("time_period"):
            return False

        tags = filters.get("tags") or []
        candidate_tags = set(metadata.get("tags") or [])
        if tags and not set(tags).issubset(candidate_tags):
            return False

        return True
