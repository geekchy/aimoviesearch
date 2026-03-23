"""Embedding generation service."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from app.core.config import get_settings
from app.core.logging import get_logger
from app.utils.file_utils import compute_file_sha1

logger = get_logger(__name__)

try:
    import open_clip
    import torch

    OPENCLIP_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    OPENCLIP_AVAILABLE = False


class EmbeddingService:
    """Generate aligned text and image embeddings with OpenCLIP or a fallback encoder."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.model_name = self.settings.openclip_model
        self.pretrained = self.settings.openclip_pretrained
        self.batch_size = self.settings.embedding_batch_size
        self.backend = "mock"
        self.device = "cpu"
        self.dim = self.settings.embedding_dim_fallback
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._load_model()

    def _load_model(self) -> None:
        if not OPENCLIP_AVAILABLE:
            logger.warning("OpenCLIP not installed; using deterministic mock embeddings")
            return

        try:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name,
                pretrained=self.pretrained,
            )
            tokenizer = open_clip.get_tokenizer(self.model_name)
            model = model.to(self.device)
            model.eval()
            self.dim = int(getattr(model, "text_projection").shape[1])
            self._model = model
            self._preprocess = preprocess
            self._tokenizer = tokenizer
            self.backend = "openclip"
            logger.info(
                "Loaded OpenCLIP model %s/%s on %s",
                self.model_name,
                self.pretrained,
                self.device,
            )
        except Exception:
            logger.exception("Failed to load OpenCLIP; falling back to mock embeddings")
            self.backend = "mock"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed a list of text queries."""

        return self._embed_payloads(texts, payload_type="text")

    def embed_images(self, image_paths: list[Path]) -> np.ndarray:
        """Embed a list of keyframe images."""

        return self._embed_payloads(
            [str(path) for path in image_paths],
            payload_type="image",
        )

    def score_image_against_texts(self, image_path: Path, texts: list[str]) -> np.ndarray:
        """Return cosine similarity scores between one image and multiple text prompts."""

        if not texts:
            return np.empty((0,), dtype=np.float32)
        image_vector = self.embed_images([image_path])[0]
        text_vectors = self.embed_texts(texts)
        return text_vectors @ image_vector

    def _embed_payloads(self, payloads: list[str], *, payload_type: str) -> np.ndarray:
        if not payloads:
            return np.empty((0, self.dim), dtype=np.float32)

        vectors: list[np.ndarray | None] = [None] * len(payloads)
        uncached_indices: list[int] = []
        uncached_payloads: list[str] = []
        for index, payload in enumerate(payloads):
            cached = self._load_cache(payload, payload_type=payload_type)
            if cached is not None:
                vectors[index] = cached
            else:
                uncached_indices.append(index)
                uncached_payloads.append(payload)

        if uncached_payloads:
            if self.backend == "openclip":
                computed = self._embed_with_openclip(
                    uncached_payloads,
                    payload_type=payload_type,
                )
            else:
                computed = np.vstack(
                    [
                        self._mock_vector(payload, payload_type=payload_type)
                        for payload in uncached_payloads
                    ]
                )
            for index, payload, vector in zip(uncached_indices, uncached_payloads, computed):
                self._save_cache(payload, vector, payload_type=payload_type)
                vectors[index] = vector

        return np.vstack([vector for vector in vectors if vector is not None]).astype(
            np.float32
        )

    def _embed_with_openclip(self, payloads: list[str], *, payload_type: str) -> np.ndarray:
        assert self._model is not None
        assert self._preprocess is not None
        assert self._tokenizer is not None
        assert OPENCLIP_AVAILABLE

        all_batches: list[np.ndarray] = []
        for start in range(0, len(payloads), self.batch_size):
            batch = payloads[start : start + self.batch_size]
            if payload_type == "text":
                tokens = self._tokenizer(batch).to(self.device)
                with torch.no_grad():
                    features = self._model.encode_text(tokens)
            else:
                tensors = []
                for image_path in batch:
                    with Image.open(image_path) as image:
                        tensors.append(self._preprocess(image.convert("RGB")))
                images = torch.stack(tensors).to(self.device)
                with torch.no_grad():
                    features = self._model.encode_image(images)

            matrix = features.detach().cpu().numpy().astype(np.float32)
            all_batches.append(self._normalize(matrix))

        return np.vstack(all_batches)

    @lru_cache(maxsize=512)
    def _mock_vector(self, payload: str, *, payload_type: str) -> np.ndarray:
        if payload_type == "image":
            key = compute_file_sha1(Path(payload)) if Path(payload).exists() else payload
        else:
            key = payload
        digest = hashlib.sha256(f"{payload_type}:{key}".encode("utf-8")).digest()
        seed = int.from_bytes(digest[:8], "big", signed=False)
        rng = np.random.default_rng(seed)
        vector = rng.standard_normal(self.dim).astype(np.float32)
        return self._normalize(vector.reshape(1, -1))[0]

    def _cache_key(self, payload: str, *, payload_type: str) -> str:
        if payload_type == "image":
            path = Path(payload)
            identity = compute_file_sha1(path) if path.exists() else payload
        else:
            identity = payload
        return hashlib.sha1(
            (
                f"{payload_type}:{identity}:{self.model_name}:"
                f"{self.pretrained}:{self.backend}:{self.dim}"
            ).encode("utf-8")
        ).hexdigest()

    def _cache_path(self, payload: str, *, payload_type: str) -> Path:
        return self.settings.embedding_cache_dir / (
            f"{self._cache_key(payload, payload_type=payload_type)}.npy"
        )

    def _load_cache(self, payload: str, *, payload_type: str) -> np.ndarray | None:
        cache_path = self._cache_path(payload, payload_type=payload_type)
        if not cache_path.exists():
            return None
        return np.load(cache_path).astype(np.float32)

    def _save_cache(self, payload: str, vector: np.ndarray, *, payload_type: str) -> None:
        cache_path = self._cache_path(payload, payload_type=payload_type)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, vector.astype(np.float32))

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms
