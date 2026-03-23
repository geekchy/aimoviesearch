"""Cached service factories."""

from __future__ import annotations

from functools import lru_cache

from app.services.banana_service import BananaService
from app.services.embedding_service import EmbeddingService
from app.services.metadata_service import MetadataService
from app.services.query_parser_service import QueryParserService
from app.services.rerank_service import RerankService
from app.services.video_ingest_service import VideoIngestService
from app.services.vector_store_service import VectorStoreService


@lru_cache
def get_video_ingest_service() -> VideoIngestService:
    return VideoIngestService()


@lru_cache
def get_query_parser_service() -> QueryParserService:
    return QueryParserService()


@lru_cache
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()


@lru_cache
def get_vector_store_service() -> VectorStoreService:
    return VectorStoreService()


@lru_cache
def get_rerank_service() -> RerankService:
    return RerankService()


@lru_cache
def get_banana_service() -> BananaService:
    return BananaService()


@lru_cache
def get_metadata_service() -> MetadataService:
    return MetadataService()
