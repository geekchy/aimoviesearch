"""Search endpoints."""

from __future__ import annotations

from time import perf_counter

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.constants import DEFAULT_SEARCH_CANDIDATE_MULTIPLIER
from app.core.exceptions import AppError
from app.core.logging import get_logger
from app.db.session import get_db_session
from app.schemas.search import SearchRequest, SearchResponse, SearchResultItem, ShotDetailResponse
from app.services.runtime import (
    get_embedding_service,
    get_metadata_service,
    get_query_parser_service,
    get_rerank_service,
    get_vector_store_service,
)

router = APIRouter(prefix="/api", tags=["search"])
logger = get_logger(__name__)


@router.post("/search", response_model=SearchResponse)
def search_reference_frames(
    payload: SearchRequest,
    session: Session = Depends(get_db_session),
) -> SearchResponse:
    settings = get_settings()
    query_parser = get_query_parser_service()
    embedding_service = get_embedding_service()
    vector_store = get_vector_store_service()
    rerank_service = get_rerank_service()
    metadata_service = get_metadata_service()

    parsed_query = query_parser.parse(payload.query)
    embedding_text = query_parser.build_embedding_text(parsed_query)
    query_vector = embedding_service.embed_texts([embedding_text])[0]

    candidate_pool = payload.candidate_pool or max(
        payload.top_k * DEFAULT_SEARCH_CANDIDATE_MULTIPLIER,
        settings.search_candidate_pool,
    )
    filters = {
        key: value
        for key, value in payload.filters.model_dump().items()
        if value not in (None, "", [])
    }

    search_started = perf_counter()
    hits = vector_store.search(query_vector, top_n=candidate_pool, filters=filters)
    search_elapsed = perf_counter() - search_started

    frames = metadata_service.get_frames_by_ids(
        session,
        [hit.frame_id for hit in hits],
    )
    frame_map = {frame.id: frame for frame in frames}

    candidates: list[dict] = []
    for hit in hits:
        frame = frame_map.get(hit.frame_id)
        if frame is None:
            continue
        candidate = metadata_service.serialize_search_result(
            frame,
            vector_score=hit.score,
            rerank_score=hit.score if not payload.use_rerank else None,
        ).model_dump()
        candidate.update(metadata_service.search_metadata_for_frame(frame))
        candidates.append(candidate)

    if payload.use_rerank:
        rerank_started = perf_counter()
        candidates = rerank_service.rerank_candidates(parsed_query, candidates)
        rerank_elapsed = perf_counter() - rerank_started
    else:
        rerank_elapsed = 0.0

    results = [
        SearchResultItem.model_validate(candidate)
        for candidate in candidates[: payload.top_k]
    ]

    metadata_service.log_search(
        session,
        raw_query=payload.query,
        parsed_query_json=parsed_query.model_dump(),
        topk_requested=payload.top_k,
        results_json=[item.model_dump() for item in results],
    )
    session.commit()
    logger.info(
        "Search completed | query=%s | candidates=%s | results=%s | vector_time=%.3fs | rerank_time=%.3fs",
        payload.query,
        len(candidates),
        len(results),
        search_elapsed,
        rerank_elapsed,
    )

    return SearchResponse(
        query=payload.query,
        parsed_query=parsed_query,
        results=results,
    )


@router.get("/shots/{shot_id}", response_model=ShotDetailResponse)
def get_shot_detail(
    shot_id: int,
    session: Session = Depends(get_db_session),
) -> ShotDetailResponse:
    metadata_service = get_metadata_service()
    payload = metadata_service.get_shot_detail(session, shot_id)
    if payload is None:
        raise AppError(
            "SHOT_NOT_FOUND",
            f"shot not found: {shot_id}",
            status_code=404,
        )
    return payload
