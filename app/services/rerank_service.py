"""Candidate reranking service."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import httpx

from app.core.config import get_settings
from app.core.logging import get_logger
from app.schemas.search import ParsedQuerySchema

logger = get_logger(__name__)


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            output.append(value)
    return output


class RerankService:
    """Rerank vector candidates with heuristics and an optional remote VLM."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def rerank_candidates(
        self,
        parsed_query: ParsedQuerySchema,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Return candidates sorted by rerank score."""

        reranked: list[dict[str, Any]] = []
        for candidate in candidates:
            result = None
            if self.settings.use_remote_vlm_rerank:
                result = self._remote_rerank(candidate["image_path"], parsed_query)
            if result is None:
                result = self._heuristic_rerank(parsed_query, candidate)
            merged = {**candidate, **result}
            reranked.append(merged)

        reranked.sort(
            key=lambda item: (
                float(item.get("rerank_score") or 0.0),
                float(item.get("vector_score") or 0.0),
            ),
            reverse=True,
        )
        return reranked

    def _heuristic_rerank(
        self,
        parsed_query: ParsedQuerySchema,
        candidate: dict[str, Any],
    ) -> dict[str, Any]:
        query_features = _unique(
            [
                *(parsed_query.mood or []),
                *(parsed_query.camera or []),
                *(parsed_query.props or []),
                *(parsed_query.subjects or []),
                *(parsed_query.translated_keywords or []),
                parsed_query.genre or "",
                parsed_query.scene_type or "",
                parsed_query.lighting or "",
                parsed_query.time_period or "",
            ]
        )
        candidate_features = _unique(
            [
                *(candidate.get("mood_tags") or []),
                *(candidate.get("props_tags") or []),
                *(candidate.get("genre_tags") or []),
                candidate.get("scene_type") or "",
                candidate.get("camera_type") or "",
                candidate.get("lighting_type") or "",
                candidate.get("time_period") or "",
            ]
        )

        overlap = len(set(query_features) & set(candidate_features))
        coverage = overlap / max(len(query_features), 1)
        vector_score = float(candidate.get("vector_score") or 0.0)
        rerank_score = round(min(0.99, vector_score * 0.65 + coverage * 0.35), 4)

        scene_summary = candidate.get("scene_type") or parsed_query.scene_type or "reference frame"
        camera_guess = candidate.get("camera_type") or (parsed_query.camera[0] if parsed_query.camera else None)
        mood_guess = _unique((candidate.get("mood_tags") or []) or parsed_query.mood[:2])
        props = _unique((candidate.get("props_tags") or []) or parsed_query.props[:4])

        return {
            "rerank_score": rerank_score,
            "scene_summary": scene_summary,
            "camera_guess": camera_guess,
            "mood_guess": mood_guess,
            "props": props,
            "explanation": f"matched {overlap} structured attributes",
        }

    def _remote_rerank(
        self,
        image_path: str,
        parsed_query: ParsedQuerySchema,
    ) -> dict[str, Any] | None:
        try:
            image_bytes = Path(image_path).read_bytes()
            encoded_image = base64.b64encode(image_bytes).decode("utf-8")
            prompt = {
                "task": "image_retrieval_rerank",
                "query": parsed_query.model_dump(),
                "instruction": (
                    "Return JSON with keys rerank_score, scene_summary, camera_guess, "
                    "mood_guess, props, explanation."
                ),
            }
            payload = {
                "model": self.settings.qwen_model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": json.dumps(prompt, ensure_ascii=False)},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{encoded_image}"
                                },
                            },
                        ],
                    }
                ],
                "temperature": 0.1,
                "max_tokens": 256,
            }
            url = self.settings.qwen_base_url.rstrip("/") + "/v1/chat/completions"
            with httpx.Client(timeout=self.settings.qwen_timeout_seconds) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                content = (
                    response.json()
                    .get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
            if not content:
                return None
            parsed = json.loads(content)
            return {
                "rerank_score": float(parsed.get("rerank_score", 0.0)),
                "scene_summary": parsed.get("scene_summary"),
                "camera_guess": parsed.get("camera_guess"),
                "mood_guess": parsed.get("mood_guess") or [],
                "props": parsed.get("props") or [],
                "explanation": parsed.get("explanation"),
            }
        except Exception:
            logger.exception("Remote rerank failed for %s", image_path)
            return None
