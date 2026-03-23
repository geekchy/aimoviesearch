"""Tests for rerank heuristics."""

from app.schemas.search import ParsedQuerySchema
from app.services.rerank_service import RerankService


def test_rerank_service_prefers_attribute_overlap() -> None:
    service = RerankService()
    parsed_query = ParsedQuerySchema(
        raw_query="中世纪大厅 火把 审讯 中景",
        normalized_query="中世纪大厅 火把 审讯 中景",
        genre="medieval political drama",
        scene_type="interrogation hall",
        lighting="warm torchlight",
        mood=["oppressive"],
        camera=["medium shot"],
        props=["torch"],
    )
    candidate = {
        "frame_id": 1,
        "image_path": "frame.jpg",
        "vector_score": 0.7,
        "genre_tags": ["medieval political drama"],
        "scene_type": "interrogation hall",
        "camera_type": "medium shot",
        "lighting_type": "warm torchlight",
        "mood_tags": ["oppressive"],
        "props_tags": ["torch"],
        "time_period": "medieval",
    }

    result = service.rerank_candidates(parsed_query, [candidate])[0]
    assert result["rerank_score"] >= 0.7
    assert result["scene_summary"] == "interrogation hall"
