"""Tests for query parsing."""

from app.services.query_parser_service import QueryParserService


def test_query_parser_outputs_stable_fields() -> None:
    service = QueryParserService()
    parsed = service.parse("中世纪石头大厅，火把照明，压迫感，审讯戏，中景，低机位，女人")

    assert parsed.genre == "medieval political drama"
    assert parsed.scene_type == "interrogation hall"
    assert parsed.lighting == "warm torchlight"
    assert "oppressive" in parsed.mood
    assert "medium shot" in parsed.camera
    assert "low angle" in parsed.camera
    assert "woman" in parsed.subjects
    assert "woman" in parsed.translated_keywords
