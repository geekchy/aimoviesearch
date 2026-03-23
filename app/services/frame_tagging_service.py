"""Lightweight automatic frame tagging using OpenCLIP zero-shot matching."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.services.embedding_service import EmbeddingService


class FrameTaggingService:
    """Infer coarse scene, subject, lighting, camera, mood, and props labels for frames."""

    SCENE_PROMPTS = {
        "interrogation hall": "a cinematic frame of an interrogation hall",
        "throne room": "a cinematic frame of a throne room",
        "great hall": "a cinematic frame of a medieval stone hall",
        "royal court": "a cinematic frame of a royal court",
        "dungeon": "a cinematic frame of a dungeon cell",
        "forest path": "a cinematic frame of a forest path",
        "battlefield": "a cinematic frame of a battlefield",
    }
    CAMERA_PROMPTS = {
        "wide shot": "a cinematic wide shot",
        "medium shot": "a cinematic medium shot",
        "close-up": "a cinematic close-up",
        "low angle": "a cinematic low angle shot",
        "high angle": "a cinematic high angle shot",
    }
    LIGHTING_PROMPTS = {
        "warm torchlight": "a torch-lit interior scene",
        "candlelight": "a candlelit interior scene",
        "daylight": "a brightly lit daytime scene",
        "night": "a dark night scene",
        "dim low-key lighting": "a dim low-key interior scene",
    }
    MOOD_PROMPTS = {
        "tense": "a tense dramatic scene",
        "oppressive": "an oppressive dramatic scene",
        "dark": "a dark dramatic scene",
        "solemn": "a solemn dramatic scene",
        "royal": "a royal courtly scene",
    }
    PROP_PROMPTS = {
        "woman": "a woman in the frame",
        "man": "a man in the frame",
        "group of people": "a group of people in the frame",
        "torch": "a wall torch in the frame",
        "stone wall": "a stone wall in the frame",
        "stone pillar": "a stone pillar in the frame",
        "throne": "a throne in the frame",
        "table": "a wooden table in the frame",
        "banner": "a banner in the frame",
        "chain": "chains in the frame",
        "armor": "armor in the frame",
        "sword": "a sword in the frame",
    }

    def __init__(self, embedding_service: EmbeddingService) -> None:
        self.embedding_service = embedding_service

    def analyze_frame(self, image_path: Path) -> dict[str, Any]:
        """Produce coarse tags and raw classifier scores for a frame."""

        scene_label, scene_scores = self._top_one(image_path, self.SCENE_PROMPTS)
        camera_label, camera_scores = self._top_one(image_path, self.CAMERA_PROMPTS)
        lighting_label, lighting_scores = self._top_one(image_path, self.LIGHTING_PROMPTS)
        mood_labels, mood_scores = self._top_many(image_path, self.MOOD_PROMPTS, min_score=0.20, limit=3)
        prop_labels, prop_scores = self._top_many(image_path, self.PROP_PROMPTS, min_score=0.20, limit=5)

        people_count = None
        if "group of people" in prop_labels:
            people_count = 3
        elif "woman" in prop_labels or "man" in prop_labels:
            people_count = 1

        return {
            "scene_type": scene_label,
            "camera_type": camera_label,
            "lighting_type": lighting_label,
            "mood_tags": mood_labels,
            "props_tags": prop_labels,
            "people_count": people_count,
            "raw_vlm_json": {
                "source": "openclip_zero_shot",
                "scene_scores": scene_scores,
                "camera_scores": camera_scores,
                "lighting_scores": lighting_scores,
                "mood_scores": mood_scores,
                "props_scores": prop_scores,
            },
        }

    def _top_one(self, image_path: Path, prompts: dict[str, str]) -> tuple[str | None, dict[str, float]]:
        ranked = self._rank_labels(image_path, prompts)
        if not ranked:
            return None, {}
        label, score = ranked[0]
        return (label if score >= 0.18 else None), {item_label: item_score for item_label, item_score in ranked[:5]}

    def _top_many(
        self,
        image_path: Path,
        prompts: dict[str, str],
        *,
        min_score: float,
        limit: int,
    ) -> tuple[list[str], dict[str, float]]:
        ranked = self._rank_labels(image_path, prompts)
        selected = [label for label, score in ranked if score >= min_score][:limit]
        if not selected and ranked:
            selected = [ranked[0][0]]
        return selected, {item_label: item_score for item_label, item_score in ranked[: min(limit, 6)]}

    def _rank_labels(self, image_path: Path, prompts: dict[str, str]) -> list[tuple[str, float]]:
        labels = list(prompts.keys())
        phrases = list(prompts.values())
        scores = self.embedding_service.score_image_against_texts(image_path, phrases)
        ranked = sorted(
            zip(labels, scores.tolist()),
            key=lambda item: item[1],
            reverse=True,
        )
        return [(label, float(score)) for label, score in ranked]
