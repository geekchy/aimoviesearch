"""Backfill placeholder VLM tags for frames missing them."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db.session import init_db, session_scope
from app.services.frame_tagging_service import FrameTaggingService
from app.services.runtime import get_embedding_service, get_metadata_service


def main() -> None:
    init_db()
    metadata_service = get_metadata_service()
    frame_tagging_service = FrameTaggingService(get_embedding_service())
    updated = 0

    with session_scope() as session:
        frames = metadata_service.list_all_frames(session)
        for frame in frames:
            if frame.tags is not None:
                continue
            parsed = frame_tagging_service.analyze_frame(Path(frame.image_path))
            metadata_service.upsert_frame_tags(
                session,
                frame_id=frame.id,
                scene_type=parsed.get("scene_type"),
                camera_type=parsed.get("camera_type"),
                lighting_type=parsed.get("lighting_type"),
                mood_tags=parsed.get("mood_tags") or [],
                props_tags=parsed.get("props_tags") or [],
                people_count=parsed.get("people_count"),
                raw_vlm_json=parsed.get("raw_vlm_json") or {},
            )
            updated += 1
        session.commit()

    print(json.dumps({"updated_frames": updated}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
