"""Rebuild the local vector index from frame images."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db.session import init_db, session_scope
from app.services.runtime import (
    get_embedding_service,
    get_metadata_service,
    get_vector_store_service,
)
from app.services.frame_tagging_service import FrameTaggingService
from app.services.vector_store_service import VectorRecord


def main() -> None:
    init_db()
    metadata_service = get_metadata_service()
    embedding_service = get_embedding_service()
    frame_tagging_service = FrameTaggingService(embedding_service)
    vector_store = get_vector_store_service()

    with session_scope() as session:
        frames = metadata_service.list_all_frames(session)
        vector_store.clear()
        records: list[VectorRecord] = []
        for frame in frames:
            vector = embedding_service.embed_images([Path(frame.image_path)])[0]
            tag_payload = frame_tagging_service.analyze_frame(Path(frame.image_path))
            metadata_service.upsert_frame_tags(
                session,
                frame_id=frame.id,
                scene_type=tag_payload["scene_type"],
                camera_type=tag_payload["camera_type"],
                lighting_type=tag_payload["lighting_type"],
                mood_tags=tag_payload["mood_tags"],
                props_tags=tag_payload["props_tags"],
                people_count=tag_payload["people_count"],
                raw_vlm_json=tag_payload["raw_vlm_json"],
            )
            session.refresh(frame)
            records.append(
                VectorRecord(
                    frame_id=frame.id,
                    vector=vector,
                    metadata=metadata_service.search_metadata_for_frame(frame),
                )
            )
            metadata_service.upsert_frame_embedding(
                session,
                frame=frame,
                model_name=embedding_service.model_name,
                embedding_dim=int(vector.shape[0]),
                vector_store_ref=vector_store.settings.vector_index_name,
            )
        vector_store.upsert_embeddings(records)
        session.commit()

    print(
        json.dumps(
            {
                "reindexed_frames": len(records),
                "backend": vector_store.backend_name,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
