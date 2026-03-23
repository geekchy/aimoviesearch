"""CLI helper to ingest a local video."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db.session import init_db, session_scope
from app.schemas.ingest import IngestVideoRequest
from app.services.runtime import get_video_ingest_service


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a local video into the catalog.")
    parser.add_argument("file_path", help="Path to the source video")
    parser.add_argument("--title", required=True, help="Display title")
    parser.add_argument("--genre-tag", action="append", default=[], help="Genre tag")
    parser.add_argument("--source-note", default=None, help="Optional source note")
    parser.add_argument(
        "--split-clips",
        action="store_true",
        help="Export per-shot clips during ingest",
    )
    args = parser.parse_args()

    init_db()
    payload = IngestVideoRequest(
        file_path=args.file_path,
        title=args.title,
        genre_tags=args.genre_tag,
        source_note=args.source_note,
        split_clips=args.split_clips,
    )

    with session_scope() as session:
        summary = get_video_ingest_service().ingest_video(
            session,
            payload,
            job_id="cli_ingest",
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
