"""Basic API integration tests."""

from __future__ import annotations

from pathlib import Path

from app.db.session import session_scope
from app.services.runtime import get_embedding_service, get_vector_store_service
from app.services.vector_store_service import VectorRecord


def _seed_catalog(sample_image: Path) -> None:
    from app.services.runtime import get_metadata_service

    metadata_service = get_metadata_service()
    embedding_service = get_embedding_service()
    vector_store = get_vector_store_service()

    with session_scope() as session:
        video = metadata_service.create_video(
            session,
            title="Example Show",
            source_path=str(sample_image),
            normalized_path=str(sample_image),
            duration_seconds=60.0,
            fps=24.0,
            width=640,
            height=360,
            genre_tags=["medieval political drama"],
            source_note="test fixture",
        )
        shot = metadata_service.create_shot(
            session,
            video_id=video.id,
            boundary=type(
                "Boundary",
                (),
                {
                    "shot_index": 0,
                    "start_time": 0.0,
                    "end_time": 5.0,
                    "duration_seconds": 5.0,
                },
            )(),
            split_clip_path=None,
        )
        frame = metadata_service.create_frame(
            session,
            video_id=video.id,
            shot_id=shot.id,
            artifact=type(
                "Artifact",
                (),
                {
                    "frame_index_in_shot": 0,
                    "timestamp_seconds": 1.0,
                    "image_path": sample_image,
                    "thumbnail_path": sample_image,
                    "width": 640,
                    "height": 360,
                },
            )(),
        )
        metadata_service.upsert_frame_tags(
            session,
            frame_id=frame.id,
            scene_type="interrogation hall",
            camera_type="medium shot",
            lighting_type="warm torchlight",
            mood_tags=["oppressive"],
            props_tags=["torch", "stone wall", "woman"],
            people_count=1,
            raw_vlm_json={"source": "test"},
        )
        vector = embedding_service.embed_texts(
            ["medieval stone hall, torch-lit, interrogation scene, medium shot, woman"]
        )[0]
        metadata = metadata_service.search_metadata_for_frame(frame)
        vector_store.upsert_embeddings(
            [VectorRecord(frame_id=frame.id, vector=vector, metadata=metadata)]
        )
        metadata_service.upsert_frame_embedding(
            session,
            frame=frame,
            model_name=embedding_service.model_name,
            embedding_dim=int(vector.shape[0]),
            vector_store_ref=vector_store.settings.vector_index_name,
        )
        session.commit()


def test_search_api_returns_seeded_result(client, sample_image: Path) -> None:
    _seed_catalog(sample_image)

    response = client.post(
        "/api/search",
        json={
            "query": "中世纪石头大厅，火把照明，压迫感，审讯戏，中景，低机位，女人",
            "top_k": 5,
            "use_rerank": True,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["results"]
    assert payload["results"][0]["video_title"] == "Example Show"


def test_ui_homepage_renders(client) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert "Local-First Retrieval Console" in response.text
    assert "上传本地视频" in response.text


def test_ingest_route_runs_background_job(client, monkeypatch) -> None:
    from app.tasks.ingest_tasks import job_registry

    class StubIngestService:
        def ingest_video(self, session, request, *, job_id):
            return {"video_id": 1, "title": request.title, "job_id": job_id}

    monkeypatch.setattr(
        "app.tasks.ingest_tasks.get_video_ingest_service",
        lambda: StubIngestService(),
    )

    response = client.post(
        "/api/ingest/video",
        json={"file_path": "data/raw_videos/demo.mp4", "title": "Demo"},
    )
    assert response.status_code == 200
    job_id = response.json()["job_id"]

    status_response = client.get(f"/api/ingest/jobs/{job_id}")
    assert status_response.status_code == 200
    assert job_registry.get_job(job_id)["status"] == "completed"


def test_raw_video_upload_and_listing(client, app_env: Path) -> None:
    upload_response = client.post(
        "/api/ingest/upload",
        files={"file": ("sample_video.mp4", b"fake-video-bytes", "video/mp4")},
    )

    assert upload_response.status_code == 200
    upload_payload = upload_response.json()
    stored_path = Path(upload_payload["relative_path"])
    if not stored_path.is_absolute():
      stored_path = Path(app_env) / upload_payload["relative_path"]
    assert stored_path.exists()

    list_response = client.get("/api/ingest/raw-videos")
    assert list_response.status_code == 200
    items = list_response.json()["items"]
    assert items
    assert any(item["file_name"] == upload_payload["file_name"] for item in items)


def test_banana_route_returns_mock_response(client, sample_image: Path) -> None:
    response = client.post(
        "/api/banana/edit",
        json={
            "reference_image_path": str(sample_image),
            "edit_prompt": "replace throne with interrogation chair",
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "mock_pending"
