"""Full ingestion -> alert -> Q&A runs through the real API, graphs, OpenCV and database."""

import asyncio
import threading
import time
import uuid
from pathlib import Path

from app.schemas.chat import GroundedAnswer
from app.agents import prompts
from tests.conftest import make_video


def wait(client, media_id: str) -> dict:
    for _ in range(300):
        status = client.get(f"/api/v1/media/{media_id}/status").json()
        if status["processing_status"] in ("completed", "failed"):
            return status
        time.sleep(0.05)
    raise AssertionError("processing did not finish")


def upload(client, path) -> str:
    with path.open("rb") as handle:
        response = client.post("/api/v1/media/upload", files={"file": (path.name, handle)})
    assert response.status_code == 202, response.text
    return response.json()["id"]


def ask(client, media_id, question="Was there a fire?"):
    return client.post("/api/v1/chat/query", json={
        "media_id": media_id, "session_id": str(uuid.UUID(int=1)), "query": question,
    })


def test_video_ingestion_alert_and_chat(client, tmp_path, llm, store):
    with client.websocket_connect("/api/v1/ws/alerts") as socket:
        media_id = upload(client, make_video(tmp_path / "clip.mp4"))
        status = wait(client, media_id)
        assert status["processing_status"] == "completed", status
        pushed = socket.receive_json()

    frames = client.get(f"/api/v1/media/{media_id}/frames").json()
    assert len(frames) == 4 and frames[0]["detections"][0]["class_name"] == "person"
    assert len(client.get(f"/api/v1/media/{media_id}/analysis").json()) == 4

    events = client.get("/api/v1/events/").json()
    alerts = client.get("/api/v1/alerts/").json()
    assert len(events) == 1 and len(alerts) == 1, "one continuous fire is one event"
    assert pushed["alert_id"] == alerts[0]["alert_id"]
    assert store.vectors and all(v.metadata["media_id"] == media_id for v in store.vectors.values())
    assert client.get(f"/api/v1/frames/{alerts[0]['frame_id']}/image").status_code == 200

    acknowledged = client.patch(f"/api/v1/alerts/{alerts[0]['alert_id']}/acknowledge").json()
    assert acknowledged["status"] == "acknowledged" and acknowledged["acknowledged_at"]

    answer = ask(client, media_id).json()
    assert answer["timestamps"] == [0.0] and answer["relevant_frames"]
    assert "Potential fire" in llm.evidence
    history = client.post("/api/v1/chat/history", json={"session_id": str(uuid.UUID(int=1))})
    assert history.json()[0]["user_query"] == "Was there a fire?"

    stats = client.get("/api/v1/stats").json()
    assert stats["processed_videos"] == 1 and stats["total_events"] == 1
    assert stats["active_alerts"] == 0


def test_answer_without_valid_citation_is_withheld(client, tmp_path, llm):
    media_id = upload(client, make_video(tmp_path / "clip.mp4"))
    wait(client, media_id)
    llm.cited = [99999]
    answer = ask(client, media_id).json()
    assert answer["answer"] == prompts.NOT_FOUND and answer["timestamps"] == []


def test_retry_resumes_without_repeating_work(client, tmp_path, llm):
    llm.fail_frame_call = 2
    media_id = upload(client, make_video(tmp_path / "clip.mp4"))
    assert wait(client, media_id)["processing_status"] == "failed"
    assert ask(client, media_id).status_code == 409
    assert client.post(f"/api/v1/media/{media_id}/retry").status_code == 202
    assert wait(client, media_id)["processing_status"] == "completed"
    assert llm.frame_calls == 5  # 4 frames, one of which failed once
    assert len(client.get("/api/v1/alerts/").json()) == 1

    # Running the whole graph again changes nothing.
    client.portal.call(client.container.worker.graph.run, uuid.UUID(media_id))
    assert llm.frame_calls == 5 and llm.sequence_calls == 1
    assert len(client.get("/api/v1/events/").json()) == 1


def test_still_image_is_never_confirmed(client, tmp_path):
    import cv2
    import numpy as np

    path = tmp_path / "x.png"
    cv2.imwrite(str(path), np.zeros((40, 40, 3), np.uint8))
    media_id = upload(client, path)
    assert wait(client, media_id)["processing_status"] == "completed"
    assert client.get("/api/v1/events/").json()[0]["certainty"] == "suspected"


def test_upload_rejections(client):
    def post(name, data):
        return client.post("/api/v1/media/upload", files={"file": (name, data)}).status_code

    assert post("a.exe", b"x") == 415
    assert post("a.mp4", b"garbage") == 400
    assert post("a.jpg", b"") == 400
    assert post("a.jpg", b"0" * (6 * 1024 * 1024)) == 413


def test_api_key_enforced(client):
    from pydantic import SecretStr

    client.container.settings.api_key = SecretStr("s3cret")
    assert client.get("/api/v1/media/").status_code == 401
    assert client.get("/api/v1/media/", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.post("/api/v1/chat/history?api_key=s3cret", json={}).status_code == 401


def test_visible_fire_survives_a_negative_sequence_review(client, tmp_path, llm):
    llm.sequence_misses = True
    media_id = upload(client, make_video(tmp_path / "clip.mp4"))
    wait(client, media_id)
    [event] = client.get("/api/v1/events/").json()
    assert event["event_type"] == "fire" and event["certainty"] == "suspected"


def test_alerts_fire_even_if_vector_indexing_fails(client, tmp_path, store):
    async def down(vectors):
        raise ValueError("pinecone unavailable")

    store.upsert = down
    media_id = upload(client, make_video(tmp_path / "clip.mp4"))
    assert wait(client, media_id)["processing_status"] == "failed"
    assert len(client.get("/api/v1/alerts/").json()) == 1


def test_questions_are_answered_while_later_frames_are_still_processing(client, tmp_path, llm):
    release = threading.Event()
    analyze = llm.analyze_frame

    async def slow_after_first(image, context):
        first = llm.frame_calls == 0
        result = await analyze(image, context)
        while not first and not release.is_set():
            await asyncio.sleep(0.02)
        return result

    llm.analyze_frame = slow_after_first
    media_id = upload(client, make_video(tmp_path / "clip.mp4"))
    try:
        for _ in range(300):
            status = client.get(f"/api/v1/media/{media_id}/status").json()
            if status["ready_to_answer"]:
                break
            time.sleep(0.05)
        assert status["processing_status"] == "processing", status
        assert status["frames_total"] == 4
        assert ask(client, media_id).status_code == 200
        assert "1 of 4 frames" in llm.evidence
    finally:
        release.set()
    assert wait(client, media_id)["processing_status"] == "completed"


def test_frames_are_described_in_batches(client, tmp_path, llm):
    sizes: list[int] = []

    async def analyze_frames(frames):
        sizes.append(len(frames))
        return [await llm.analyze_frame(image, context) for image, context in frames]

    llm.analyze_frames = analyze_frames
    client.container.settings.vision_batch_size = 3
    media_id = upload(client, make_video(tmp_path / "clip.mp4"))
    assert wait(client, media_id)["processing_status"] == "completed"
    assert sorted(sizes) == [1, 3] and llm.frame_calls == 4
    assert len(client.get(f"/api/v1/media/{media_id}/analysis").json()) == 4


def test_one_request_answers_with_records_and_images(client, tmp_path, llm):
    media_id = upload(client, make_video(tmp_path / "clip.mp4"))
    wait(client, media_id)
    calls: list[tuple[str, str, list]] = []

    async def answer(question, history, evidence, frames):
        calls.append((history, evidence, frames))
        return GroundedAnswer(
            found=True, answer="It is red.", cited_frame_numbers=[frames[0][0]], confidence=0.7
        )

    llm.answer = answer
    reply = ask(client, media_id, "What colour is the motorcycle?").json()
    assert reply["answer"] == "It is red." and reply["timestamps"]
    ask(client, media_id, "And how many?")
    assert len(calls) == 2  # one model request per question
    history, evidence, frames = calls[1]
    assert "What colour is the motorcycle?" in history and "[Frame " in evidence
    assert len(frames) == 4 and all(path.exists() for _, path in frames)


def test_answers_even_if_vector_search_is_down(client, tmp_path, store):
    media_id = upload(client, make_video(tmp_path / "clip.mp4"))
    wait(client, media_id)

    async def down(*args):
        raise ValueError("pinecone unavailable")

    store.query = down
    assert ask(client, media_id).json()["relevant_frames"]


def test_batched_frames_are_indexed_once_each(client, tmp_path, llm, store):
    calls: list[int] = []
    embedder = client.container.worker.graph.embedder
    original = embedder.embed_documents

    async def counting(texts):
        calls.append(len(texts))
        return await original(texts)

    async def analyze_frames(frames):
        return [await llm.analyze_frame(image, context) for image, context in frames]

    embedder.embed_documents, llm.analyze_frames = counting, analyze_frames
    embedder.merge_texts = True
    media_id = upload(client, make_video(tmp_path / "clip.mp4"))
    assert wait(client, media_id)["processing_status"] == "completed"
    assert calls == [4, 1]  # one text per frame in one request, then the single event
    assert len(store.vectors) == 5
