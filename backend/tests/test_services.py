import pytest
from pydantic import ValidationError

from app.agents.chat_graph import sample_evenly, time_window
from app.agents.media_graph import temporal_windows
from app.models import Event
from app.schemas.analysis import FrameObservation
from app.services.alert_service import Candidate, merge_candidates, requires_alert
from app.services.frame_extractor import extract_frames
from app.services.media_service import UploadError, check_integrity, safe_display_name
from app.services.pinecone_service import build_filter
from tests.conftest import make_video, observation


def candidate(start: float, end: float, kind: str = "fire", **kw) -> Candidate:
    values = dict(severity="HIGH", certainty="possible", confidence=0.8, evidence=("a",))
    values.update(kw)
    return Candidate(kind, "d", start=start, end=end, **values)


def test_frames_keep_timestamps(tmp_path):
    frames = extract_frames(make_video(tmp_path / "a.mp4"), "video", tmp_path / "f", 2.0, 100)
    assert [round(f.timestamp_seconds) for f in frames] == [0, 2, 4, 6]
    assert all(f.path.exists() for f in frames)


def test_long_video_is_covered_within_cap(tmp_path):
    frames = extract_frames(make_video(tmp_path / "a.mp4"), "video", tmp_path / "f", 0.1, 4)
    assert len(frames) == 4 and frames[-1].timestamp_seconds >= 6


def test_corrupt_media_rejected(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    with pytest.raises(UploadError):
        check_integrity(bad, "image")


@pytest.mark.parametrize("name", ["../../etc/passwd", "..\\..\\x.mp4"])
def test_path_parts_stripped(name):
    cleaned = safe_display_name(name)
    assert "/" not in cleaned and "\\" not in cleaned


def test_continuous_event_is_merged():
    merged = merge_candidates(
        [candidate(0, 2), candidate(4, 6, confidence=0.9), candidate(30, 31),
         candidate(1, 2, "fall")], gap=6,
    )
    assert [(c.event_type, c.start, c.end) for c in merged] == [
        ("fire", 0, 6), ("fall", 1, 2), ("fire", 30, 31),
    ]
    assert merged[0].confidence == 0.9


@pytest.mark.parametrize(
    "severity,confidence,certainty,expected",
    [("CRITICAL", 0.9, "possible", True), ("LOW", 0.9, "possible", False),
     ("CRITICAL", 0.5, "possible", False), ("CRITICAL", 0.9, "inconclusive", False)],
)
def test_alert_criteria(settings, severity, confidence, certainty, expected):
    event = Event(severity=severity, confidence=confidence, status=certainty)
    assert requires_alert(event, settings) is expected


def test_temporal_windows_overlap_and_cover():
    assert temporal_windows([0], 1, 4) == [[0]]
    assert temporal_windows([5], 20, 4) == [[4, 5, 6]]
    windows = temporal_windows(list(range(10)), 10, 4)
    assert windows == [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]]


def test_llm_output_bounds_enforced():
    data = observation().model_dump()
    data["confidence"] = 2
    with pytest.raises(ValidationError):
        FrameObservation.model_validate(data)


def test_filter_and_sampling():
    assert build_filter("m", 1.0, None) == {
        "media_id": {"$eq": "m"}, "timestamp_seconds": {"$gte": 1.0}
    }
    assert sample_evenly(list(range(100)), 5) == [0, 25, 50, 74, 99]


def test_overloaded_model_falls_back_to_the_other_one():
    import asyncio

    from pydantic import BaseModel

    from app.config import Settings
    from app.services.gemini_service import GeminiService

    class Reply(BaseModel):
        ok: bool

    used: list[bool] = []

    class Runnable:
        def __init__(self, backup):
            self.backup = backup

        def with_structured_output(self, schema, method):
            return self

        async def ainvoke(self, messages):
            used.append(self.backup)
            if not self.backup:
                raise RuntimeError("503 UNAVAILABLE")
            return Reply(ok=True)

    service = GeminiService(Settings(_env_file=None), "primary")
    service._model = lambda backup=False: Runnable(backup)
    assert asyncio.run(service._structured(Reply, [])).ok and used == [False, True]
    assert asyncio.run(service._structured(Reply, [])).ok
    assert used == [False, True, True], "the overloaded model is skipped next time"


@pytest.mark.parametrize("question,expected", [
    ("what happens between 3 and 8 seconds?", (3.0, 8.0)),
    ("from 0:05 to 1:10", (5.0, 70.0)),
    ("who is there at 12s", (7.0, 17.0)),
    ("anything after 2 minutes?", (120.0, None)),
    ("the first 5 seconds", (0.0, 5.0)),
    ("are there at least 2 people?", (None, None)),
    ("how many people out there", (None, None)),
])
def test_time_ranges_are_read_from_the_question(question, expected):
    assert time_window(question) == expected
