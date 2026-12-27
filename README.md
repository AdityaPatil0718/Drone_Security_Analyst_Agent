# Video Intelligence

Upload a video, get per-frame descriptions, object detections and safety event alerts, then ask
questions about it and jump to the moments behind each answer.

**Alerts are potential detections that a person must verify.** Detection accuracy has not been
measured. Do not use this as the only safeguard for anyone's safety.

## Layout

    backend/    FastAPI app, LangGraph workflows, migrations, tests
    frontend/   index.html, app.js, style.css (no build step; the backend serves them)

## Requirements

- Python 3.11+
- PostgreSQL 16, preferably on the same machine (see [Speed](#speed))
- A Google AI Studio API key and a Pinecone API key (both have free tiers)
- Optional: ffmpeg, so the browser can play AVI, MKV and MOV uploads

Node.js is not needed.

## Setup

Start PostgreSQL:

```bash
docker compose up -d postgres
```

Then, from `backend/`:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then add your keys
alembic upgrade head               # run again after every update
python run.py
```

Open http://localhost:8000.

Use `python run.py` on Windows: it selects the event loop that the PostgreSQL chat memory needs.
On first start the YOLO weights and the embedding model are downloaded, and the Pinecone index is
created if it does not exist.

## Using the web page

1. Choose a video.
2. Ask a question as soon as the status says you can. The rest of the video keeps processing.
3. Click a time under an answer to play that moment.
4. **Download JSON** saves every question of the current chat with its answer and retrieval data.
5. **New chat** starts a fresh session with no memory of earlier questions.

The page takes videos only. Still images, live-style "monitoring" sampling, alerts, events,
detections and per-frame analysis are available through the API.

## The downloaded JSON

    media_id, session_id, exported_at
    turns[]
      user_query, assistant_response, created_at, confidence
      sources[]                  frames cited in the answer
      retrieval
        search_query             text used for the vector search
        time_window_seconds      [start, end] read from the question, or nulls
        vector_search_available  false if the search failed
        processing_complete      false if asked while the video was still processing
        confidence
        events[]                 safety events given to the model
        frames[]                 frames given to the model as text records
          frame_id, frame_number, timestamp_seconds
          search_score           null if the search did not return this frame
          sent_as_image          true if the model also saw the picture
          record                 the exact description the model read

`retrieval` is `null` for questions asked before migration `0002`. The file describes what is in
your footage, so share it with the same care as the video.

## Configuration

Set these in `backend/.env`. Defaults come from `app/config.py`.

| Variable | Default | Meaning |
|---|---|---|
| `GOOGLE_API_KEY` | none | Required |
| `PINECONE_API_KEY` | none | Required |
| `DATABASE_URL` | `postgresql+asyncpg://user:password@localhost:5432/video_intelligence` | A plain `postgresql://` URL also works |
| `GOOGLE_VISION_MODEL` | `gemini-3.5-flash-lite` | Describes frames |
| `CHAT_MODEL` | `gemini-3.5-flash-lite` | Answers questions |
| `GOOGLE_MODEL` | `gemini-3.8-flash` | Fallback when another model is busy or rate limited |
| `CHAT_TIMEOUT_SECONDS` | 15 | Per question request (minimum 10) |
| `GEMINI_TIMEOUT_SECONDS` | 60 | Per video processing request |
| `GEMINI_CONCURRENCY` | 2 | Model requests at once |
| `OVERLOAD_COOLDOWN_SECONDS` | 300 | How long a busy model is skipped |
| `EMBEDDING_PROVIDER` | `local` | `local` (BAAI/bge-base-en-v1.5, no quota) or `gemini` |
| `EMBEDDING_DIMENSION` | 768 | Must match the Pinecone index |
| `PINECONE_INDEX_NAME` | `video-intelligence-local` | Created if missing |
| `FRAME_EXTRACTION_INTERVAL_SECONDS` | 2.0 | Sampling interval |
| `MAX_FRAMES_PER_VIDEO` | 8 | Longer videos are sampled more sparsely |
| `VISION_BATCH_SIZE` | 8 | Frames described per request |
| `FRAMES_PER_IMAGE` | 8 | Frames stitched into one grid image |
| `SHEET_CROP` | empty | `x1,y1,x2,y2` fractions. Anything outside is never seen by Gemini |
| `YOLO_MODEL_PATH` | `yolo11n.pt` | An exported OpenVINO folder also works |
| `SITE_RULES` | empty | Free text, used when judging safety events |
| `API_KEY` | empty | Empty disables authentication. Set it before exposing the server |

To use OpenVINO on an Intel CPU: `yolo export model=yolo11n.pt format=openvino imgsz=1280`, then
set `YOLO_MODEL_PATH=yolo11n_openvino_model`.

## How it works

**Processing** (`app/agents/media_graph.py`): validate → extract frames → for each batch, YOLO
then one Gemini request → save → embed and index → review events across neighbouring frames →
store events → alert. Batches and review windows run in parallel. A still image can never yield a
`confirmed` event. A retry skips finished work.

**Questions** (`app/agents/chat_graph.py`): recall memory → read any time range from the question →
search Pinecone and load PostgreSQL at the same time → one Gemini request with the frame records
and up to 8 frame images → check citations → remember.

- Up to 40 frames, the model gets every record. Beyond that, records are chosen by time range,
  search score or even spacing.
- Time ranges are recognised in English only.
- An answer that cites no retrieved frame is replaced with "not found".
- Chat memory is kept per session and video by the LangGraph PostgreSQL checkpointer.

## API

Interactive documentation is at http://localhost:8000/docs; a static copy is in
`backend/openapi.json`. Alerts are also pushed over `/api/v1/ws/alerts[?api_key=...]`, one JSON
alert per message. With `API_KEY` set, send it as the `X-API-Key` header.

## Speed

- Keep PostgreSQL close to the app. Every query to a distant database adds a network round trip.
- A benchmark with a 12-frame clip, real PostgreSQL and **simulated** AI services took 82 s to
  process with an assumed 270 ms database round trip, and 17 s with a local database.
- `GEMINI_CONCURRENCY=3` lets 30 frames in batches of 10 go out together.
- Free-tier limits change and differ by model. Check yours in Google AI Studio. Processing a
  video uses one request per frame batch plus one per review window; a question normally uses one.

## Tests

From `backend/`:

```bash
pytest                                   # SQLite
TEST_DATABASE_URL=postgresql+asyncpg://user:password@localhost:5432/vi_test pytest
```

`TEST_DATABASE_URL` tables are **dropped**, so use a throwaway database. Tests replace Gemini,
Pinecone and YOLO with test doubles.

| Part | Status |
|---|---|
| Ingestion, alerts, Q&A, retry, retrieval data | Automated tests |
| Migration `0002` | Upgraded, downgraded and checked on PostgreSQL |
| Web page: upload, ask, download, reload | Headless Chromium with test doubles, run by hand |
| Real Gemini, Pinecone and YOLO with this version | **Not tested** |

First live check: upload a short clip, ask a counting question and a detail question, and compare
the answers with the video.

## Limits

- Uploaded files only, with no live camera or RTSP input.
- Run one backend process: the job queue and alert fan-out are in memory.
- One shared API key and no user accounts. `<video>` requests carry the key in the URL, where
  proxies may log it. Use HTTPS and real user login for any shared deployment.
- No delete or retention controls. Footage is stored on disk and frames are sent to Google, so
  check that you are allowed to do both. Free-tier data may be used by Google to improve products.
- Ultralytics YOLO is AGPL-3.0 (or a paid licence). Check this before commercial use.
