"""Time NVIDIA's model on your own frames. Run from the backend folder: python test_nvidia.py"""

import asyncio
import base64
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA

FRAMES = 10
PARALLEL = 5
PROMPT = (
    "Describe this surveillance frame in detail: people (position, clothing, posture, activity), "
    "objects, actions, interactions, surroundings and safety risks. Describe only what is visible."
)


async def describe(client: ChatNVIDIA, limit: asyncio.Semaphore, path: Path) -> bool:
    image = base64.b64encode(path.read_bytes()).decode()
    message = {"role": "user", "content": [
        {"type": "text", "text": PROMPT},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
    ]}
    async with limit:
        start = time.time()
        try:
            reply = await client.ainvoke([message])
        except Exception as exc:
            print(f"\n=== {path.name}: FAILED after {time.time() - start:.1f}s: {exc}")
            return False
    print(f"\n=== {path.name}: {time.time() - start:.1f}s {reply.usage_metadata}\n{reply.content}")
    return bool(reply.content)


async def main() -> None:
    load_dotenv(".env")
    frames = sorted(
        Path("storage/frames").glob("*/*.jpg"), key=lambda p: p.stat().st_mtime, reverse=True
    )[:FRAMES]
    if not frames:
        raise SystemExit("No frames in storage/frames. Upload a video first.")
    client = ChatNVIDIA(
        model="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        api_key=os.environ["NVIDIA_API_KEY"],
        temperature=0.2,
        max_completion_tokens=1500,
        model_kwargs={"chat_template_kwargs": {"enable_thinking": False}},
    )
    limit = asyncio.Semaphore(PARALLEL)
    start = time.time()
    results = await asyncio.gather(*(describe(client, limit, p) for p in frames))
    print(f"\n{sum(results)}/{len(frames)} frames described in {time.time() - start:.1f}s")


if __name__ == "__main__":
    asyncio.run(main())
