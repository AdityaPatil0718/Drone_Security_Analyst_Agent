"""Start the app: python run.py"""

import os
import sys

import uvicorn

import app.config  # noqa: F401  (loads .env)

if __name__ == "__main__":
    print("Google key found:", bool(os.getenv("GOOGLE_API_KEY")))
    uvicorn.run(
        "app.main:create_app",
        factory=True,
        port=8000,
        # psycopg cannot use the default Windows event loop
        loop="asyncio:SelectorEventLoop" if sys.platform == "win32" else "auto",
    )
