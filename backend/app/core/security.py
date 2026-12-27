import secrets

from fastapi import HTTPException, Request, status

from app.config import Settings


def key_matches(settings: Settings, supplied: str | None) -> bool:
    expected = settings.api_key.get_secret_value()
    if not expected:
        return True
    return secrets.compare_digest((supplied or "").encode(), expected.encode())


async def require_api_key(request: Request) -> None:
    """Header auth; GETs may use ?api_key= because <img>/<video> cannot send headers."""
    supplied = request.headers.get("x-api-key")
    if supplied is None and request.method == "GET":
        supplied = request.query_params.get("api_key")
    if not key_matches(request.app.state.container.settings, supplied):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key")
