import logging

from fastapi import APIRouter, BackgroundTasks, HTTPException
from sqlalchemy import select

from app.agents.chat_graph import MediaNotReady
from app.api.deps import ContainerDep, SessionDep
from app.models import Conversation
from app.schemas.chat import ChatRequest, ChatResponse, HistoryItem, HistoryRequest

router = APIRouter(prefix="/chat", tags=["chat"])
log = logging.getLogger(__name__)


@router.post("/query", response_model=ChatResponse)
async def query(
    request: ChatRequest, container: ContainerDep, background: BackgroundTasks
) -> ChatResponse:
    try:
        return await container.chat.ask(request, background)
    except MediaNotReady as exc:
        raise HTTPException(exc.status_code, str(exc)) from exc
    except Exception as exc:
        log.exception("Q&A failed", extra={"media_id": request.media_id})
        raise HTTPException(502, "The AI service could not answer. Please try again.") from exc


@router.post("/history", response_model=list[HistoryItem])
async def history(request: HistoryRequest, session: SessionDep) -> list[HistoryItem]:
    statement = select(Conversation).where(Conversation.session_id == request.session_id)
    if request.media_id:
        statement = statement.where(Conversation.media_id == request.media_id)
    rows = await session.scalars(statement.order_by(Conversation.created_at))
    return [
        HistoryItem(
            user_query=r.user_query, assistant_response=r.assistant_response,
            sources=r.sources_json, created_at=r.created_at,
        )
        for r in rows
    ]
