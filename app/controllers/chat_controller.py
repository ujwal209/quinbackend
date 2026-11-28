import asyncio
import json
import logging
import traceback
from datetime import datetime, timezone
from time import monotonic
from typing import Literal, Optional
from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from app.agents.study_activities import ActivityKind
from app.controllers.auth_controller import get_current_user
from app.database import db

router = APIRouter(prefix="/api/chat", tags=["Study Chat"])


class ChatStreamRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=6000, description="Student's question or study request")
    session_id: Optional[str] = Field(default=None, description="Existing chat session ID")
    folder_id: Optional[str] = Field(default=None, description="Restrict RAG search to this folder")
    document_ids: list[str] = Field(default_factory=list, max_length=5000, description="Specific selected document IDs")
    all_documents: bool = False
    project_id: Optional[str] = None
    regenerate: bool = False
    activity_kind: ActivityKind | None = None
    agent_mode: Literal["study", "math", "web", "research"] = "study"
    web_search: bool = False
    deep_research: bool = Field(default=False, description="Enable Tavily deep web research tool")


@router.post("/stream")
async def stream_chat(body: ChatStreamRequest, current_user: dict = Depends(get_current_user)):
    user_id = current_user["id"]
    started = monotonic()
    if body.regenerate and not body.session_id:
        raise HTTPException(400, "Select a saved answer to regenerate.")
    checks = []
    if body.session_id:
        checks.append(owned_session(body.session_id, user_id))
    if body.project_id:
        checks.append(owned_project(body.project_id, user_id))
    results = await asyncio.gather(*checks)
    session_doc = results[0] if body.session_id else None
    logger = logging.getLogger(__name__)
    logger.info("chat_stream_ready elapsed_ms=%d", (monotonic() - started) * 1000)

    async def event_generator():
        # Forces Android OkHttp & reverse proxies to open the stream immediately
        yield f": {' ' * 2048}\n\n"
        try:
            async with asyncio.timeout(44):
                from app.agents.study_agent import stream_study_agent

                async for chunk in stream_study_agent(user_id=user_id, session_doc=session_doc, **body.model_dump()):
                    yield chunk
        except TimeoutError:
            payload = {"type": "error", "message": "Quin didn’t finish in time. Try again, narrow the topic, or switch from Deep Search to Web Search."}
            yield f"data: {json.dumps(payload)}\n\n"
        except Exception as exc:
            location = traceback.extract_tb(exc.__traceback__)[-1]
            logging.getLogger(__name__).error(
                "chat_stream_failed type=%s status=%s function=%s line=%s",
                type(exc).__name__, getattr(exc, "status_code", None), location.name, location.lineno,
            )
            payload = {"type": "error", "message": "Quin could not finish this answer. Try again shortly."}
            yield f"data: {json.dumps(payload)}\n\n"
        finally:
            logger.info("chat_stream_closed elapsed_ms=%d", (monotonic() - started) * 1000)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
@router.get("/sessions")
async def list_chat_sessions(
    folder_id: Optional[str] = None,
    archived: bool = False,
    current_user: dict = Depends(get_current_user),
):
    query: dict = {"user_id": current_user["id"], "archived": True if archived else {"$ne": True}}
    if folder_id:
        query["folder_id"] = folder_id
    sessions = await db["chat_sessions"].aggregate([
        {"$match": query},
        {"$sort": {"updated_at": -1}},
        {"$project": {
            "project_id": 1, "title": 1, "folder_id": 1, "carried_summary": 1, "updated_at": 1,
            "message_count": {"$size": {"$ifNull": ["$messages", []]}},
        }},
    ]).to_list(length=None)
    return {
        "sessions": [
            {
                "id": str(s["_id"]),
                "project_id": s.get("project_id"),
                "title": s.get("title", "Study Chat"),
                "folder_id": s.get("folder_id"),
                "carried_summary": s.get("carried_summary"),
                "message_count": s["message_count"],
                "updated_at": s["updated_at"].isoformat(),
            }
            for s in sessions
        ]
    }


@router.get("/sessions/{session_id}")
async def get_chat_session(
    session_id: str,
    current_user: dict = Depends(get_current_user),
):
    if not ObjectId.is_valid(session_id):
        raise HTTPException(status_code=400, detail="Invalid session ID.")
    session = await db["chat_sessions"].find_one({"_id": ObjectId(session_id), "user_id": current_user["id"]})
    if not session:
        raise HTTPException(status_code=404, detail="Chat session not found.")
    return {
        "id": str(session["_id"]),
        "title": session.get("title"),
        "project_id": session.get("project_id"),
        "carried_summary": session.get("carried_summary"),
        "messages": session.get("messages", []),
    }


@router.post("/sessions/{session_id}/rollover")
async def manual_rollover_session(
    session_id: str,
    current_user: dict = Depends(get_current_user),
):
    """Manually summarizes the current chat and starts a fresh session seeded with the summary."""
    if not ObjectId.is_valid(session_id):
        raise HTTPException(status_code=400, detail="Invalid session ID.")
    session = await db["chat_sessions"].find_one({"_id": ObjectId(session_id), "user_id": current_user["id"]})
    if not session:
        raise HTTPException(status_code=404, detail="Chat session not found.")

    from app.agents.study_agent import summarize_and_rollover_session

    result = await summarize_and_rollover_session(
        current_user["id"],
        session_id,
        session.get("messages", []),
        session.get("folder_id"),
        session.get("project_id"),
    )
    return {"message": "Started new chat with summary.", **result}

class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class ProjectAssignment(BaseModel):
    project_id: Optional[str] = None


async def owned_project(project_id: str, user_id: str) -> dict:
    if ObjectId.is_valid(project_id):
        project = await db["chat_projects"].find_one({"_id": ObjectId(project_id), "user_id": user_id})
        if project:
            return project
    raise HTTPException(404, "Project not found.")


async def owned_session(session_id: str, user_id: str, include_archived: bool = False) -> dict:
    if ObjectId.is_valid(session_id):
        query = {"_id": ObjectId(session_id), "user_id": user_id}
        if not include_archived:
            query["archived"] = {"$ne": True}
        session = await db["chat_sessions"].find_one(query)
        if session:
            return session
    raise HTTPException(404, "Chat session not found.")


@router.get("/projects")
async def list_projects(current_user: dict = Depends(get_current_user)):
    projects = await db["chat_projects"].find({"user_id": current_user["id"]}).sort("name", 1).to_list(length=None)
    return {"projects": [{"id": str(project["_id"]), "name": project["name"]} for project in projects]}


@router.post("/projects", status_code=201)
async def create_project(body: ProjectCreate, request: Request, current_user: dict = Depends(get_current_user)):
    name = body.name.strip()
    if not name:
        raise HTTPException(422, "Enter a project name.")
    result = await db["chat_projects"].insert_one({"user_id": current_user["id"], "name": name})
    request.state.activity_detail = name
    return {"id": str(result.inserted_id), "name": name}


@router.patch("/sessions/{session_id}/project")
async def assign_project(session_id: str, body: ProjectAssignment, request: Request, current_user: dict = Depends(get_current_user)):
    user_id = current_user["id"]
    session = await owned_session(session_id, user_id)
    if body.project_id is not None:
        await owned_project(body.project_id, user_id)
    result = await db["chat_sessions"].update_one(
        {"_id": session["_id"], "user_id": user_id, "archived": {"$ne": True}},
        {"$set": {"project_id": body.project_id}},
    )
    if not result.matched_count:
        raise HTTPException(404, "Chat session not found.")
    request.state.activity_detail = session.get("title") or "Study Chat"
    return {"project_id": body.project_id}


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str, request: Request, current_user: dict = Depends(get_current_user)):
    user_id = current_user["id"]
    session = await owned_session(session_id, user_id, include_archived=True)
    await db["chat_sessions"].delete_one({"_id": session["_id"], "user_id": user_id})
    request.state.activity_detail = session.get("title") or "Study Chat"
    return {"message": "Chat deleted."}


class ArchiveRequest(BaseModel):
    archived: bool


@router.patch("/sessions/{session_id}/archive")
async def archive_session(session_id: str, body: ArchiveRequest, request: Request, current_user: dict = Depends(get_current_user)):
    user_id = current_user["id"]
    session = await owned_session(session_id, user_id, include_archived=True)
    await db["chat_sessions"].update_one(
        {"_id": session["_id"], "user_id": user_id},
        {"$set": {"archived": body.archived, "updated_at": datetime.now(timezone.utc)}},
    )
    request.state.activity_detail = session.get("title") or "Study Chat"
    request.state.activity_title = "Chat archived" if body.archived else "Chat restored"
    return {"archived": body.archived}
