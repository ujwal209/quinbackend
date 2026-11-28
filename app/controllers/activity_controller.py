"""Account-scoped workspace activity."""
import asyncio
from datetime import datetime, timezone
import logging

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from app.controllers.auth_controller import get_current_user
from app.database import db

router = APIRouter(prefix="/activity", tags=["Activity"])
logger = logging.getLogger(__name__)

MUTATIONS = {
    ("POST", "/documents/uploads/{upload_id}/complete"): ("library", "File uploaded"),
    ("POST", "/documents/upload"): ("library", "File uploaded"),
    ("PATCH", "/documents/{doc_id}/rename"): ("library", "File renamed"),
    ("PATCH", "/documents/{doc_id}/move"): ("library", "File moved"),
    ("DELETE", "/documents/{doc_id}"): ("library", "File deleted"),
    ("POST", "/documents/bulk-move"): ("library", "Library items moved"),
    ("POST", "/documents/bulk-delete"): ("library", "Library items deleted"),
    ("POST", "/folders"): ("library", "Folder created"),
    ("PATCH", "/folders/{folder_id}"): ("library", "Folder renamed"),
    ("PATCH", "/folders/{folder_id}/move"): ("library", "Folder moved"),
    ("DELETE", "/folders/{folder_id}"): ("library", "Folder deleted"),
    ("POST", "/ai-packs"): ("ai-packs", "AI pack created"),
    ("PATCH", "/ai-packs/{item_id}"): ("ai-packs", "AI pack updated"),
    ("DELETE", "/ai-packs/{item_id}"): ("ai-packs", "AI pack deleted"),
    ("POST", "/study-tools"): ("study-tools", "Study tool created"),
    ("POST", "/study-tools/{item_id}/revise"): ("study-tools", "Study tool revised"),
    ("POST", "/study-tools/{item_id}/reform"): ("study-tools", "Reform chat created"),
    ("PATCH", "/study-tools/{item_id}/reform/{session_id}"): ("study-tools", "Reform chat updated"),
    ("DELETE", "/study-tools/{item_id}/reform/{session_id}"): ("study-tools", "Reform chat deleted"),
    ("PATCH", "/study-tools/{item_id}"): ("study-tools", "Study tool renamed"),
    ("PATCH", "/study-tools/{item_id}/graph"): ("study-tools", "Graph settings saved"),
    ("DELETE", "/study-tools/{item_id}"): ("study-tools", "Study tool deleted"),
    ("POST", "/chat/projects"): ("chat", "Chat project created"),
    ("PATCH", "/chat/sessions/{session_id}/project"): ("chat", "Chat project updated"),
    ("PATCH", "/chat/sessions/{session_id}/archive"): ("chat", "Chat archive status updated"),
    ("DELETE", "/chat/sessions/{session_id}"): ("chat", "Chat deleted"),
}


async def ensure_activity_indexes(*, strict: bool = False):
    try:
        await db["activity"].create_index([("user_id", 1), ("created_at", -1), ("_id", -1)])
        await db["activity"].create_index([("user_id", 1), ("read", 1), ("created_at", 1)])
    except Exception as exc:
        logger.warning("activity_index_setup_failed type=%s", type(exc).__name__)
        if strict:
            raise


async def record_success(request: Request, status_code: int):
    user_id = getattr(request.state, "activity_user_id", None)
    if not user_id or not 200 <= status_code < 300 or getattr(request.state, "skip_activity", False):
        return
    route = getattr(request.scope.get("route"), "path", "").removeprefix("/api").removeprefix("/api").rstrip("/")
    operation = MUTATIONS.get((request.method, route))
    if not operation:
        return
    area, title = operation
    try:
        await asyncio.wait_for(db["activity"].insert_one({
            "user_id": user_id, "area": area, "title": getattr(request.state, "activity_title", title),
            "detail": getattr(request.state, "activity_detail", ""),
            "created_at": datetime.now(timezone.utc), "read": False,
        }), timeout=2)
    except Exception as exc:
        logger.warning("activity_record_failed area=%s type=%s", area, type(exc).__name__)


@router.get("")
async def list_activity(current_user: dict = Depends(get_current_user)):
    query = {"user_id": current_user["id"]}
    items, unread = await asyncio.gather(
        db["activity"].find(query, {"user_id": 0}).sort([("created_at", -1), ("_id", -1)]).to_list(length=40),
        db["activity"].count_documents({**query, "read": False}),
    )
    for item in items:
        item["id"] = str(item.pop("_id"))
        item["created_at"] = item["created_at"].replace(tzinfo=timezone.utc)
    return {"items": items, "unread": unread}


class ReadActivity(BaseModel):
    through: datetime


@router.patch("/read")
async def mark_read(body: ReadActivity, current_user: dict = Depends(get_current_user)):
    await db["activity"].update_many({"user_id": current_user["id"], "created_at": {"$lte": body.through}, "read": False},
                                     {"$set": {"read": True}})
    return {"ok": True}


@router.delete("", status_code=204)
async def clear_activity(current_user: dict = Depends(get_current_user)):
    await db["activity"].delete_many({"user_id": current_user["id"]})
