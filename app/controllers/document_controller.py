import asyncio
import logging
import json
from base64 import b64decode
from binascii import Error as Base64Error
from datetime import datetime, timedelta, timezone
from urllib.parse import quote
from typing import Literal
from anyio import move_on_after
from bson import ObjectId
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, Response, UploadFile
from pydantic import BaseModel, Field, ValidationError
from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError
from app.database import db
from app.services.rag_service import ingest_document
from app.services.storage_service import get_user_storage_stats
from app.controllers.auth_controller import get_current_user

router = APIRouter(prefix="/documents", tags=["Documents"])
MAX_FILE_BYTES = 10 * 1024 * 1024
UPLOAD_PART_BYTES = 3 * 1024 * 1024
DOWNLOAD_PART_BYTES = UPLOAD_PART_BYTES
LEGACY_UPLOAD_PART_BYTES = 3 * 512 * 1024
UPLOAD_LIFETIME = timedelta(minutes=30)
_upload_index_ready = False
logger = logging.getLogger(__name__)


class UploadStart(BaseModel):
    filename: str = Field(min_length=1, max_length=200)
    size: int = Field(gt=0, le=MAX_FILE_BYTES)
    role: str = Field(default="Notes", max_length=100)
    folder_id: str | None = None


class UploadPart(BaseModel):
    data: str = Field(max_length=UPLOAD_PART_BYTES * 4 // 3)


async def ensure_upload_index():
    global _upload_index_ready
    if not _upload_index_ready:
        await db["document_uploads"].create_index("expires_at", expireAfterSeconds=0)
        _upload_index_ready = True


async def validate_folder(user_id: str, folder_id: str | None) -> str | None:
    if not folder_id or folder_id in ("null", "undefined"):
        return None
    if not ObjectId.is_valid(folder_id):
        raise HTTPException(400, "Invalid folder_id")
    if not await db["folders"].find_one({"_id": ObjectId(folder_id), "user_id": user_id}, {"_id": 1}):
        raise HTTPException(404, "Target folder not found")
    return folder_id


async def finish_upload(request: Request, user_id: str, filename: str, data: bytes, role: str, folder_id: str | None):
    document = await ingest_document(
        user_id=user_id, filename=filename, file_bytes=data, role=role, folder_id=folder_id,
    )
    request.state.skip_activity = bool(document.get("already_exists"))
    request.state.activity_detail = document["title"]
    document["size_bytes"] = len(data)
    return {"document": document, "storage": await get_user_storage_stats(user_id)}


@router.post("/uploads", status_code=201)
async def start_upload(body: UploadStart, current_user: dict = Depends(get_current_user)):
    user_id = current_user["id"]
    folder_id = await validate_folder(user_id, body.folder_id)
    await ensure_upload_index()
    now = datetime.now(timezone.utc)
    upload_id = str(ObjectId())
    try:
        await db["document_uploads"].replace_one(
            {"_id": user_id, "expires_at": {"$lte": now}},
            {
                "_id": user_id, "upload_id": upload_id, "filename": body.filename, "size": body.size,
                "role": body.role, "folder_id": folder_id, "expires_at": now + UPLOAD_LIFETIME,
                "part_bytes": UPLOAD_PART_BYTES,
                "parts": {}, "part_sizes": {}, "completing": False,
            },
            upsert=True,
        )
    except DuplicateKeyError:
        raise HTTPException(409, "Another file upload is in progress. Finish it before starting a new one.")
    return {"upload_id": upload_id, "part_bytes": UPLOAD_PART_BYTES}


def active_upload(user_id: str, upload_id: str) -> dict:
    return {"_id": user_id, "upload_id": upload_id, "expires_at": {"$gt": datetime.now(timezone.utc)}}


@router.put("/uploads/{upload_id}/parts/{part}", status_code=204)
async def put_upload_part(upload_id: str, part: int, request: Request, current_user: dict = Depends(get_current_user)):
    if not 0 <= part < (MAX_FILE_BYTES + LEGACY_UPLOAD_PART_BYTES - 1) // LEGACY_UPLOAD_PART_BYTES:
        raise HTTPException(400, "Invalid upload part number.")
    binary = request.headers.get("content-type", "").split(";", 1)[0] == "application/octet-stream"
    limit = UPLOAD_PART_BYTES if binary else (UPLOAD_PART_BYTES * 4 // 3) + 1024
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > limit:
            raise HTTPException(413, "Upload part is too large.")
        payload.extend(chunk)
    try:
        data = bytes(payload) if binary else b64decode(UploadPart.model_validate(json.loads(payload)).data, validate=True)
    except (Base64Error, ValueError, ValidationError):
        raise HTTPException(400, "Invalid upload part data.")
    if not data or len(data) > UPLOAD_PART_BYTES:
        raise HTTPException(400, "Invalid upload part size.")
    sizes = []
    for part_bytes in (UPLOAD_PART_BYTES, LEGACY_UPLOAD_PART_BYTES):
        if len(data) <= part_bytes:
            end = part * part_bytes + len(data)
            expected = {"$gte": end} if len(data) == part_bytes else end
            sizes.append({"part_bytes": part_bytes if part_bytes == UPLOAD_PART_BYTES else {"$exists": False}, "size": expected})
    result = await db["document_uploads"].update_one(
        {**active_upload(current_user["id"], upload_id), "completing": False, "$or": sizes},
        {"$set": {f"parts.{part}": data, f"part_sizes.{part}": len(data)}},
    )
    if not result.matched_count:
        raise HTTPException(409, "Upload part does not match an active upload.")
    return Response(status_code=204)


@router.post("/uploads/{upload_id}/complete")
async def complete_upload(upload_id: str, request: Request, current_user: dict = Depends(get_current_user)):
    user_id = current_user["id"]
    query = active_upload(user_id, upload_id)
    uploads = db["document_uploads"]
    upload = await uploads.find_one_and_update(
        {**query, "completing": False}, {"$set": {"completing": True}}, return_document=ReturnDocument.AFTER,
    )
    if upload is None:
        raise HTTPException(409, "This upload is unavailable or is already being finalized.")
    try:
        size = upload["size"]
        part_bytes = upload.get("part_bytes", LEGACY_UPLOAD_PART_BYTES)
        parts = (size + part_bytes - 1) // part_bytes
        if any(upload["part_sizes"].get(str(part)) != min(part_bytes, size - part * part_bytes)
               for part in range(parts)):
            raise HTTPException(409, "Some file parts are missing. Upload them before finalizing.")
        folder_id = await validate_folder(user_id, upload["folder_id"])
        data = b"".join(upload["parts"][str(part)] for part in range(parts))
        result = await finish_upload(request, user_id, upload["filename"], data, upload["role"], folder_id)
    except (Exception, asyncio.CancelledError):
        with move_on_after(3, shield=True):
            try:
                await uploads.update_one(query, {"$set": {"completing": False}})
            except Exception:
                logger.exception("document_upload_unlock_failed upload_id=%s", upload_id)
        raise
    try:
        await uploads.delete_one(query)
    except Exception:
        logger.exception("document_upload_cleanup_failed upload_id=%s", upload_id)
    return result


@router.delete("/uploads/{upload_id}", status_code=204)
async def cancel_upload(upload_id: str, current_user: dict = Depends(get_current_user)):
    await db["document_uploads"].delete_one({**active_upload(current_user["id"], upload_id), "completing": False})
    return Response(status_code=204)



class RenameDocumentRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)


class MoveDocumentRequest(BaseModel):
    folder_id: str | None = None


class BulkMoveRequest(BaseModel):
    document_ids: list[str] = Field(default_factory=list)
    folder_ids: list[str] = Field(default_factory=list)
    target_folder_id: str | None = None


class BulkDeleteRequest(BaseModel):
    document_ids: list[str] = Field(default_factory=list)
    folder_ids: list[str] = Field(default_factory=list)


@router.get("/picker")
async def list_picker_items(
    kind: Literal["documents", "folders"],
    after: str | None = None,
    current_user: dict = Depends(get_current_user),
):
    query = {"user_id": current_user["id"]}
    if after:
        if not ObjectId.is_valid(after):
            raise HTTPException(400, "Invalid Library cursor.")
        query["_id"] = {"$gt": ObjectId(after)}
    projection = (
        {"title": 1, "folder_id": 1, "status": 1}
        if kind == "documents" else {"name": 1, "parent_id": 1, "ancestors": 1}
    )
    page_size = 400
    rows = await db[kind].find(query, projection).sort("_id", 1).limit(page_size + 1).to_list(length=page_size + 1)
    visible = rows[:page_size]
    next_cursor = str(visible[-1]["_id"]) if len(rows) > page_size else None
    return {"items": [{"id": str(row.pop("_id")), **row} for row in visible], "next_cursor": next_cursor}


@router.get("/storage")
async def get_storage_quota(current_user: dict = Depends(get_current_user)):
    """Returns per-user storage usage, total quota, remaining bytes, and counts."""
    stats = await get_user_storage_stats(current_user["id"])
    return {"storage": stats}


@router.get("")
async def list_documents(
    folder_id: str | None = Query(default=None),
    current_user: dict = Depends(get_current_user),
):
    user_id = current_user["id"]
    query: dict = {"user_id": user_id}
    if folder_id:
        query["folder_id"] = folder_id

    docs = await db["documents"].find(query, {"original": 0}).sort("created_at", -1).to_list(length=500)
    return {
        "documents": [
            {
                "id": str(d["_id"]),
                "title": d["title"],
                "file_type": d.get("file_type"),
                "role": d.get("role", "Notes"),
                "folder_id": d.get("folder_id"),
                "pages": d.get("pages", 0),
                "size_bytes": d.get("size_bytes", 0),
                "status": d.get("status", "ready"),
                "created_at": d.get("created_at"),
                "updated_at": d.get("updated_at"),
            }
            for d in docs
        ]
    }


@router.post("/upload")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    role: str = Form(default="Notes"),
    folder_id: str | None = Form(default=None),
    current_user: dict = Depends(get_current_user),
):
    user_id = current_user["id"]
    folder_id = await validate_folder(user_id, folder_id)
    file_bytes = await file.read(MAX_FILE_BYTES + 1)
    if len(file_bytes) > MAX_FILE_BYTES:
        raise HTTPException(413, "Each file must be 10 MB or smaller.")
    if not file_bytes:
        raise HTTPException(400, "Uploaded file is empty.")
    return await finish_upload(request, user_id, (file.filename or "Untitled file")[:200], file_bytes, role, folder_id)


@router.get("/{doc_id}/download", response_class=Response)
async def download_document(
    doc_id: str, part: int | None = Query(default=None, ge=0), current_user: dict = Depends(get_current_user),
):
    if not ObjectId.is_valid(doc_id):
        raise HTTPException(404, "File not found.")
    document = await db["documents"].find_one(
        {"_id": ObjectId(doc_id), "user_id": current_user["id"], "has_original": True},
        {"title": 1, "original": 1},
    )
    if not document or "original" not in document:
        raise HTTPException(404, "Original file is unavailable.")
    data = document["original"]
    headers = {
        "Content-Disposition": "attachment; filename*=UTF-8''" + quote(document["title"], safe=""),
        "Cache-Control": "private, no-store",
    }
    if part is not None:
        offset = part * DOWNLOAD_PART_BYTES
        if offset >= len(data):
            raise HTTPException(416, "File part is out of range.")
        end = min(offset + DOWNLOAD_PART_BYTES, len(data))
        headers["Content-Range"] = f"bytes {offset}-{end - 1}/{len(data)}"
        return Response(data[offset:end], status_code=206, media_type="application/octet-stream", headers=headers)
    return Response(data, media_type="application/octet-stream", headers=headers)


@router.patch("/{doc_id}/rename")
async def rename_document(
    doc_id: str,
    body: RenameDocumentRequest,
    request: Request,
    current_user: dict = Depends(get_current_user),
):
    """Renames a file and updates `doc_title` in all associated RAG chunks."""
    user_id = current_user["id"]
    if not ObjectId.is_valid(doc_id):
        raise HTTPException(status_code=400, detail="Invalid document id")

    new_title = body.title.strip()
    now = datetime.now(timezone.utc)

    res = await db["documents"].update_one(
        {"_id": ObjectId(doc_id), "user_id": user_id},
        {"$set": {"title": new_title, "updated_at": now}},
    )
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="File not found")

    await db["document_chunks"].update_many(
        {"document_id": doc_id, "user_id": user_id},
        {"$set": {"doc_title": new_title}},
    )
    request.state.activity_detail = new_title
    return {"message": "File renamed", "id": doc_id, "title": new_title}


@router.patch("/{doc_id}/move")
async def move_document(
    doc_id: str,
    body: MoveDocumentRequest,
    request: Request,
    current_user: dict = Depends(get_current_user),
):
    """Moves a single file (drag-and-drop or action menu) to `folder_id` (or root if None)."""
    user_id = current_user["id"]
    if not ObjectId.is_valid(doc_id):
        raise HTTPException(status_code=400, detail="Invalid document id")

    target_folder_id = body.folder_id
    if target_folder_id:
        if not ObjectId.is_valid(target_folder_id):
            raise HTTPException(status_code=400, detail="Invalid destination folder_id")
        dest = await db["folders"].find_one({"_id": ObjectId(target_folder_id), "user_id": user_id})
        if not dest:
            raise HTTPException(status_code=404, detail="Destination folder not found")

    document = await db["documents"].find_one_and_update(
        {"_id": ObjectId(doc_id), "user_id": user_id},
        {"$set": {"folder_id": target_folder_id, "updated_at": datetime.now(timezone.utc)}},
        projection={"title": 1},
    )
    if not document:
        raise HTTPException(status_code=404, detail="File not found")

    await db["document_chunks"].update_many(
        {"document_id": doc_id, "user_id": user_id},
        {"$set": {"folder_id": target_folder_id}},
    )
    request.state.activity_detail = document["title"]
    return {"message": "File moved", "id": doc_id, "folder_id": target_folder_id}


@router.post("/bulk-move")
async def bulk_move_items(
    body: BulkMoveRequest,
    current_user: dict = Depends(get_current_user),
):
    """Bulk-moves multiple selected files and folders into `target_folder_id`."""
    user_id = current_user["id"]
    target_id = body.target_folder_id
    new_ancestors: list[str] = []

    if target_id:
        if not ObjectId.is_valid(target_id):
            raise HTTPException(status_code=400, detail="Invalid target_folder_id")
        dest_folder = await db["folders"].find_one({"_id": ObjectId(target_id), "user_id": user_id})
        if not dest_folder:
            raise HTTPException(status_code=404, detail="Destination folder not found")
        new_ancestors = [*dest_folder.get("ancestors", []), str(dest_folder["_id"])]

    now = datetime.now(timezone.utc)
    moved_docs = 0
    moved_folders = 0

    # 1. Bulk move files
    valid_doc_obj_ids = [ObjectId(did) for did in body.document_ids if ObjectId.is_valid(did)]
    if valid_doc_obj_ids:
        res = await db["documents"].update_many(
            {"_id": {"$in": valid_doc_obj_ids}, "user_id": user_id},
            {"$set": {"folder_id": target_id, "updated_at": now}},
        )
        moved_docs = res.modified_count
        await db["document_chunks"].update_many(
            {"document_id": {"$in": body.document_ids}, "user_id": user_id},
            {"$set": {"folder_id": target_id}},
        )

    # 2. Bulk move folders (with cycle check per folder)
    for fid in body.folder_ids:
        if not ObjectId.is_valid(fid) or fid == target_id:
            continue
        if target_id and fid in new_ancestors:
            continue  # Skip circular move into own child

        folder_doc = await db["folders"].find_one({"_id": ObjectId(fid), "user_id": user_id})
        if not folder_doc:
            continue

        await db["folders"].update_one(
            {"_id": ObjectId(fid), "user_id": user_id},
            {"$set": {"parent_id": target_id, "ancestors": new_ancestors, "updated_at": now}},
        )
        moved_folders += 1

        descendants = await db["folders"].find(
            {"user_id": user_id, "ancestors": fid}
        ).to_list(length=1000)
        for desc in descendants:
            old_anc = desc.get("ancestors", [])
            idx = old_anc.index(fid)
            await db["folders"].update_one(
                {"_id": desc["_id"]},
                {"$set": {"ancestors": [*new_ancestors, *old_anc[idx:]], "updated_at": now}},
            )

    return {
        "message": f"Moved {moved_docs} file(s) and {moved_folders} folder(s)",
        "moved_documents": moved_docs,
        "moved_folders": moved_folders,
        "target_folder_id": target_id,
    }


@router.post("/bulk-delete")
async def bulk_delete_items(
    body: BulkDeleteRequest,
    current_user: dict = Depends(get_current_user),
):
    """Bulk-deletes selected files and nested folder subtrees, reclaiming storage space."""
    user_id = current_user["id"]

    # Collect all folder IDs including nested descendants
    all_folder_ids: set[str] = set()
    for fid in body.folder_ids:
        if ObjectId.is_valid(fid):
            all_folder_ids.add(fid)
            descendants = await db["folders"].find(
                {"user_id": user_id, "ancestors": fid},
                {"_id": 1},
            ).to_list(length=1000)
            for d in descendants:
                all_folder_ids.add(str(d["_id"]))

    # Find all documents explicitly selected OR inside any deleted folder
    doc_query_or: list[dict] = []
    valid_doc_obj_ids = [ObjectId(did) for did in body.document_ids if ObjectId.is_valid(did)]
    if valid_doc_obj_ids:
        doc_query_or.append({"_id": {"$in": valid_doc_obj_ids}})
    if all_folder_ids:
        doc_query_or.append({"folder_id": {"$in": list(all_folder_ids)}})

    deleted_docs = 0
    if doc_query_or:
        docs = await db["documents"].find(
            {"user_id": user_id, "$or": doc_query_or},
            {"_id": 1},
        ).to_list(length=2000)
        doc_id_strs = [str(d["_id"]) for d in docs]
        if doc_id_strs:
            await db["document_chunks"].delete_many(
                {"user_id": user_id, "document_id": {"$in": doc_id_strs}}
            )
            del_res = await db["documents"].delete_many(
                {"user_id": user_id, "_id": {"$in": [d["_id"] for d in docs]}}
            )
            deleted_docs = del_res.deleted_count

    deleted_folders = 0
    if all_folder_ids:
        f_res = await db["folders"].delete_many(
            {"user_id": user_id, "_id": {"$in": [ObjectId(fid) for fid in all_folder_ids]}}
        )
        deleted_folders = f_res.deleted_count

    storage = await get_user_storage_stats(user_id)
    return {
        "message": f"Deleted {deleted_docs} file(s) and {deleted_folders} folder(s)",
        "deleted_documents": deleted_docs,
        "deleted_folders": deleted_folders,
        "storage": storage,
    }


@router.delete("/{doc_id}")
async def delete_document(doc_id: str, request: Request, current_user: dict = Depends(get_current_user)):
    user_id = current_user["id"]
    if not ObjectId.is_valid(doc_id):
        raise HTTPException(status_code=400, detail="Invalid document id")

    document = await db["documents"].find_one_and_delete({"_id": ObjectId(doc_id), "user_id": user_id}, projection={"title": 1})
    if not document:
        raise HTTPException(status_code=404, detail="File not found")

    await db["document_chunks"].delete_many({"document_id": doc_id, "user_id": user_id})
    storage = await get_user_storage_stats(user_id)
    request.state.activity_detail = document["title"]
    return {"message": "File deleted", "storage": storage}
