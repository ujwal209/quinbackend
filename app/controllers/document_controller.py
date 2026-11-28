from datetime import datetime, timezone
from urllib.parse import quote
from bson import ObjectId
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, Response, UploadFile
from pydantic import BaseModel, Field
from app.database import db
from app.services.rag_service import ingest_document
from app.services.storage_service import get_user_storage_stats
from app.controllers.auth_controller import get_current_user

router = APIRouter(prefix="/documents", tags=["Documents"])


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
    clean_folder_id = folder_id if folder_id and folder_id not in ("null", "undefined", "") else None

    if clean_folder_id:
        if not ObjectId.is_valid(clean_folder_id):
            raise HTTPException(status_code=400, detail="Invalid folder_id")
        exists = await db["folders"].find_one({"_id": ObjectId(clean_folder_id), "user_id": user_id})
        if not exists:
            raise HTTPException(status_code=404, detail="Target folder not found")

    limit = 10 * 1024 * 1024
    file_bytes = await file.read(limit + 1)
    if len(file_bytes) > limit:
        raise HTTPException(413, "Each file must be 10 MB or smaller.")
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    doc_summary = await ingest_document(
        user_id=user_id,
        filename=(file.filename or "Untitled file")[:200],
        file_bytes=file_bytes,
        role=role,
        folder_id=clean_folder_id,
    )
    request.state.skip_activity = bool(doc_summary.get("already_exists"))
    request.state.activity_detail = doc_summary["title"]
    doc_summary["size_bytes"] = len(file_bytes)
    storage = await get_user_storage_stats(user_id)
    return {"document": doc_summary, "storage": storage}


@router.get("/{doc_id}/download", response_class=Response)
async def download_document(doc_id: str, current_user: dict = Depends(get_current_user)):
    if not ObjectId.is_valid(doc_id):
        raise HTTPException(404, "File not found.")
    document = await db["documents"].find_one(
        {"_id": ObjectId(doc_id), "user_id": current_user["id"], "has_original": True},
        {"title": 1, "original": 1},
    )
    if not document or "original" not in document:
        raise HTTPException(404, "Original file is unavailable.")
    return Response(document["original"], media_type="application/octet-stream", headers={
        "Content-Disposition": "attachment; filename*=UTF-8''" + quote(document["title"], safe=""),
        "Cache-Control": "private, no-store",
    })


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
