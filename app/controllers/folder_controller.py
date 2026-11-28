import asyncio
import re
from datetime import datetime, timezone
from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field
from app.database import db
from app.services.storage_service import get_user_storage_stats
from app.controllers.auth_controller import get_current_user

router = APIRouter(prefix="/folders", tags=["Folders"])


class CreateFolderRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    parent_id: str | None = None
    color: str | None = "#2563EB"


class RenameFolderRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)


class MoveFolderRequest(BaseModel):
    parent_id: str | None = None


def _serialize_folder(doc: dict, item_count: int = 0) -> dict:
    return {
        "id": str(doc["_id"]),
        "name": doc["name"],
        "parent_id": doc.get("parent_id"),
        "ancestors": doc.get("ancestors", []),
        "color": doc.get("color", "#2563EB"),
        "item_count": item_count,
        "document_count": item_count,
        "created_at": doc.get("created_at"),
        "updated_at": doc.get("updated_at"),
    }


async def _build_breadcrumbs(user_id: str, folder_doc: dict | None) -> list[dict]:
    crumbs = [{"id": None, "name": "My Drive"}]
    if not folder_doc:
        return crumbs

    ancestor_ids = folder_doc.get("ancestors", [])
    if ancestor_ids:
        obj_ids = [ObjectId(aid) for aid in ancestor_ids if ObjectId.is_valid(aid)]
        ancestors = await db["folders"].find(
            {"_id": {"$in": obj_ids}, "user_id": user_id},
            {"name": 1},
        ).to_list(length=len(obj_ids))
        name_map = {str(a["_id"]): a["name"] for a in ancestors}
        for aid in ancestor_ids:
            if aid in name_map:
                crumbs.append({"id": aid, "name": name_map[aid]})

    crumbs.append({"id": str(folder_doc["_id"]), "name": folder_doc["name"]})
    return crumbs


@router.get("")
@router.get("/")
async def list_all_folders(current_user: dict = Depends(get_current_user)):
    """Handles both GET /api/folders and GET /api/folders/."""
    user_id = current_user["id"]
    folders, doc_agg = await asyncio.gather(
        db["folders"].find({"user_id": user_id}).sort("name", 1).to_list(length=500),
        db["documents"].aggregate([
            {"$match": {"user_id": user_id, "folder_id": {"$ne": None}}},
            {"$group": {"_id": "$folder_id", "count": {"$sum": 1}}},
        ]).to_list(length=500),
    )

    folder_counts: dict[str, int] = {}
    for folder in folders:
        if parent_id := folder.get("parent_id"):
            folder_counts[parent_id] = folder_counts.get(parent_id, 0) + 1

    for row in doc_agg:
        fid = row["_id"]
        folder_counts[fid] = folder_counts.get(fid, 0) + row["count"]

    return {
        "folders": [_serialize_folder(f, folder_counts.get(str(f["_id"]), 0)) for f in folders]
    }


@router.get("/drive")
async def browse_drive_folder(
    folder_id: str | None = Query(default=None),
    search: str | None = Query(default=None),
    current_user: dict = Depends(get_current_user),
):
    user_id = current_user["id"]
    current_folder = None

    if folder_id:
        if not ObjectId.is_valid(folder_id):
            raise HTTPException(status_code=400, detail="Invalid folder_id")
        current_folder = await db["folders"].find_one({"_id": ObjectId(folder_id), "user_id": user_id})
        if not current_folder:
            raise HTTPException(status_code=404, detail="Folder not found")

    folder_query = {"user_id": user_id, "parent_id": folder_id}
    document_query = {"user_id": user_id, "folder_id": folder_id}
    if search and search.strip():
        regex = {"$regex": re.escape(search.strip()), "$options": "i"}
        folder_query = {"user_id": user_id, "name": regex}
        document_query = {"user_id": user_id, "title": regex}
    searching = "title" in document_query
    breadcrumbs, storage, child_folders, files = await asyncio.gather(
        _build_breadcrumbs(user_id, current_folder),
        get_user_storage_stats(user_id),
        db["folders"].find(folder_query).sort("name", 1).to_list(length=100 if searching else 200),
        db["documents"].find(document_query, {"original": 0})
        .sort("updated_at" if searching else "created_at", -1).to_list(length=200 if searching else 300),
    )

    unique_files = {}
    rank = {"ready": 3, "stored": 2, "processing": 1, "failed": 0}
    for file in files:
        key = file.get("file_hash") or str(file["_id"])
        current = unique_files.get(key)
        if current is None or rank.get(file.get("status", "ready"), 0) > rank.get(current.get("status", "ready"), 0):
            unique_files[key] = file

    serialized_files = [
        {
            "id": str(d["_id"]),
            "title": d["title"],
            "file_type": d.get("file_type"),
            "has_original": d.get("has_original", False),
            "role": d.get("role", "Notes"),
            "folder_id": d.get("folder_id"),
            "pages": d.get("pages", 0),
            "size_bytes": d.get("size_bytes", 0),
            "status": d.get("status", "ready"),
            "created_at": d.get("created_at"),
            "updated_at": d.get("updated_at"),
        }
        for d in unique_files.values()
    ]

    return {
        "current_folder": _serialize_folder(current_folder) if current_folder else None,
        "breadcrumbs": breadcrumbs,
        "storage": storage,
        "folders": [_serialize_folder(f) for f in child_folders],
        "files": serialized_files,
    }


@router.post("")
@router.post("/")
async def create_folder(body: CreateFolderRequest, request: Request, current_user: dict = Depends(get_current_user)):
    user_id = current_user["id"]
    clean_name = body.name.strip()
    ancestors: list[str] = []

    if body.parent_id:
        if not ObjectId.is_valid(body.parent_id):
            raise HTTPException(status_code=400, detail="Invalid parent_id")
        parent_doc = await db["folders"].find_one({"_id": ObjectId(body.parent_id), "user_id": user_id})
        if not parent_doc:
            raise HTTPException(status_code=404, detail="Parent folder not found")
        ancestors = [*parent_doc.get("ancestors", []), str(parent_doc["_id"])]

    now = datetime.now(timezone.utc)
    record = {
        "user_id": user_id,
        "name": clean_name,
        "parent_id": body.parent_id,
        "ancestors": ancestors,
        "color": body.color or "#2563EB",
        "created_at": now,
        "updated_at": now,
    }
    inserted = await db["folders"].insert_one(record)
    record["_id"] = inserted.inserted_id
    request.state.activity_detail = clean_name
    return {"folder": _serialize_folder(record, 0)}


@router.patch("/{folder_id}")
async def rename_folder(
    folder_id: str,
    body: RenameFolderRequest,
    request: Request,
    current_user: dict = Depends(get_current_user),
):
    if not ObjectId.is_valid(folder_id):
        raise HTTPException(status_code=400, detail="Invalid folder_id")

    res = await db["folders"].update_one(
        {"_id": ObjectId(folder_id), "user_id": current_user["id"]},
        {"$set": {"name": body.name.strip(), "updated_at": datetime.now(timezone.utc)}},
    )
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="Folder not found")
    request.state.activity_detail = body.name.strip()
    return {"message": "Folder renamed", "id": folder_id, "name": body.name.strip()}


@router.patch("/{folder_id}/move")
async def move_folder(
    folder_id: str,
    body: MoveFolderRequest,
    request: Request,
    current_user: dict = Depends(get_current_user),
):
    user_id = current_user["id"]
    if not ObjectId.is_valid(folder_id):
        raise HTTPException(status_code=400, detail="Invalid folder_id")

    folder = await db["folders"].find_one({"_id": ObjectId(folder_id), "user_id": user_id})
    if not folder:
        raise HTTPException(status_code=404, detail="Folder not found")

    new_parent_id = body.parent_id
    if new_parent_id == folder_id:
        raise HTTPException(status_code=400, detail="Cannot move a folder into itself")

    new_ancestors: list[str] = []
    if new_parent_id:
        if not ObjectId.is_valid(new_parent_id):
            raise HTTPException(status_code=400, detail="Invalid destination folder")
        dest_folder = await db["folders"].find_one({"_id": ObjectId(new_parent_id), "user_id": user_id})
        if not dest_folder:
            raise HTTPException(status_code=404, detail="Destination folder not found")

        if folder_id in dest_folder.get("ancestors", []):
            raise HTTPException(status_code=400, detail="Cannot move a folder inside its own subfolder")

        new_ancestors = [*dest_folder.get("ancestors", []), str(dest_folder["_id"])]

    now = datetime.now(timezone.utc)
    await db["folders"].update_one(
        {"_id": ObjectId(folder_id), "user_id": user_id},
        {"$set": {"parent_id": new_parent_id, "ancestors": new_ancestors, "updated_at": now}},
    )

    descendants = await db["folders"].find(
        {"user_id": user_id, "ancestors": folder_id}
    ).to_list(length=1000)

    for desc in descendants:
        old_anc = desc.get("ancestors", [])
        idx = old_anc.index(folder_id)
        updated_anc = [*new_ancestors, *old_anc[idx:]]
        await db["folders"].update_one(
            {"_id": desc["_id"]},
            {"$set": {"ancestors": updated_anc, "updated_at": now}},
        )

    request.state.activity_detail = folder["name"]
    return {"message": "Folder moved", "id": folder_id, "parent_id": new_parent_id}


@router.delete("/{folder_id}")
async def delete_folder_recursive(
    folder_id: str,
    request: Request,
    keep_files: bool = Query(default=False),
    current_user: dict = Depends(get_current_user),
):
    user_id = current_user["id"]
    if not ObjectId.is_valid(folder_id):
        raise HTTPException(status_code=400, detail="Invalid folder_id")

    root_folder = await db["folders"].find_one({"_id": ObjectId(folder_id), "user_id": user_id})
    if not root_folder:
        raise HTTPException(status_code=404, detail="Folder not found")

    descendants = await db["folders"].find(
        {"user_id": user_id, "ancestors": folder_id},
        {"_id": 1},
    ).to_list(length=1000)

    all_folder_ids = [folder_id, *[str(d["_id"]) for d in descendants]]
    all_folder_obj_ids = [ObjectId(fid) for fid in all_folder_ids]

    if keep_files:
        await db["documents"].update_many(
            {"user_id": user_id, "folder_id": {"$in": all_folder_ids}},
            {"$set": {"folder_id": None, "updated_at": datetime.now(timezone.utc)}},
        )
        await db["document_chunks"].update_many(
            {"user_id": user_id, "folder_id": {"$in": all_folder_ids}},
            {"$set": {"folder_id": None}},
        )
    else:
        docs_to_delete = await db["documents"].find(
            {"user_id": user_id, "folder_id": {"$in": all_folder_ids}},
            {"_id": 1},
        ).to_list(length=2000)
        doc_ids = [str(d["_id"]) for d in docs_to_delete]
        if doc_ids:
            await db["document_chunks"].delete_many(
                {"user_id": user_id, "document_id": {"$in": doc_ids}}
            )
            await db["documents"].delete_many(
                {"user_id": user_id, "_id": {"$in": [d["_id"] for d in docs_to_delete]}}
            )

    await db["folders"].delete_many({"user_id": user_id, "_id": {"$in": all_folder_obj_ids}})
    storage = await get_user_storage_stats(user_id)
    request.state.activity_detail = root_folder["name"]
    return {"message": "Folder deleted", "deleted_folders": len(all_folder_ids), "storage": storage}
