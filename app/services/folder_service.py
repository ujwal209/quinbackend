from datetime import datetime, timezone
from bson import ObjectId
from fastapi import HTTPException, status
from app.database import db


def _serialize_folder(doc: dict, doc_count: int = 0) -> dict:
    return {
        "id": str(doc["_id"]),
        "name": doc["name"],
        "subject_code": doc.get("subject_code", ""),
        "color": doc.get("color", "#2563EB"),
        "document_count": doc_count,
        "created_at": doc["created_at"].isoformat(),
        "updated_at": doc["updated_at"].isoformat(),
    }


async def create_folder(user_id: str, name: str, subject_code: str = "", color: str = "#2563EB") -> dict:
    clean_name = name.strip()
    existing = await db["folders"].find_one({"user_id": user_id, "name": clean_name})
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A folder with this name already exists.",
        )

    now = datetime.now(timezone.utc)
    folder_doc = {
        "user_id": user_id,
        "name": clean_name,
        "subject_code": subject_code.strip(),
        "color": color.strip() or "#2563EB",
        "created_at": now,
        "updated_at": now,
    }
    res = await db["folders"].insert_one(folder_doc)
    folder_doc["_id"] = res.inserted_id
    return _serialize_folder(folder_doc, 0)


async def list_folders(user_id: str) -> list[dict]:
    cursor = db["folders"].find({"user_id": user_id}).sort("updated_at", -1)
    folders = await cursor.to_list(length=100)
    results = []
    for f in folders:
        fid = str(f["_id"])
        count = await db["documents"].count_documents({"user_id": user_id, "folder_id": fid})
        results.append(_serialize_folder(f, count))
    return results


async def rename_folder(user_id: str, folder_id: str, name: str, color: str | None = None) -> dict:
    if not ObjectId.is_valid(folder_id):
        raise HTTPException(status_code=400, detail="Invalid folder ID.")
    updates: dict = {"name": name.strip(), "updated_at": datetime.now(timezone.utc)}
    if color:
        updates["color"] = color.strip()

    res = await db["folders"].update_one(
        {"_id": ObjectId(folder_id), "user_id": user_id},
        {"$set": updates},
    )
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="Folder not found.")

    folder = await db["folders"].find_one({"_id": ObjectId(folder_id)})
    count = await db["documents"].count_documents({"user_id": user_id, "folder_id": folder_id})
    return _serialize_folder(folder, count)


async def delete_folder(user_id: str, folder_id: str, delete_documents: bool = False) -> dict:
    if not ObjectId.is_valid(folder_id):
        raise HTTPException(status_code=400, detail="Invalid folder ID.")

    res = await db["folders"].delete_one({"_id": ObjectId(folder_id), "user_id": user_id})
    if res.deleted_count == 0:
        raise HTTPException(status_code=404, detail="Folder not found.")

    if delete_documents:
        await db["documents"].delete_many({"user_id": user_id, "folder_id": folder_id})
        await db["document_chunks"].delete_many({"user_id": user_id, "folder_id": folder_id})
    else:
        # Move orphaned docs to root (folder_id = None)
        await db["documents"].update_many(
            {"user_id": user_id, "folder_id": folder_id},
            {"$set": {"folder_id": None}},
        )
        await db["document_chunks"].update_many(
            {"user_id": user_id, "folder_id": folder_id},
            {"$set": {"folder_id": None}},
        )

    return {"message": "Folder deleted successfully."}


async def move_document_to_folder(user_id: str, document_id: str, target_folder_id: str | None) -> dict:
    if not ObjectId.is_valid(document_id):
        raise HTTPException(status_code=400, detail="Invalid document ID.")

    if target_folder_id:
        if not ObjectId.is_valid(target_folder_id):
            raise HTTPException(status_code=400, detail="Invalid target folder ID.")
        folder = await db["folders"].find_one({"_id": ObjectId(target_folder_id), "user_id": user_id})
        if not folder:
            raise HTTPException(status_code=404, detail="Target folder not found.")

    res = await db["documents"].update_one(
        {"_id": ObjectId(document_id), "user_id": user_id},
        {"$set": {"folder_id": target_folder_id, "updated_at": datetime.now(timezone.utc)}},
    )
    if res.matched_count == 0:
        raise HTTPException(status_code=404, detail="Document not found.")

    # Keep vector chunk metadata synchronized for Atlas Vector Search pre-filtering
    await db["document_chunks"].update_many(
        {"user_id": user_id, "document_id": document_id},
        {"$set": {"folder_id": target_folder_id}},
    )
    return {"message": "Document moved successfully.", "folder_id": target_folder_id}