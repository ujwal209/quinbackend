import asyncio

from bson import ObjectId
from fastapi import HTTPException
from app.database import db

# Default 100 MB per student (can be overridden per user document via `storage_quota_bytes`)
DEFAULT_QUOTA_BYTES = 100 * 1024 * 1024


async def get_user_storage_stats(user_id: str) -> dict:
    """Computes live storage usage, quota limit, file count, and folder count for a user."""

    pipeline = [
        {"$match": {"user_id": user_id}},
        {
            "$group": {
                "_id": None,
                "used_bytes": {"$sum": {"$ifNull": ["$size_bytes", 0]}},
                "file_count": {"$sum": 1},
                "indexed_count": {"$sum": {"$cond": [{"$eq": [{"$ifNull": ["$status", "ready"]}, "ready"]}, 1, 0]}},
            }
        },
    ]
    user_doc, agg, folder_count = await asyncio.gather(
        db["users"].find_one({"_id": ObjectId(user_id)}, {"storage_quota_bytes": 1}),
        db["documents"].aggregate(pipeline).to_list(length=1),
        db["folders"].count_documents({"user_id": user_id}),
    )
    quota_bytes = int((user_doc or {}).get("storage_quota_bytes") or DEFAULT_QUOTA_BYTES)
    used_bytes = int(agg[0]["used_bytes"]) if agg else 0
    file_count = int(agg[0]["file_count"]) if agg else 0

    remaining_bytes = max(0, quota_bytes - used_bytes)
    percentage = round((used_bytes / quota_bytes) * 100, 2) if quota_bytes > 0 else 0.0

    return {
        "used_bytes": used_bytes,
        "quota_bytes": quota_bytes,
        "remaining_bytes": remaining_bytes,
        "percentage": min(100.0, percentage),
        "file_count": file_count,
        "indexed_count": int(agg[0].get("indexed_count", 0)) if agg else 0,
        "folder_count": folder_count,
    }


async def assert_storage_available(user_id: str, incoming_bytes: int) -> dict:
    """Raises HTTP 413 if uploading `incoming_bytes` would exceed the user's storage quota."""
    stats = await get_user_storage_stats(user_id)
    if incoming_bytes > stats["remaining_bytes"]:
        used_mb = round(stats["used_bytes"] / (1024 * 1024), 2)
        quota_mb = round(stats["quota_bytes"] / (1024 * 1024), 2)
        incoming_mb = round(incoming_bytes / (1024 * 1024), 2)
        raise HTTPException(
            status_code=413,
            detail=(
                f"Storage limit exceeded ({used_mb} MB / {quota_mb} MB used). "
                f"This {incoming_mb} MB file exceeds your remaining space."
            ),
        )
    return stats
