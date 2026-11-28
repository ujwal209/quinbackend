"""Prepare the database before sending traffic to a Vercel deployment."""
import asyncio

from app.controllers.activity_controller import ensure_activity_indexes
from app.controllers.document_controller import ensure_upload_index
from app.database import client, db, ensure_vector_index


async def main():
    try:
        await ensure_vector_index(strict=True)
        await asyncio.gather(
            ensure_activity_indexes(strict=True),
            ensure_upload_index(),
            db["documents"].create_index([("user_id", 1), ("created_at", -1)]),
            db["documents"].create_index([("user_id", 1), ("folder_id", 1), ("created_at", -1)]),
            db["documents"].create_index([("user_id", 1), ("file_hash", 1)]),
            db["study_tools"].create_index([("user_id", 1), ("activity.kind", 1)]),
            db["ai_packs"].create_index("user_id"),
            db["chat_sessions"].create_index([("user_id", 1), ("updated_at", -1)]),
            db["chat_sessions"].create_index([("user_id", 1), ("folder_id", 1), ("updated_at", -1)]),
            db["chat_projects"].create_index([("user_id", 1), ("created_at", 1)]),
            db["folders"].create_index([("user_id", 1), ("parent_id", 1)]),
            db["folders"].create_index([("user_id", 1), ("_id", 1)]),
            db["documents"].create_index([("user_id", 1), ("_id", 1)]),
            db["document_chunks"].create_index([("user_id", 1), ("document_id", 1), ("page", 1)]),
        )
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
