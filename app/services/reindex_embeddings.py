"""Backfill existing chunks using python -m app.services.reindex_embeddings."""
import asyncio

from pymongo import UpdateOne
from app.database import VECTOR_FIELD, db, ensure_vector_index
from app.services.rag_service import embed_texts


async def backfill() -> None:
    await ensure_vector_index()
    chunks = db["document_chunks"]
    pending = {VECTOR_FIELD: {"$exists": False}, "text": {"$type": "string"}}
    migrated = 0
    while batch := await chunks.find(pending, {"text": 1}).limit(32).to_list(length=32):
        vectors = await embed_texts([chunk["text"] for chunk in batch])
        result = await chunks.bulk_write([
            UpdateOne({"_id": chunk["_id"], **pending}, {"$set": {VECTOR_FIELD: vector}})
            for chunk, vector in zip(batch, vectors, strict=True)
        ])
        migrated += result.modified_count
    print(f"Backfilled {migrated} document chunks.")


if __name__ == "__main__":
    asyncio.run(backfill())
