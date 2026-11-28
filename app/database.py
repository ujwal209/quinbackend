import os
import logging
from dotenv import load_dotenv
from motor.motor_asyncio import AsyncIOMotorClient

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI", "")
if os.getenv("VERCEL") == "1" and not MONGODB_URI.strip():
    raise RuntimeError("Set MONGODB_URI in the Vercel project's environment variables.")
DB_NAME = os.getenv("DB_NAME", "quin_db")
EMBEDDING_DIMENSIONS = 1024
VECTOR_INDEX = "quin_vector_index"
VECTOR_FIELD = "embedding"

client = AsyncIOMotorClient(
    MONGODB_URI,
    maxPoolSize=10,
    minPoolSize=0,
    serverSelectionTimeoutMS=5000,
    connectTimeoutMS=4000,
    timeoutMS=12000,
    maxIdleTimeMS=90000,
)

db = client[DB_NAME]


async def ensure_vector_index(*, strict: bool = False):
    """Use the shared Voyage 4 index; older Gemini vectors stay in their own field."""
    try:
        existing = await db["document_chunks"].list_search_indexes().to_list(length=100)
        if any(index.get("name") == VECTOR_INDEX for index in existing):
            return

        await db["document_chunks"].create_search_index(
            {
                "name": VECTOR_INDEX,
                "type": "vectorSearch",
                "definition": {
                    "fields": [
                        {
                            "type": "vector",
                            "path": VECTOR_FIELD,
                            "numDimensions": EMBEDDING_DIMENSIONS,
                            "similarity": "cosine",
                        },
                        {"type": "filter", "path": "user_id"},
                        {"type": "filter", "path": "folder_id"},
                        {"type": "filter", "path": "document_id"},
                    ]
                },
            }
        )
        logging.getLogger(__name__).info("vector_index_created name=%s", VECTOR_INDEX)
    except Exception:
        logging.getLogger(__name__).exception("vector_index_setup_failed")
        if strict:
            raise
