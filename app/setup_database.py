"""Prepare the database before sending traffic to a Vercel deployment."""
import asyncio

from app.controllers.activity_controller import ensure_activity_indexes
from app.database import client, ensure_vector_index


async def main():
    try:
        await ensure_vector_index(strict=True)
        await ensure_activity_indexes(strict=True)
    finally:
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
