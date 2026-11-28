from datetime import datetime, timezone
import logging
from app.database import db


async def get_health_status() -> dict:
    try:
        await db.command("ping")
        db_status = "connected"
        overall = "ok"
    except Exception as exc:
        logging.getLogger(__name__).warning("database_health_unavailable type=%s", type(exc).__name__)
        db_status = "unavailable"
        overall = "degraded"

    return {
        "status": overall,
        "service": "Quin AI API",
        "database": db_status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
