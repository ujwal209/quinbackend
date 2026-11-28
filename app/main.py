import asyncio
from contextlib import asynccontextmanager
import logging
from time import monotonic
from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from app.controllers import (
    activity_controller,
    ai_packs_controller,
    auth_controller,
    chat_controller,
    document_controller,
    folder_controller,
    health_controller,
    onboarding_controller,
    study_tools_controller,
)
from app.database import db, ensure_vector_index
from app.services.storage_service import get_user_storage_stats
from app.runtime import ON_VERCEL, WorkBudgetMiddleware

logging.basicConfig(level=logging.WARNING)
logging.getLogger("app").setLevel(logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not ON_VERCEL:
        await asyncio.gather(ensure_vector_index(), activity_controller.ensure_activity_indexes())
    yield


app = FastAPI(title="Quin AI API", lifespan=lifespan)


@app.middleware("http")
async def record_workspace_activity(request: Request, call_next):
    response = await call_next(request)
    await activity_controller.record_success(request, response.status_code)
    return response


@app.middleware("http")
async def log_request_latency(request: Request, call_next):
    start = monotonic()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["Server-Timing"] = f"app;dur={(monotonic() - start) * 1000:.1f}"
        return response
    finally:
        logging.getLogger(__name__).info(
            "request_ready method=%s route=%s status=%s elapsed_ms=%d", request.method,
            getattr(request.scope.get("route"), "path", "unmatched"), status_code, (monotonic() - start) * 1000,
        )

app.add_middleware(WorkBudgetMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Range"],
)

ROUTERS = [
    activity_controller.router,
    health_controller.router,
    ai_packs_controller.router,
    auth_controller.router,
    onboarding_controller.router,
    folder_controller.router,
    document_controller.router,
    chat_controller.router,
    study_tools_controller.router,
]

for r in ROUTERS:
    app.include_router(r, prefix="/api")
    app.include_router(r)


@app.get("/api/overview")
@app.get("/overview", include_in_schema=False)
async def overview(current_user: dict = Depends(auth_controller.get_current_user)):
    user_id = current_user["id"]
    storage, tools, packs, legacy_packs = await asyncio.gather(
        get_user_storage_stats(user_id),
        db["study_tools"].count_documents({"user_id": user_id, "activity.kind": {"$ne": "pack"}}),
        db["ai_packs"].count_documents({"user_id": user_id}),
        db["study_tools"].count_documents(ai_packs_controller.legacy_query(user_id)),
    )
    return {"storage": storage, "tools": tools, "packs": packs + legacy_packs}
