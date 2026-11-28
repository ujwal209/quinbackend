import asyncio
from contextlib import asynccontextmanager
import logging
from time import monotonic
from fastapi import FastAPI, Request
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
from app.database import ensure_vector_index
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
async def log_document_upload(request: Request, call_next):
    if request.method != "POST" or not request.url.path.endswith("/documents/upload"):
        return await call_next(request)
    start = monotonic()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        logging.getLogger(__name__).info(
            "document_upload status=%s elapsed_ms=%d", status_code, (monotonic() - start) * 1000,
        )

app.add_middleware(WorkBudgetMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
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
