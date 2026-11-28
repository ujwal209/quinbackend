"""Request limits for the single-function Vercel deployment."""
import asyncio
import logging
import os

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

ON_VERCEL = os.getenv("VERCEL") == "1"
VERCEL_UPLOAD_BYTES = 4 * 1024 * 1024
UPLOAD_WORK_SECONDS = 175
GENERATION_WORK_SECONDS = 235
logger = logging.getLogger(__name__)


class WorkBudgetMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        path = scope.get("path", "").rstrip("/")
        if scope["type"] != "http" or scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        upload = path.endswith(("/documents/upload", "/ai-packs"))
        heavy = upload or path.endswith(("/study-tools", "/revise", "/rollover"))
        if not heavy:
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        length = headers.get(b"content-length", b"")
        if ON_VERCEL and upload and length.isdigit() and int(length) > VERCEL_UPLOAD_BYTES:
            response = JSONResponse({"detail": "This upload exceeds Vercel’s 4 MB request allowance in Quin. Choose smaller files or use indexed Library PDFs."}, status_code=413)
            return await response(scope, receive, send)

        started = False

        async def tracked_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            async with asyncio.timeout(UPLOAD_WORK_SECONDS if upload else GENERATION_WORK_SECONDS):
                await self.app(scope, receive, tracked_send)
        except TimeoutError:
            logger.warning("request_budget_exhausted kind=%s", "upload" if upload else "generation")
            if started:
                raise
            response = JSONResponse(
                {"detail": "Quin couldn’t finish in time. Retry with fewer files, a smaller PDF, or fewer questions."},
                status_code=504,
            )
            await response(scope, receive, send)
