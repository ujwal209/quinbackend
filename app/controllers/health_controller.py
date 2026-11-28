from fastapi import APIRouter, status
from fastapi.responses import JSONResponse
from app.services.health_service import get_health_status

router = APIRouter(prefix="/api", tags=["Health"])


@router.get("/")
async def root():
    return {"message": "Quin AI backend is running"}


@router.get("/health")
async def health_check():
    data = await get_health_status()
    code = (
        status.HTTP_200_OK
        if data["status"] == "ok"
        else status.HTTP_503_SERVICE_UNAVAILABLE
    )
    return JSONResponse(status_code=code, content=data)