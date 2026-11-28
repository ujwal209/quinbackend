from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from app.controllers.auth_controller import get_current_user
from app.services import onboarding_service

router = APIRouter(prefix="/api/onboarding", tags=["Onboarding"])


class OnboardingCompleteBody(BaseModel):
    institution_name: str = Field(default="", max_length=150)
    degree: str = Field(default="B.Tech / B.E.", max_length=100)
    year: str = Field(..., min_length=1, max_length=50)
    semester: str = Field(default="", max_length=50)
    stream: str = Field(..., min_length=1, max_length=100)
    primary_goal: str = Field(default="finals", max_length=100)
    target_exam_date: str | None = Field(default=None, description="ISO date e.g. 2026-12-15")
    daily_study_minutes: int = Field(default=45, ge=5, le=720)
    preferred_answer_style: str = Field(
        default="exam_structured",
        description="exam_structured | concise_bullets | step_by_step",
    )
    weak_areas: list[str] = Field(
        default_factory=list,
        description="e.g. ['Derivations', 'Numerical Problems', 'Viva Questions']",
    )
    subjects: list[str] = Field(default_factory=list)


@router.get("/status")
async def onboarding_status(current_user: dict = Depends(get_current_user)):
    return await onboarding_service.get_onboarding_profile(current_user["id"])


@router.post("/complete")
async def complete_onboarding(
    body: OnboardingCompleteBody,
    current_user: dict = Depends(get_current_user),
):
    return await onboarding_service.save_onboarding_profile(
        current_user["id"], body.model_dump()
    )