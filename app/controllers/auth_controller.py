import logging
import jwt
from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, EmailStr, Field
from app.services import auth_service
from app.utils.security import decode_access_token
from typing import Optional

router = APIRouter(prefix="/api/auth", tags=["Authentication"])
bearer_scheme = HTTPBearer(auto_error=False)
logger = logging.getLogger(__name__)


class SignupBody(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=100)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=128)


class VerifyEmailBody(BaseModel):
    email: EmailStr
    code: str = Field(..., min_length=6, max_length=6)


class ResendCodeBody(BaseModel):
    email: EmailStr


class LoginBody(BaseModel):
    email: EmailStr
    password: str


class ForgotPasswordBody(BaseModel):
    email: EmailStr


class ResetPasswordBody(BaseModel):
    email: EmailStr
    code: str = Field(..., min_length=6, max_length=6)
    new_password: str = Field(..., min_length=6, max_length=128)


class OnboardingUpdateBody(BaseModel):
    institution_name: Optional[str] = None
    degree: Optional[str] = None
    year: Optional[str] = None
    semester: Optional[str] = None
    stream: Optional[str] = None
    primary_goal: Optional[str] = None
    target_exam_date: Optional[str] = None
    daily_study_minutes: Optional[int] = None
    preferred_answer_style: Optional[str] = None
    weak_areas: Optional[list[str]] = None
    subjects: Optional[list[str]] = None


class UpdateProfileBody(BaseModel):
    full_name: Optional[str] = Field(None, min_length=2, max_length=100)
    onboarding: Optional[OnboardingUpdateBody] = None


async def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> dict:
    if not credentials:
        logger.warning("auth_rejected reason=missing_bearer")
        raise HTTPException(401, "Please sign in to continue.")
    try:
        payload = decode_access_token(credentials.credentials)
        user_id = payload.get("sub")
        if not user_id or not ObjectId.is_valid(user_id):
            raise HTTPException(status_code=401, detail="Invalid token.")
    except jwt.PyJWTError as exc:
        logger.warning("auth_rejected reason=%s", type(exc).__name__)
        raise HTTPException(status_code=401, detail="Session expired. Please sign in again.")

    user = await auth_service.get_user_by_id(user_id)
    request.state.activity_user_id = user_id
    return user


@router.post("/signup", status_code=status.HTTP_201_CREATED)
async def signup(body: SignupBody):
    return await auth_service.register_user(body.full_name, body.email, body.password)


@router.post("/verify-email")
async def verify_email(body: VerifyEmailBody):
    return await auth_service.verify_email_code(body.email, body.code)


@router.post("/resend-verification")
async def resend_verification(body: ResendCodeBody):
    return await auth_service.resend_verification_code(body.email)


@router.post("/login")
async def login(body: LoginBody):
    return await auth_service.login_user(body.email, body.password)


@router.post("/forgot-password")
async def forgot_password(body: ForgotPasswordBody):
    return await auth_service.request_password_reset(body.email)


@router.post("/reset-password")
async def reset_password(body: ResetPasswordBody):
    return await auth_service.confirm_password_reset(
        body.email, body.code, body.new_password
    )


@router.get("/me")
async def me(current_user: dict = Depends(get_current_user)):
    """Returns full user state including is_verified, is_onboarded, and next_step."""
    return {"user": current_user}


@router.patch("/profile")
async def update_profile(
    body: UpdateProfileBody,
    current_user: dict = Depends(get_current_user),
):
    payload = body.model_dump(exclude_none=True)
    return await auth_service.update_user_profile(current_user["id"], payload)
