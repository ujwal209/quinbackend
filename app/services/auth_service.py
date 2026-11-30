from datetime import datetime, timedelta, timezone
from bson import ObjectId
from fastapi import HTTPException, status
from app.database import db
from app.utils.email_sender import (
    send_password_reset_email,
    send_verification_code_email,
)
from app.utils.security import (
    create_access_token,
    generate_otp_code,
    hash_password,
    verify_password,
)

OTP_EXPIRY_MINUTES = 10
RESEND_COOLDOWN_SECONDS = 45
VERIFICATION_EMAIL_FAILED = "We couldn’t send the verification email. Please request a new code."


async def _deliver_verification_code(user: dict, code: str) -> bool:
    if await send_verification_code_email(user["email"], user["full_name"], code):
        return True

    # Only clear the cooldown for this attempt. A newer code may already be in flight.
    await db["users"].update_one(
        {"_id": user["_id"], "verification_code": code},
        {"$unset": {"last_otp_sent_at": ""}},
    )
    return False


def compute_next_step(user: dict) -> str:
    if not user.get("is_verified", False):
        return "verify_email"
    if not user.get("is_onboarded", False):
        return "onboarding"
    return "workspace"


def serialize_user(user: dict) -> dict:
    return {
        "id": str(user["_id"]),
        "full_name": user["full_name"],
        "email": user["email"],
        "is_verified": user.get("is_verified", False),
        "is_onboarded": user.get("is_onboarded", False),
        "next_step": compute_next_step(user),
        "onboarding": user.get("onboarding", None),
        "created_at": user["created_at"].isoformat(),
    }


async def register_user(full_name: str, email: str, password: str) -> dict:
    normalized_email = email.lower().strip()
    now = datetime.now(timezone.utc)
    otp_code = generate_otp_code()
    otp_expires = now + timedelta(minutes=OTP_EXPIRY_MINUTES)

    existing = await db["users"].find_one({"email": normalized_email})

    # If user signed up earlier but NEVER verified email, refresh OTP & allow resuming smoothly
    if existing:
        if existing.get("is_verified", False):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists. Please sign in.",
            )

        await db["users"].update_one(
            {"_id": existing["_id"]},
            {
                "$set": {
                    "full_name": full_name.strip(),
                    "password_hash": hash_password(password),
                    "verification_code": otp_code,
                    "verification_expires_at": otp_expires,
                    "last_otp_sent_at": now,
                    "updated_at": now,
                }
            },
        )
        updated = await db["users"].find_one({"_id": existing["_id"]})
        email_sent = await _deliver_verification_code(updated, otp_code)
        token = create_access_token(str(updated["_id"]), normalized_email)
        return {
            "message": "Your verification email was accepted for delivery." if email_sent else VERIFICATION_EMAIL_FAILED,
            "email_sent": email_sent,
            "access_token": token,
            "token_type": "bearer",
            "user": serialize_user(updated),
        }

    new_user = {
        "full_name": full_name.strip(),
        "email": normalized_email,
        "password_hash": hash_password(password),
        "is_verified": False,
        "is_onboarded": False,
        "verification_code": otp_code,
        "verification_expires_at": otp_expires,
        "last_otp_sent_at": now,
        "reset_code": None,
        "reset_expires_at": None,
        "onboarding": None,
        "created_at": now,
        "updated_at": now,
    }

    result = await db["users"].insert_one(new_user)
    new_user["_id"] = result.inserted_id

    email_sent = await _deliver_verification_code(new_user, otp_code)
    token = create_access_token(str(result.inserted_id), normalized_email)

    return {
        "message": "Your verification email was accepted for delivery." if email_sent else VERIFICATION_EMAIL_FAILED,
        "email_sent": email_sent,
        "access_token": token,
        "token_type": "bearer",
        "user": serialize_user(new_user),
    }


async def verify_email_code(email: str, code: str) -> dict:
    normalized_email = email.lower().strip()
    user = await db["users"].find_one({"email": normalized_email})

    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No account found with this email.",
        )

    if user.get("is_verified", False):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email is already verified. Please sign in.",
        )

    stored_code = user.get("verification_code")
    expires_at = user.get("verification_expires_at")

    if not stored_code or stored_code != code.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid verification code. Please check and try again.",
        )

    if expires_at:
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) > expires_at:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Verification code expired. Please request a new code.",
            )

    now = datetime.now(timezone.utc)
    result = await db["users"].update_one(
        {"_id": user["_id"], "is_verified": {"$ne": True}, "verification_code": stored_code},
        {
            "$set": {
                "is_verified": True,
                "verification_code": None,
                "verification_expires_at": None,
                "updated_at": now,
            }
        },
    )

    if not result.modified_count:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This verification code is no longer current. Sign in or request a new code.",
        )

    updated = await db["users"].find_one({"_id": user["_id"]})
    token = create_access_token(str(updated["_id"]), normalized_email)

    return {
        "message": "Email verified successfully.",
        "access_token": token,
        "token_type": "bearer",
        "user": serialize_user(updated),
    }


async def resend_verification_code(email: str) -> dict:
    normalized_email = email.lower().strip()
    user = await db["users"].find_one({"email": normalized_email})

    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No account found with this email.",
        )

    if user.get("is_verified", False):
        return {"message": "Email is already verified.", "next_step": compute_next_step(user)}

    now = datetime.now(timezone.utc)
    last_sent = user.get("last_otp_sent_at")
    if last_sent:
        if last_sent.tzinfo is None:
            last_sent = last_sent.replace(tzinfo=timezone.utc)
        elapsed = (now - last_sent).total_seconds()
        if elapsed < RESEND_COOLDOWN_SECONDS:
            wait = int(RESEND_COOLDOWN_SECONDS - elapsed)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Please wait {wait} seconds before requesting another code.",
            )

    new_code = generate_otp_code()
    await db["users"].update_one(
        {"_id": user["_id"]},
        {
            "$set": {
                "verification_code": new_code,
                "verification_expires_at": now + timedelta(minutes=OTP_EXPIRY_MINUTES),
                "last_otp_sent_at": now,
                "updated_at": now,
            }
        },
    )

    if not await _deliver_verification_code(user, new_code):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=VERIFICATION_EMAIL_FAILED,
        )

    return {"message": "Your new verification email was accepted for delivery.", "email_sent": True}


async def login_user(email: str, password: str) -> dict:
    normalized_email = email.lower().strip()
    user = await db["users"].find_one({"email": normalized_email})

    if not user or not verify_password(password, user["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
        )

    now = datetime.now(timezone.utc)
    email_sent = None

    # Auto-send a fresh verification code if user logs in before verifying email
    if not user.get("is_verified", False):
        fresh_code = generate_otp_code()
        await db["users"].update_one(
            {"_id": user["_id"]},
            {
                "$set": {
                    "verification_code": fresh_code,
                    "verification_expires_at": now + timedelta(minutes=OTP_EXPIRY_MINUTES),
                    "last_otp_sent_at": now,
                }
            },
        )
        email_sent = await _deliver_verification_code(user, fresh_code)

    token = create_access_token(str(user["_id"]), normalized_email)
    serialized = serialize_user(user)

    return {
        "message": (
            VERIFICATION_EMAIL_FAILED
            if email_sent is False
            else "Please verify your email to continue."
            if not serialized["is_verified"]
            else "Complete your profile setup to continue."
            if not serialized["is_onboarded"]
            else "Signed in successfully."
        ),
        "email_sent": email_sent,
        "access_token": token,
        "token_type": "bearer",
        "user": serialized,
    }


async def request_password_reset(email: str) -> dict:
    normalized_email = email.lower().strip()
    user = await db["users"].find_one({"email": normalized_email})

    # Always return generic success to prevent email enumeration
    if not user:
        return {"message": "If an account exists for this email, a reset code has been sent."}

    now = datetime.now(timezone.utc)
    reset_code = generate_otp_code()

    await db["users"].update_one(
        {"_id": user["_id"]},
        {
            "$set": {
                "reset_code": reset_code,
                "reset_expires_at": now + timedelta(minutes=OTP_EXPIRY_MINUTES),
                "updated_at": now,
            }
        },
    )

    await send_password_reset_email(normalized_email, user["full_name"], reset_code)
    return {"message": "If an account exists for this email, a reset code has been sent."}


async def confirm_password_reset(email: str, code: str, new_password: str) -> dict:
    normalized_email = email.lower().strip()
    user = await db["users"].find_one({"email": normalized_email})

    if not user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid reset request.",
        )

    stored_code = user.get("reset_code")
    expires_at = user.get("reset_expires_at")

    if not stored_code or stored_code != code.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid password reset code.",
        )

    if expires_at:
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) > expires_at:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Reset code expired. Please request a new code.",
            )

    now = datetime.now(timezone.utc)
    await db["users"].update_one(
        {"_id": user["_id"]},
        {
            "$set": {
                "password_hash": hash_password(new_password),
                "is_verified": True,  # Proves inbox ownership
                "reset_code": None,
                "reset_expires_at": None,
                "updated_at": now,
            }
        },
    )

    updated = await db["users"].find_one({"_id": user["_id"]})
    token = create_access_token(str(updated["_id"]), normalized_email)

    return {
        "message": "Password reset successfully.",
        "access_token": token,
        "token_type": "bearer",
        "user": serialize_user(updated),
    }


async def get_user_by_id(user_id: str) -> dict:
    user = await db["users"].find_one({"_id": ObjectId(user_id)})
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )
    return serialize_user(user)

async def update_user_profile(user_id: str, updates: dict) -> dict:
    user = await db["users"].find_one({"_id": ObjectId(user_id)})
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )

    now = datetime.now(timezone.utc)
    set_fields: dict = {"updated_at": now}

    if updates.get("full_name"):
        set_fields["full_name"] = updates["full_name"].strip()

    onboarding_updates = updates.get("onboarding")
    if onboarding_updates is not None:
        existing_onboarding = user.get("onboarding") or {}
        merged_onboarding = {**existing_onboarding, **onboarding_updates}
        set_fields["onboarding"] = merged_onboarding

    await db["users"].update_one({"_id": user["_id"]}, {"$set": set_fields})
    updated = await db["users"].find_one({"_id": user["_id"]})
    return {
        "message": "Profile updated successfully.",
        "user": serialize_user(updated),
    }