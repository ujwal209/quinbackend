from datetime import datetime, timezone
from bson import ObjectId
from fastapi import HTTPException, status
from app.database import db
from app.services.auth_service import serialize_user


async def save_onboarding_profile(user_id: str, profile_data: dict) -> dict:
    user = await db["users"].find_one({"_id": ObjectId(user_id)})
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )

    if not user.get("is_verified", False):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Please verify your email address before completing onboarding.",
        )

    now = datetime.now(timezone.utc)
    cleaned_subjects = [
        s.strip() for s in profile_data.get("subjects", []) if s and s.strip()
    ]

    onboarding_doc = {
        "institution_name": profile_data.get("institution_name", "").strip(),
        "degree": profile_data.get("degree", "").strip(),
        "year": profile_data.get("year", "").strip(),
        "semester": profile_data.get("semester", "").strip(),
        "stream": profile_data.get("stream", "").strip(),
        "primary_goal": profile_data.get("primary_goal", "finals").strip(),
        "target_exam_date": profile_data.get("target_exam_date"),
        "daily_study_minutes": profile_data.get("daily_study_minutes", 45),
        "preferred_answer_style": profile_data.get(
            "preferred_answer_style", "exam_structured"
        ),
        "weak_areas": [
            w.strip() for w in profile_data.get("weak_areas", []) if w and w.strip()
        ],
        "subjects": cleaned_subjects,
        "completed_at": now,
    }

    await db["users"].update_one(
        {"_id": ObjectId(user_id)},
        {
            "$set": {
                "is_onboarded": True,
                "onboarding": onboarding_doc,
                "updated_at": now,
            }
        },
    )

    updated = await db["users"].find_one({"_id": ObjectId(user_id)})
    return {
        "message": "Onboarding completed. Your workspace is ready.",
        "user": serialize_user(updated),
    }


async def get_onboarding_profile(user_id: str) -> dict:
    user = await db["users"].find_one({"_id": ObjectId(user_id)})
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )
    return {
        "is_verified": user.get("is_verified", False),
        "is_onboarded": user.get("is_onboarded", False),
        "onboarding": user.get("onboarding"),
    }