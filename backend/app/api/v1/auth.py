"""Clinician authentication endpoints (signup, login, OAuth2 token, profile)."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import (
    create_access_token,
    get_current_doctor,
    hash_password,
    verify_password,
)
from app.db.models import Doctor
from app.db.session import get_db
from app.schemas.auth import (
    DoctorLoginRequest,
    DoctorProfileResponse,
    DoctorRegisterRequest,
    TokenResponse,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _issue_token_response(doctor: Doctor) -> TokenResponse:
    token = create_access_token(
        doctor_id=doctor.id,
        email=doctor.email,
        role=doctor.role,
        account_tier=doctor.account_tier,
    )
    return TokenResponse(
        access_token=token,
        token_type="bearer",
        doctor=DoctorProfileResponse.model_validate(doctor),
    )


@router.post(
    "/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_doctor(
    payload: DoctorRegisterRequest,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """Register a new doctor tenant account (free tier default)."""
    normalized_email = payload.email.lower().strip()
    existing = await db.execute(select(Doctor).where(Doctor.email == normalized_email))
    if existing.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A doctor account with this email already exists.",
        )

    hashed_pw = await asyncio.to_thread(hash_password, payload.password)
    doctor = Doctor(
        email=normalized_email,
        hashed_password=hashed_pw,
        full_name=payload.full_name.strip(),
        specialty=payload.specialty.strip() if payload.specialty else None,
        hospital_name=payload.hospital_name.strip() if payload.hospital_name else None,
        role="doctor",
        account_tier="free",
    )
    db.add(doctor)
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A doctor account with this email already exists.",
        ) from exc
    await db.refresh(doctor)
    return _issue_token_response(doctor)


@router.post("/login", response_model=TokenResponse)
async def login_doctor(
    payload: DoctorLoginRequest,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """Authenticate a doctor via JSON email/password and return a JWT."""
    normalized_email = payload.email.lower().strip()
    result = await db.execute(select(Doctor).where(Doctor.email == normalized_email))
    doctor = result.scalar_one_or_none()

    password_valid = (
        await asyncio.to_thread(verify_password, payload.password, doctor.hashed_password)
        if doctor is not None
        else False
    )
    if doctor is None or not password_valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not doctor.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Doctor account is deactivated.",
        )
    return _issue_token_response(doctor)


@router.post("/token", response_model=TokenResponse, include_in_schema=False)
async def login_oauth2_form(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """OAuth2 form-compatible login endpoint for OpenAPI /docs authorization."""
    return await login_doctor(
        DoctorLoginRequest(email=form_data.username, password=form_data.password),
        db=db,
    )


@router.get("/me", response_model=DoctorProfileResponse)
async def get_my_profile(
    current_doctor: Doctor = Depends(get_current_doctor),
) -> DoctorProfileResponse:
    """Return the authenticated clinician's profile."""
    return DoctorProfileResponse.model_validate(current_doctor)
