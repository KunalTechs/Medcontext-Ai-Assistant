"""Pydantic schemas for doctor registration, login, and profile endpoints."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class DoctorRegisterRequest(BaseModel):
    """Payload to register a new clinician account."""

    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)
    full_name: str = Field(..., min_length=2, max_length=255)
    specialty: Optional[str] = Field(None, max_length=120)
    hospital_name: Optional[str] = Field(None, max_length=255)


class DoctorLoginRequest(BaseModel):
    """JSON login payload."""

    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class DoctorProfileResponse(BaseModel):
    """Public clinician profile returned to authenticated client."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    email: EmailStr
    full_name: str
    specialty: Optional[str] = None
    hospital_name: Optional[str] = None
    role: str
    account_tier: str
    is_active: bool
    created_at: datetime


class TokenResponse(BaseModel):
    """JWT bearer token response paired with doctor profile."""

    access_token: str
    token_type: str = "bearer"
    doctor: DoctorProfileResponse
