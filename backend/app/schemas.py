from datetime import datetime
from typing import Any, List, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class RegisterIn(BaseModel):
    email: EmailStr
    password: str
    full_name: str = Field("", max_length=200)
    requested_role: str = Field("patient", pattern="^(patient|clinician|researcher|ml_engineer)$")


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class TokenOut(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    user: "UserOut"


class RefreshIn(BaseModel):
    refresh_token: str


class UserOut(ORM):
    id: str
    email: str
    full_name: str
    role: str
    requested_role: Optional[str] = None
    is_active: bool
    notify_email: bool = False
    created_at: datetime
    last_login: Optional[datetime] = None


class ProfileUpdate(BaseModel):
    full_name: Optional[str] = Field(None, max_length=200)
    notify_email: Optional[bool] = None


class PasswordChange(BaseModel):
    current_password: str
    new_password: str


class AdminUserUpdate(BaseModel):
    role: Optional[str] = None
    is_active: Optional[bool] = None


class AdminUserCreate(BaseModel):
    email: EmailStr
    password: str
    full_name: str = ""
    role: str


class CaseIn(BaseModel):
    patient_ref: str = Field("", max_length=100, description="Pseudonymous reference only; never real identifiers")
    age: Optional[int] = Field(None, ge=0, le=120)
    gender: str = Field("", max_length=30)
    medical_history: str = ""
    allergies: str = ""


class CaseUpdate(BaseModel):
    patient_ref: Optional[str] = None
    age: Optional[int] = Field(None, ge=0, le=120)
    gender: Optional[str] = None
    medical_history: Optional[str] = None
    allergies: Optional[str] = None
    status: Optional[str] = None
    follow_up_date: Optional[datetime] = None


class NoteIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class NoteOut(ORM):
    id: str
    author_id: str
    text: str
    created_at: datetime
    author_name: str = ""


class AnalysisSummary(ORM):
    id: str
    case_id: str
    case_code: str = ""
    created_at: datetime
    status: str
    body_location: str
    image_source: str
    predicted_label: Optional[str]
    confidence: Optional[float]
    model_label: str
    quality_overall: str = ""
    risk_category: Optional[str] = None
    review_status: str


class CaseOut(ORM):
    id: str
    case_code: str
    owner_id: str
    patient_ref: str
    age: Optional[int]
    gender: str
    medical_history: str
    allergies: str
    status: str
    follow_up_date: Optional[datetime]
    created_at: datetime
    analysis_count: int = 0
    latest: Optional[AnalysisSummary] = None


class ReviewIn(BaseModel):
    status: str = Field(pattern="^(confirmed|disagreed|pending)$")
    clinician_label: Optional[str] = None
    comment: str = ""
    escalate: bool = False


class CompareIn(BaseModel):
    a: str
    b: str


class NotificationOut(ORM):
    id: str
    kind: str
    level: str
    title: str
    message: str
    case_id: Optional[str]
    analysis_id: Optional[str]
    read: bool
    created_at: datetime


class ModelOut(ORM):
    id: str
    version: str
    name: str
    arch: str
    kind: str
    classes: List[str]
    dataset_version: Optional[str]
    metrics: dict
    is_active: bool
    registered_at: datetime
    activated_at: Optional[datetime]
    notes: str


TokenOut.model_rebuild()
