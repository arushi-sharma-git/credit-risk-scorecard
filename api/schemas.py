"""Pydantic request and response schemas for the scoring API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ApplicantRequest(BaseModel):
    """Loan applicant input schema matching application-time features."""

    loan_amnt: float = Field(..., gt=0, le=100_000, description="Requested loan amount ($)")
    installment: float | None = Field(
        default=None, gt=0, le=10_000, description="Monthly installment ($)"
    )
    emp_length: str | float | None = Field(
        default=None, description="Employment length (e.g. '5 years')"
    )
    home_ownership: str = Field(..., min_length=1, max_length=32)
    annual_inc: float = Field(..., gt=0, le=50_000_000, description="Annual income ($)")
    verification_status: str = Field(..., min_length=1, max_length=40)
    purpose: str = Field(..., min_length=1, max_length=64)
    addr_state: str = Field(..., min_length=2, max_length=10, description="2-letter US state code")
    dti: float = Field(..., ge=0, le=1000, description="Debt-to-income ratio (%)")
    delinq_2yrs: float | None = Field(default=0.0, ge=0, le=100)
    earliest_cr_line: str | None = Field(
        default=None, description="Earliest credit line ('2008-03' or 'Mar-2008')"
    )
    issue_d: str | None = Field(
        default=None, description="Optional reference/issue date ('Dec-2016')"
    )
    inq_last_6mths: float | None = Field(default=0.0, ge=0, le=100)
    mths_since_last_delinq: float | None = Field(default=None, ge=0, le=500)
    mths_since_last_record: float | None = Field(default=None, ge=0, le=500)
    open_acc: float | None = Field(default=None, ge=0, le=200)
    pub_rec: float | None = Field(default=0.0, ge=0, le=100)
    revol_bal: float | None = Field(default=None, ge=0, le=10_000_000)
    revol_util: float | str | None = Field(default=None, description="Revolving utilization (%)")
    total_acc: float | None = Field(default=None, ge=0, le=300)
    mort_acc: float | None = Field(default=None, ge=0, le=100)
    pub_rec_bankruptcies: float | None = Field(default=None, ge=0, le=50)
    application_type: str | None = Field(default=None, max_length=40)

    @field_validator("addr_state")
    @classmethod
    def normalize_state(cls, v: str) -> str:
        s = v.strip().upper()
        if len(s) != 2 or not s.isalpha():
            raise ValueError("addr_state must be a 2-letter US state code")
        return s

    @field_validator("revol_util")
    @classmethod
    def validate_revol_util(cls, v: float | str | None) -> float | str | None:
        if v is None:
            return None
        if isinstance(v, str):
            val = float(v.replace("%", "").strip())
        else:
            val = float(v)
        if val < 0 or val > 300:
            raise ValueError("revol_util must be between 0 and 300")
        return val


class ReasonCodeItem(BaseModel):
    feature: str
    reason: str
    points_lost: float


class ScoreResponse(BaseModel):
    score: int
    probability_of_default: float
    risk_band: str
    model: Literal["scorecard", "challenger"]
    reason_codes: list[ReasonCodeItem]
    model_version: str


class BatchScoreRequest(BaseModel):
    applicants: list[ApplicantRequest] = Field(..., min_length=1, max_length=1000)


class HealthResponse(BaseModel):
    status: str
    model_version: str
