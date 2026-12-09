"""FastAPI application exposing scorecard scoring and monitoring reports."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    ApplicantRequest,
    BatchScoreRequest,
    HealthResponse,
    ScoreResponse,
)
from api.service import ScorecardService


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = ScorecardService.from_env()
    yield


app = FastAPI(
    title="Credit Risk Scorecard API",
    version="1.0.0",
    description="Production-style WoE scorecard and LightGBM challenger scoring API.",
    lifespan=lifespan,
)

cors_origins_env = os.environ.get(
    "CORS_ORIGINS",
    "http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,http://127.0.0.1:5173",
)
allowed_origins = [o.strip() for o in cors_origins_env.split(",") if o.strip()]
cors_origin_regex = os.environ.get("CORS_ORIGIN_REGEX") or None

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=cors_origin_regex,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_service(request: Request) -> ScorecardService:
    svc = getattr(request.app.state, "service", None)
    if svc is None:
        svc = ScorecardService.from_env()
        request.app.state.service = svc
    return svc


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    svc = _get_service(request)
    return HealthResponse(status="ok", model_version=svc.model_version)


@app.get("/model-info")
def model_info(request: Request) -> dict[str, Any]:
    svc = _get_service(request)
    return svc.model_info


@app.post("/score", response_model=ScoreResponse)
def score_applicant(
    payload: ApplicantRequest,
    request: Request,
    model: Literal["scorecard", "challenger"] = Query(default="scorecard"),
) -> ScoreResponse:
    svc = _get_service(request)
    result = svc.score_records([payload.model_dump()], model_type=model)[0]
    return ScoreResponse(**result)


@app.post("/score/batch", response_model=list[ScoreResponse])
def score_batch(
    payload: BatchScoreRequest,
    request: Request,
    model: Literal["scorecard", "challenger"] = Query(default="scorecard"),
) -> list[ScoreResponse]:
    svc = _get_service(request)
    records = [item.model_dump() for item in payload.applicants]
    results = svc.score_records(records, model_type=model)
    return [ScoreResponse(**r) for r in results]


@app.get("/reports/{name}")
def get_report(name: str, request: Request) -> dict[str, Any] | list[Any]:
    svc = _get_service(request)
    try:
        return svc.get_report(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown report: {name}") from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Report not generated yet: {name}") from exc
