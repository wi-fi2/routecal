"""HTTP API: POST /route with a prompt, get back the tier, the model and the probabilities behind it."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .ops import Router, load


class RouteRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=200_000)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0, description="override the trained threshold")


class RouteResponse(BaseModel):
    tier: str
    model: str
    threshold: float
    p_correct: dict[str, float]
    router_version: str
    schema_hash: str


def create_app(router: Router) -> FastAPI:
    app = FastAPI(title="routecal", version=router.version)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "router_version": router.version, "schema_hash": router.schema, "model": router.model_name,
                "calibration": router.calibration, "threshold": router.threshold, "tiers": router.tiers}

    @app.post("/route", response_model=RouteResponse)
    def route(req: RouteRequest) -> RouteResponse:
        decision = router.route([req.prompt], threshold=req.threshold)[0]
        return RouteResponse(**decision, router_version=router.version, schema_hash=router.schema)

    return app


def app_from_env() -> FastAPI:
    """For `uvicorn routecal.api:app_from_env --factory`; reads ROUTECAL_MODEL."""
    return create_app(load(Path(os.environ.get("ROUTECAL_MODEL", "artifacts/router.joblib"))))
