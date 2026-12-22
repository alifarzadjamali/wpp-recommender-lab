"""FastAPI application: loads one model bundle at startup and serves rankings."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request

from service.bundle import ModelBundle, load_bundle
from service.metrics import ServiceMetrics
from service.schemas import Health, ModelInfo, Recommendations, ScoredItem, SimilarItems

DEFAULT_BUNDLE_DIR = "artifacts/service"
TopK = Annotated[int, Query(ge=1, le=100, description="Number of items to return")]


def _scored(bundle: ModelBundle, ranked: list[tuple[int, float]]) -> list[ScoredItem]:
    return [ScoredItem(**bundle.item_info(index), score=score) for index, score in ranked]


def create_app(bundle_dir: str | Path | None = None) -> FastAPI:
    directory = Path(bundle_dir or os.environ.get("RECSYS_BUNDLE_DIR", DEFAULT_BUNDLE_DIR))
    metrics = ServiceMetrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Fail at startup, not on the first request, if the bundle is missing or corrupt.
        app.state.bundle = load_bundle(directory)
        meta = app.state.bundle.metadata
        metrics.model.info({key: str(meta[key]) for key in ("model", "source", "trained_at")})
        yield

    app = FastAPI(title="Recommendation service", version="1.0.0", lifespan=lifespan)
    app.state.metrics = metrics
    metrics.install(app)

    def bundle_of(request: Request) -> ModelBundle:
        return request.app.state.bundle

    @app.get("/health", response_model=Health)
    def health(request: Request) -> Health:
        meta = bundle_of(request).metadata
        return Health(status="ok", model=ModelInfo(**{k: meta[k] for k in ModelInfo.model_fields}))

    @app.get("/recommend/{user_id}", response_model=Recommendations)
    def recommend(user_id: str, request: Request, k: TopK = 10) -> Recommendations:
        bundle = bundle_of(request)
        known, ranked = bundle.recommend(user_id, k)
        if not known:
            metrics.fallbacks.labels("popularity").inc()
        return Recommendations(user_id=user_id, known_user=known, items=_scored(bundle, ranked))

    @app.get("/similar/{item_id}", response_model=SimilarItems)
    def similar(item_id: str, request: Request, k: TopK = 10) -> SimilarItems:
        bundle = bundle_of(request)
        if item_id not in bundle.data.item_index:
            raise HTTPException(status_code=404, detail=f"Unknown item {item_id!r}")
        strategy, ranked = bundle.similar(item_id, k)
        if strategy != "collaborative":
            metrics.fallbacks.labels(strategy).inc()
        return SimilarItems(item_id=item_id, strategy=strategy, items=_scored(bundle, ranked))

    return app
