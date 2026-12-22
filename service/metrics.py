"""Prometheus metrics for the service, kept in a registry owned by each app."""

from __future__ import annotations

import time

from fastapi import FastAPI, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    Info,
    generate_latest,
)


class ServiceMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "recsys_requests_total",
            "HTTP requests by route template and status code",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "recsys_request_seconds",
            "Request handling time by route template",
            ["route"],
            buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
            registry=self.registry,
        )
        self.fallbacks = Counter(
            "recsys_fallbacks_total",
            "Responses served by a fallback instead of the personalised ranking",
            ["kind"],
            registry=self.registry,
        )
        self.model = Info("recsys_model", "Loaded model bundle", registry=self.registry)

    def install(self, app: FastAPI) -> None:
        @app.middleware("http")
        async def record(request: Request, call_next):
            start = time.perf_counter()
            response = await call_next(request)
            route = request.scope.get("route")
            # Label by route template so user and item IDs do not explode cardinality.
            template = getattr(route, "path", "unmatched")
            if template != "/metrics":
                self.requests.labels(request.method, template, str(response.status_code)).inc()
                self.latency.labels(template).observe(time.perf_counter() - start)
            return response

        @app.get("/metrics", include_in_schema=False)
        def metrics() -> Response:
            return Response(generate_latest(self.registry), media_type=CONTENT_TYPE_LATEST)
