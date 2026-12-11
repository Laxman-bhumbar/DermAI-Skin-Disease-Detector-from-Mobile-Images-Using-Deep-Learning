import logging
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter, Histogram
from sqlalchemy import inspect, text

from .config import get_settings
from .database import Base, SessionLocal, engine
from .routers import admin, analyses, auth, cases, dashboard, health, models_admin, notifications
from .services.notify import check_follow_ups

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("dermai")
HTTP_REQ = Counter("dermai_http_requests_total", "HTTP requests", ["method", "route", "status"])
HTTP_LAT = Histogram("dermai_http_request_seconds", "HTTP latency", ["route"])


def _follow_up_loop(stop: threading.Event):
    while not stop.wait(900):
        try:
            with SessionLocal() as db:
                check_follow_ups(db)
        except Exception:
            log.exception("follow-up check failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(engine)
    # Backward-compatible migration for databases created before role requests existed.
    columns = {c["name"] for c in inspect(engine).get_columns("users")}
    if "requested_role" not in columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE users ADD COLUMN requested_role VARCHAR(20)"))
    stop = threading.Event(); threading.Thread(target=_follow_up_loop, args=(stop,), daemon=True).start()
    yield
    stop.set()


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(title="DermAI API", version="1.0.0", lifespan=lifespan,
                  description="Screening / research decision-support API. Outputs are AI-assisted and are not medical diagnoses.",
                  docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_list, allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def instrument_and_secure(request: Request, call_next):
        t0 = time.perf_counter()
        resp = await call_next(request)
        route = getattr(request.scope.get("route"), "path", request.url.path)
        HTTP_REQ.labels(request.method, route, resp.status_code).inc(); HTTP_LAT.labels(route).observe(time.perf_counter() - t0)
        resp.headers.update({"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
                             "Cache-Control": resp.headers.get("Cache-Control", "no-store")})
        return resp

    for r in (health.router, auth.router, admin.router, cases.router, analyses.router, models_admin.router, dashboard.router, notifications.router):
        app.include_router(r)
    return app


app = create_app()
