"""Application entrypoint: the FastAPI app and the ``titrate`` console script."""

from __future__ import annotations

import argparse
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from titrate import __version__
from titrate.infra.config import ConfigurationError, Settings, get_settings
from titrate.presentation.routes import alerts_view, approvals, corrections, metrics_view, review

__all__ = ["app", "cli", "create_app"]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Resolved at startup rather than import time so that a bad configuration
    # fails the process loudly instead of breaking collection of unrelated tests.
    app.state.settings = get_settings()
    yield


def create_app(*, settings: Settings | None = None) -> FastAPI:
    application = FastAPI(
        title="titrate",
        version=__version__,
        summary="Autonomous pharmaceutical supplier quote intake and follow-up",
        lifespan=lifespan,
    )
    if settings is not None:
        application.state.settings = settings

    @application.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    # Spec §9's human half. Five routers, no ``StaticFiles`` mount: ``review``
    # serves the one stylesheet itself as a route, so mounting ``/static`` here
    # would shadow it and buy nothing — there is exactly one static file and
    # there is meant to stay exactly one.
    application.include_router(review.router)
    application.include_router(corrections.router)
    application.include_router(approvals.router)
    application.include_router(metrics_view.router)
    application.include_router(alerts_view.router)

    return application


app = create_app()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="titrate", description="titrate command line")
    parser.add_argument("--version", action="version", version=f"titrate {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the API server")
    # Binds all interfaces because the process's only deployment target is a container.
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")

    sub.add_parser("check-config", help="load configuration and report it")

    return parser


def _run_serve(args: argparse.Namespace) -> int:
    import uvicorn

    get_settings()
    uvicorn.run(
        "titrate.main:app",
        host=args.host,
        port=args.port,
        reload=bool(args.reload),
    )
    return 0


def _run_check_config(_args: argparse.Namespace) -> int:
    settings = get_settings()
    print(f"environment      {settings.environment}")
    print(f"llm.mode         {settings.llm.mode}")
    print(f"llm.models       {settings.llm.models}")
    print(f"embedding        {settings.embedding.provider} ({settings.embedding.model_id})")
    print(f"agent            {settings.agent.model_dump()}")
    return 0


def cli(argv: list[str] | None = None) -> int:
    """Console entrypoint. Returns a process exit code."""
    args = _build_parser().parse_args(argv)
    handlers: dict[str, Any] = {"serve": _run_serve, "check-config": _run_check_config}
    try:
        return int(handlers[args.command](args))
    except ConfigurationError as exc:
        print(f"titrate: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(cli())
