from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .graph import SellerService
from .routing import EXAMPLES
from .schemas import Query, Result


class Health(BaseModel):
    status: str
    mode: str


def create_app(service: SellerService | None = None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.service = service or SellerService()
        yield

    app = FastAPI(
        title="SellerAI",
        version="0.1.0",
        description="Read-only synthetic marketplace decision support.",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=Health)
    def health(request: Request):
        return Health(status="ok", mode=request.app.state.service.settings.mode)

    @app.get("/api/v1/examples", response_model=list[str])
    def examples():
        return EXAMPLES

    @app.post("/api/v1/query", response_model=Result)
    def query(body: Query, request: Request):
        return request.app.state.service.query(body)

    @app.exception_handler(Exception)
    async def error(request, exc):
        return JSONResponse(status_code=500, content={"detail": "Unable to complete the query."})

    return app


app = create_app()
