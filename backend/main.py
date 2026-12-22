"""Production ASGI entry point. Run from the repository root with uvicorn backend.main:app."""

import math
import time
from collections import deque
from contextlib import asynccontextmanager
from html import escape
from string import Template
from urllib.parse import quote

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import config
from .chatbot import Reply, answer
from .portfolio import Portfolio

FRONTEND = config.ROOT / "frontend"
MAX_BYTES = 8192


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    question: str = Field(min_length=1, max_length=1000, pattern=r"^[^\x00-\x08\x0b-\x1f\x7f]+$")


class ChatLimit:
    """Sliding one-minute window per process. The total cap bounds memory usage."""

    def __init__(self, per_ip: int = 12, total: int = 120):
        self.per_ip = per_ip
        self.total = total
        self.requests: deque[tuple[float, str]] = deque()

    def check(self, ip: str) -> None:
        now = time.monotonic()
        while self.requests and self.requests[0][0] <= now - 60:
            self.requests.popleft()
        recent = [timestamp for timestamp, addr in self.requests if addr == ip]
        if len(recent) >= self.per_ip or len(self.requests) >= self.total:
            oldest = recent[0] if len(recent) >= self.per_ip else self.requests[0][0]
            raise HTTPException(
                429, "Too many questions. Please wait before trying again.",
                headers={"Retry-After": str(math.ceil(oldest + 60 - now))},
            )
        self.requests.append((now, ip))


async def parse_question(request: Request) -> str:
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "Cross-site requests are not supported.")
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "Send the question as JSON.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "Message too large.")
        body.extend(chunk)
    try:
        return Question.model_validate_json(body).question
    except ValidationError:
        raise HTTPException(422, "Enter a question between 1 and 1,000 characters.") from None


def pages(portfolio: Portfolio) -> dict[str, tuple[str, str]]:
    """Render once on startup. Only these paths are publicly readable."""
    def read(name: str) -> str:
        return (FRONTEND / name).read_text(encoding="utf-8")

    card = Template(read("project-card.html"))
    cards = []
    for number, project in enumerate(portfolio.projects, 1):
        cards.append(card.substitute(
            number=f"{number:02}",
            title=escape(project.title),
            slug=quote(project.title, safe=""),
            summary=escape(project.summary),
            tags="".join(f"<li>{escape(tag)}</li>" for tag in project.tags),
        ))
    home = read("index.html")
    return {
        "/": (home, "text/html"),
        "/index.html": (home, "text/html"),
        "/projects.html": (Template(read("projects.html")).substitute(cards="".join(cards)), "text/html"),
        "/app.js": (read("app.js"), "text/javascript"),
        "/styles.css": (read("styles.css"), "text/css"),
        "/favicon.svg": (read("favicon.svg"), "image/svg+xml"),
    }


def create_app(
    api_key: str = config.GROQ_API_KEY, *, transport: httpx.AsyncBaseTransport | None = None
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.portfolio = Portfolio(config.ROOT / "data")
        app.state.pages = pages(app.state.portfolio)
        app.state.limit = ChatLimit()
        app.state.client = None
        if not api_key:
            yield
            return
        async with httpx.AsyncClient(
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(10, connect=3, pool=1),
            limits=httpx.Limits(max_connections=8),
            trust_env=False,
            transport=transport,
        ) as client:
            app.state.client = client
            yield

    app = FastAPI(lifespan=lifespan, openapi_url=None)

    @app.middleware("http")
    async def response_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.update({
            "Content-Security-Policy": (
                "default-src 'self'; object-src 'none'; base-uri 'none'; "
                "frame-ancestors 'none'; form-action 'self'"
            ),
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
            "Cache-Control": "no-store" if request.method == "POST" else "no-cache",
        })
        return response

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/chat")
    async def chat(request: Request) -> Reply:
        app.state.limit.check(request.client.host if request.client else "unknown")
        question = await parse_question(request)
        match = app.state.portfolio.retrieve(question)
        return await answer(question, match, app.state.client, config.GROQ_MODEL)

    @app.api_route("/{path:path}", methods=["GET", "HEAD"])
    async def website(path: str):
        page = app.state.pages.get("/" + path)
        if page is None:
            raise HTTPException(404, "Page not found.")
        content, media_type = page
        return Response(content, media_type=media_type)

    return app


app = create_app()
