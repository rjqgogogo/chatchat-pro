"""Small in-process request controls for the Windows local profile."""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections import defaultdict, deque
from collections.abc import Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint


class LocalRateLimiter:
    def __init__(self, max_requests: int = 120, window_seconds: float = 60.0) -> None:
        if max_requests <= 0 or window_seconds <= 0:
            raise ValueError("Rate-limit values must be positive.")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def check(self, key: str, now: float | None = None) -> tuple[bool, float]:
        current = now if now is not None else time.monotonic()
        async with self._lock:
            events = self._events[key]
            cutoff = current - self.window_seconds
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= self.max_requests:
                retry_after = max(events[0] + self.window_seconds - current, 0.0)
                return False, retry_after
            events.append(current)
            return True, 0.0


def _request_key(request: Request) -> str:
    credential = request.headers.get("authorization") or request.headers.get(
        "x-api-key", ""
    )
    material = f"{request.client.host if request.client else 'local'}:{credential}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]


class LocalControlMiddleware(BaseHTTPMiddleware):
    def __init__(
        self,
        app: Callable,
        *,
        limiter: LocalRateLimiter,
        timeout_seconds: float = 120.0,
        path_prefix: str = "/api/chatpro/v1",
    ) -> None:
        super().__init__(app)
        if timeout_seconds <= 0:
            raise ValueError("Request timeout must be positive.")
        self.limiter = limiter
        self.timeout_seconds = timeout_seconds
        self.path_prefix = path_prefix

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        if not request.url.path.startswith(self.path_prefix):
            return await call_next(request)
        if request.url.path.endswith(("/health", "/config/safe")):
            return await self._with_timeout(call_next, request)
        allowed, retry_after = await self.limiter.check(_request_key(request))
        if not allowed:
            return JSONResponse(
                {"detail": "Rate limit exceeded."},
                status_code=429,
                headers={"Retry-After": str(max(1, int(retry_after + 0.99)))},
            )
        return await self._with_timeout(call_next, request)

    async def _with_timeout(
        self, call_next: RequestResponseEndpoint, request: Request
    ) -> Response:
        try:
            return await asyncio.wait_for(call_next(request), self.timeout_seconds)
        except TimeoutError:
            return JSONResponse(
                {"detail": "Request timed out."}, status_code=504
            )
