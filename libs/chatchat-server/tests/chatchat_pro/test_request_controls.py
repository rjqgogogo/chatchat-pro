import asyncio

from fastapi import FastAPI
from fastapi.testclient import TestClient

from chatchat_pro.api.limits import LocalControlMiddleware, LocalRateLimiter


def test_local_rate_limiter_blocks_and_expires_window() -> None:
    limiter = LocalRateLimiter(max_requests=1, window_seconds=1)

    async def exercise() -> tuple[tuple[bool, float], tuple[bool, float]]:
        first = await limiter.check("fixture", now=10.0)
        second = await limiter.check("fixture", now=10.1)
        await asyncio.sleep(0)
        return first, second

    first, second = asyncio.run(exercise())
    assert first == (True, 0.0)
    assert second[0] is False
    assert second[1] > 0
    assert asyncio.run(limiter.check("fixture", now=11.1))[0] is True


def test_control_middleware_returns_429_and_504() -> None:
    app = FastAPI()
    app.add_middleware(
        LocalControlMiddleware,
        limiter=LocalRateLimiter(max_requests=1, window_seconds=60),
        timeout_seconds=0.1,
    )

    @app.get("/api/chatpro/v1/limited")
    async def limited():
        return {"ok": True}

    @app.get("/api/chatpro/v1/slow")
    async def slow():
        await asyncio.sleep(0.5)
        return {"ok": True}

    client = TestClient(app)
    assert client.get("/api/chatpro/v1/limited").status_code == 200
    assert client.get("/api/chatpro/v1/limited").status_code == 429
    assert client.get(
        "/api/chatpro/v1/slow", headers={"X-API-Key": "different-client"}
    ).status_code == 504
