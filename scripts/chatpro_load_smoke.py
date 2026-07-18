"""Concurrent local upload/query smoke with latency and RSS evidence."""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import os
import time
from pathlib import Path
from statistics import mean
from typing import Any

import httpx


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * fraction))
    return float(ordered[index])


def _rss_bytes(pid: int) -> int | None:
    if os.name != "nt" or pid <= 0:
        return None
    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("page_fault_count", ctypes.c_ulong),
            ("peak_working_set_size", ctypes.c_size_t),
            ("working_set_size", ctypes.c_size_t),
            ("quota_peak_paged_pool_usage", ctypes.c_size_t),
            ("quota_paged_pool_usage", ctypes.c_size_t),
            ("quota_peak_non_paged_pool_usage", ctypes.c_size_t),
            ("quota_non_paged_pool_usage", ctypes.c_size_t),
            ("pagefile_usage", ctypes.c_size_t),
            ("peak_pagefile_usage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    handle = kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    try:
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb
        ):
            return None
        return int(counters.working_set_size)
    finally:
        kernel32.CloseHandle(handle)


async def _sampler(pid: int, samples: list[int], stop: asyncio.Event) -> None:
    while not stop.is_set():
        value = _rss_bytes(pid)
        if value is not None:
            samples.append(value)
        await asyncio.sleep(0.05)


def _latency_summary(durations: list[float], started: float) -> dict[str, Any]:
    elapsed = max(time.perf_counter() - started, 1e-9)
    return {
        "count": len(durations),
        "success_count": len(durations),
        "latency_p50_ms": percentile(durations, 0.50),
        "latency_p95_ms": percentile(durations, 0.95),
        "throughput_per_second": len(durations) / elapsed,
        "mean_latency_ms": mean(durations) if durations else 0.0,
    }


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.base_url.rstrip("/")
    token = os.environ["CHATPRO_LOAD_TOKEN"]
    headers = {"Authorization": f"Bearer {token}"}
    limits = httpx.Limits(
        max_connections=args.concurrency,
        max_keepalive_connections=args.concurrency,
    )
    timeout = httpx.Timeout(60.0, connect=10.0)
    upload_durations: list[float] = []
    query_durations: list[float] = []
    failures: list[dict[str, str]] = []
    semaphore = asyncio.Semaphore(args.concurrency)
    samples: list[int] = []
    initial_rss = _rss_bytes(args.server_pid)
    if initial_rss is not None:
        samples.append(initial_rss)
    stop = asyncio.Event()
    sampler = asyncio.create_task(_sampler(args.server_pid, samples, stop))
    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=timeout,
            limits=limits,
            trust_env=False,
        ) as client:

            async def upload(index: int) -> None:
                async with semaphore:
                    filename = f"load-{index}.md"
                    content = (
                        f"# Load fixture {index}\n\n"
                        "密码重置有效期为十分钟。\n"
                    ).encode("utf-8")
                    request_started = time.perf_counter()
                    try:
                        response = await client.post(
                            "/api/chatpro/v1/knowledge-bases/demo/documents",
                            files={"file": (filename, content, "text/markdown")},
                        )
                        response.raise_for_status()
                        upload_durations.append(
                            (time.perf_counter() - request_started) * 1000
                        )
                    except Exception as exc:
                        failures.append({"operation": "upload", "error": type(exc).__name__})

            await asyncio.gather(*(upload(index) for index in range(args.uploads)))

            async def query(index: int) -> None:
                async with semaphore:
                    request_started = time.perf_counter()
                    try:
                        response = await client.post(
                            "/api/chatpro/v1/retrieve",
                            json={
                                "query": "密码重置有效期多久？",
                                "tenant_id": "local",
                                "knowledge_base_id": "demo",
                                "top_k": 3,
                            },
                        )
                        response.raise_for_status()
                        if not response.json().get("contexts"):
                            raise RuntimeError("empty_contexts")
                        query_durations.append(
                            (time.perf_counter() - request_started) * 1000
                        )
                    except Exception as exc:
                        failures.append({"operation": f"query-{index}", "error": type(exc).__name__})

            await asyncio.gather(*(query(index) for index in range(args.queries)))
    finally:
        stop.set()
        await sampler
        upload_root = Path("data/chatpro/uploads/local/demo")
        for fixture in upload_root.glob("load-*.md"):
            fixture.unlink(missing_ok=True)
    elapsed = time.perf_counter() - started
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "configuration": {
            "base_url": base_url,
            "uploads": args.uploads,
            "queries": args.queries,
            "concurrency": args.concurrency,
        },
        "elapsed_seconds": elapsed,
        "upload": _latency_summary(upload_durations, started),
        "query": _latency_summary(query_durations, started),
        "failures": failures,
        "memory": {
            "server_pid": args.server_pid,
            "rss_before_mb": samples[0] / 1024 / 1024 if samples else None,
            "rss_peak_mb": max(samples) / 1024 / 1024 if samples else None,
            "rss_after_mb": samples[-1] / 1024 / 1024 if samples else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:7861")
    parser.add_argument("--server-pid", type=int, default=0)
    parser.add_argument("--uploads", type=int, default=4)
    parser.add_argument("--queries", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.uploads <= 0 or args.queries <= 0 or args.concurrency <= 0:
        raise SystemExit("uploads, queries and concurrency must be positive")
    summary = asyncio.run(_run(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
