#!/usr/bin/env python3
"""Async load generator for a running gateway.

Measures p50/p95/p99 latency, throughput, and cache hit ratio.

Example:
  python scripts/load_test.py --url http://127.0.0.1:8080 --requests 200 --concurrency 20
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
from collections import Counter

import httpx


def percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


async def worker(
    client: httpx.AsyncClient,
    queue: asyncio.Queue[int],
    latencies: list[float],
    statuses: Counter[int],
    cache_headers: Counter[str],
    payload: dict,
    headers: dict[str, str],
) -> None:
    while True:
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            return
        started = time.perf_counter()
        try:
            response = await client.post("/v1/chat/completions", json=payload, headers=headers)
            statuses[response.status_code] += 1
            cache_headers[response.headers.get("X-Cache", "none")] += 1
        except httpx.HTTPError:
            statuses[0] += 1
            cache_headers["error"] += 1
        finally:
            latencies.append(time.perf_counter() - started)
            queue.task_done()


async def run(args: argparse.Namespace) -> int:
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "temperature": 0,
    }
    headers = {"Authorization": f"Bearer {args.api_key}"}
    queue: asyncio.Queue[int] = asyncio.Queue()
    for i in range(args.requests):
        queue.put_nowait(i)

    latencies: list[float] = []
    statuses: Counter[int] = Counter()
    cache_headers: Counter[str] = Counter()

    timeout = httpx.Timeout(args.timeout)
    limits = httpx.Limits(
        max_connections=args.concurrency,
        max_keepalive_connections=args.concurrency,
    )
    started = time.perf_counter()
    client_kwargs = {
        "base_url": args.url.rstrip("/"),
        "timeout": timeout,
        "limits": limits,
    }
    async with httpx.AsyncClient(**client_kwargs) as client:
        workers = [
            asyncio.create_task(
                worker(client, queue, latencies, statuses, cache_headers, payload, headers)
            )
            for _ in range(args.concurrency)
        ]
        await asyncio.gather(*workers)
    elapsed = time.perf_counter() - started

    ordered = sorted(latencies)
    hits = cache_headers.get("HIT", 0)
    misses = cache_headers.get("MISS", 0)
    lookups = hits + misses
    hit_ratio = (hits / lookups) if lookups else 0.0
    ok = statuses.get(200, 0)

    print(f"url            {args.url}")
    print(f"requests       {args.requests}")
    print(f"concurrency    {args.concurrency}")
    print(f"elapsed_s      {elapsed:.3f}")
    print(f"throughput_rps {args.requests / elapsed:.2f}" if elapsed else "throughput_rps 0")
    print(f"ok             {ok}")
    print(f"status_counts  {dict(statuses)}")
    print(f"p50_ms         {percentile(ordered, 50) * 1000:.2f}")
    print(f"p95_ms         {percentile(ordered, 95) * 1000:.2f}")
    print(f"p99_ms         {percentile(ordered, 99) * 1000:.2f}")
    print(f"mean_ms        {(statistics.mean(ordered) * 1000) if ordered else 0:.2f}")
    print(f"cache_headers  {dict(cache_headers)}")
    print(f"cache_hit_ratio {hit_ratio:.3f}")
    return 0 if ok == args.requests else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load test the inference gateway")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--api-key", default="dev-local-key")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--prompt", default="load test ping")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=30.0)
    return parser.parse_args()


def main() -> None:
    raise SystemExit(asyncio.run(run(parse_args())))


if __name__ == "__main__":
    main()
