# ml-inference-gateway

OpenAI-compatible chat gateway in front of one or more model servers. Clients
talk to `/v1/chat/completions` and `/v1/models`. The process handles API-key
auth, per-key rate limits, response caching, backend selection, and failover.

Default config uses two in-process mock backends so the service starts with no
GPU, no vLLM, and no Redis. Point `GATEWAY_BACKENDS` at real OpenAI-compatible
URLs when you have them.

## Request flow

```
Client
  |  POST /v1/chat/completions
  v
+---------------------------+
| API key + token bucket    |---- 401 / 429
+-------------+-------------+
              |
              v
+---------------------------+     HIT
| Normalized response cache |--------> JSON body, X-Cache: HIT
+-------------+-------------+
              | MISS / BYPASS (stream, no-cache)
              v
+---------------------------+
| Router                    |
|  strategy: priority /     |
|  cost / latency / balanced|
|  per-backend circuit      |
+------+-------------+------+
       |             |
       v             v
  primary         fallback
  backend         backend
  (vLLM, TGI,     (second pool
   Ollama, mock)   or hosted API)
```

Streaming requests skip the cache. Failover is only attempted if the primary
fails before the first SSE chunk is written. After that the stream is already
on the wire and splicing a second completion would corrupt the response.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# mock backends, in-memory cache (Redis is optional)
GATEWAY_REDIS_ENABLED=false uvicorn gateway.main:app --host 0.0.0.0 --port 8080

curl -s http://127.0.0.1:8080/healthz

curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer dev-local-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"ping"}],"temperature":0}'
```

Compose stack (gateway + Redis + Prometheus):

```bash
docker compose up --build
# gateway:    http://127.0.0.1:8080
# prometheus: http://127.0.0.1:9090
```

Tests and lint:

```bash
pytest -v
ruff check src tests scripts
```

Load test against a running process:

```bash
python scripts/load_test.py --url http://127.0.0.1:8080 --requests 200 --concurrency 20
```

The load script reports p50/p95/p99, throughput, and cache hit ratio. With the
mock backends and a repeated prompt, hit ratio should climb after the first
request.

## Configuration

Environment variables use the `GATEWAY_` prefix. A `.env` file is loaded if
present. See `.env.example`.

| Variable | Default | Notes |
| --- | --- | --- |
| `GATEWAY_API_KEYS` | `dev-local-key` | Comma-separated. Send as `Authorization: Bearer` or `X-API-Key`. |
| `GATEWAY_REQUIRE_API_KEY` | `true` | `/healthz`, `/readyz`, `/metrics` stay open. |
| `GATEWAY_BACKENDS` | two mock backends | JSON list. `kind` is `mock` or `openai`. |
| `GATEWAY_ROUTES` | mock chains | JSON list of `{model, backends, strategy}`. |
| `GATEWAY_REDIS_ENABLED` | `true` | On connect failure the cache drops to memory. |
| `GATEWAY_REDIS_URL` | `redis://localhost:6379/0` | |
| `GATEWAY_CACHE_ENABLED` | `true` | Streaming and `Cache-Control: no-cache` bypass. |
| `GATEWAY_CACHE_TTL_SECONDS` | `300` | |
| `GATEWAY_CACHE_MAX_ENTRIES` | `2048` | Memory LRU cap when Redis is unused. |
| `GATEWAY_RATE_LIMIT_RPM` | `120` | Token refill rate per API key. |
| `GATEWAY_RATE_LIMIT_BURST` | `30` | Bucket capacity. |
| `GATEWAY_CIRCUIT_FAILURE_THRESHOLD` | `5` | Failures inside the window that open the circuit. |
| `GATEWAY_CIRCUIT_WINDOW_SECONDS` | `30` | Sliding window. |
| `GATEWAY_CIRCUIT_RECOVERY_SECONDS` | `15` | Time in `open` before a half-open probe. |
| `GATEWAY_REQUEST_TIMEOUT_SECONDS` | `60` | |
| `GATEWAY_CONNECT_TIMEOUT_SECONDS` | `5` | |

Example backend aimed at a local vLLM server:

```bash
export GATEWAY_BACKENDS='[
  {"name":"vllm","kind":"openai","base_url":"http://127.0.0.1:8000/v1","models":["local-small"],"timeout_seconds":30,"input_cost_per_million":0,"output_cost_per_million":0,"priority":10},
  {"name":"openai","kind":"openai","base_url":"https://api.openai.com/v1","api_key":"'"$OPENAI_API_KEY"'","models":["local-small"],"timeout_seconds":30,"input_cost_per_million":0.15,"output_cost_per_million":0.60,"priority":50}
]'
export GATEWAY_ROUTES='[{"model":"local-small","backends":["vllm","openai"],"strategy":"priority"}]'
```

`base_url` may include `/v1` or omit it. The client normalizes both.

## Endpoints

| Path | Purpose |
| --- | --- |
| `POST /v1/chat/completions` | Chat completion, JSON or SSE when `stream=true`. |
| `GET /v1/models` | Model ids from the routing table. |
| `GET /healthz` | Process liveness. |
| `GET /readyz` | At least one backend healthy and circuit not open. |
| `GET /metrics` | Prometheus text. |

Useful response headers: `X-Request-ID`, `X-Cache` (`HIT` / `MISS` / `BYPASS`),
`X-Gateway-Backend`, `X-RateLimit-Limit`, `X-RateLimit-Remaining`,
`X-RateLimit-Reset`, `Retry-After` on 429.

## Design notes

**Routing.** Each public model id maps to an ordered backend chain. `priority`
keeps that order. `cost` sorts by a 1:3 input:output price mix. `latency` sorts
by an EWMA of recent successful calls. `balanced` mixes normalized cost and
latency. The first backend whose circuit admits the request is tried; retryable
errors walk the rest of the chain.

**Circuit breaker.** Per backend, per process. Failures are counted in a sliding
window. Crossing the threshold opens the circuit and traffic skips that backend
until `recovery_seconds` pass. Half-open admits one probe at a time. A failed
probe re-opens immediately. Successes required to close are configurable
(`GATEWAY_CIRCUIT_HALF_OPEN_SUCCESSES`, default 2 in process settings, 1 in the
unit tests so recovery is easy to assert).

This state is not shared across replicas. Two pods can disagree about a backend
for one recovery interval. That is cheaper than putting Redis on the hot path
of every completion. If you run a large HPA and a flapping backend, expect
uneven failover until each replica trips on its own.

**Cache.** Keys are a SHA-256 of model, messages, and sampling parameters.
`stream`, `user`, and request ids are excluded. Identical greedy requests hit.
Non-zero temperature still caches: the gateway stores whatever the backend
returned for that exact payload. That is useful for eval replay and wasteful
for creative generation; send `X-Cache-Bypass: 1` or `Cache-Control: no-cache`
when you need a fresh sample.

Redis timeouts are 250 ms. A dead Redis must not add a second to every call, so
the client marks Redis down for a cooldown and serves from the in-process LRU.
Cache entries written during the outage live in memory on that replica only.

**Rate limit.** Token bucket per API key, in memory. With `N` replicas the
cluster-wide ceiling is roughly `N * rpm` unless you put a shared limiter in
front (ingress, Redis). The in-process bucket still stops a single client from
pinning one worker.

**Latency and cost.** Mock backends return in well under a millisecond, so
local p99 is dominated by Python and JSON, not the model. Against vLLM the
gateway adds a few milliseconds plus any cache lookup. Cache hits avoid the
GPU entirely; that is the main cost lever. Fallback to a hosted API is a
reliability choice with a real bill attached: set `input_cost_per_million` and
`output_cost_per_million` so the `cost` strategy does not prefer the expensive
pool while the cheap one is healthy.

**Streaming.** The OpenAI-compatible client requests `stream_options.include_usage`
when the server supports it. Token counters fall back to a character estimate
if usage is missing.

## Kubernetes

```bash
helm upgrade --install gateway deploy/helm/ml-inference-gateway \
  --set image.repository=ml-inference-gateway \
  --set image.tag=0.1.0 \
  --set-string apiKeys=dev-local-key
```

The chart ships a Deployment, Service, HPA, and ServiceMonitor. Prometheus
Operator must be installed for the ServiceMonitor CRD. Redis is not part of
the chart; point `GATEWAY_REDIS_URL` at the instance you already run.

## Layout

```
src/gateway/          application package
tests/                pytest suite
scripts/load_test.py  async latency / cache hit measurement
deploy/helm/          chart
deploy/prometheus.yml scrape config for compose
```

## License

MIT. Copyright 2026 Michael Olurin.
