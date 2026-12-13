# LLM Gateway

A service between the claims apps (Projects 1–3) and the model providers. It speaks the Anthropic
Messages API, so an app switches to it by changing two environment variables, and it adds what
each app would otherwise build alone: failover, caching, per-app budgets, prompt versions, and a
trace and cost record for every request.

## Results

Load test on 2026-12-13: Locust against the gateway and two mock upstreams (0.8 s ± 0.4 s per
answer), all on one Windows laptop (4 cores), 60 s per scenario, 150 req/s offered.

| Scenario | Served | Errors | Cache hit rate | p95 latency |
|---|---:|---:|---:|---:|
| Healthy upstreams | 146.8 req/s | 0% | 80.9% | 1.06 s |
| Primary fails 12% of calls (529, 429) | 146.6 req/s | 0% | 80.9% | 1.06 s |
| Primary down for 30% of the run | 146.3 req/s | 0% | 80.8% | 1.08 s |
| The same outage, failover turned off | 146.8 req/s | 8.6% (20% during the outage) | 86.6% | 0.96 s |

- **Targets** (100+ req/s, p95 under 2 s, cache hit rate over 40%): met. One process tops out
  near 235 req/s on this laptop.
- **Failover** kept every request working through the outage; without it, one in five failed.
- **The hit rate depends on the workload:** 400 distinct questions with a Zipf popularity, three
  wordings each, and 15% one-off questions (`loadtest/workload.py`). Real traffic may repeat less.
- **The load test found a bottleneck in httpx's connection pool** (its cost grows with the square
  of the pool size). Moving upstream calls to aiohttp's pool raised throughput 1.8× at the same
  load. The profile, what didn't work, and the numbers are in [DECISIONS.md](DECISIONS.md).
- **Semantic cache threshold:** calibrated on 54 labelled question pairs, with no false hits. The
  neural embedders scored "covered" vs "not covered" at 0.98, which is why the cache also
  requires codes and negations to match exactly ([DECISIONS.md](DECISIONS.md)).

Full numbers: [loadtest/results/2026-12-13](loadtest/results/2026-12-13/summary.md).

## What it does

```
app (anthropic SDK) ──► auth ─► rate limit ─► prompt registry ─► exact cache ─► semantic cache
                                                                                     │ miss
        ◄── response + x-gateway-* headers ◄── cost, budget, ledger, trace ◄── router ┘
                                                                   │
                                     retries ─► circuit breaker ─► failover ─► model fallback
                                                                   │
                                        Anthropic (primary) · Anthropic (second workspace) · local OpenAI-compatible
```

- **Anthropic-compatible:** `POST /v1/messages` (streaming and not) and `/v1/messages/count_tokens`.
  Unknown fields, beta headers and stream events pass through unchanged.
- **Failover:** retries with jittered backoff, `retry-after` honoured up to a limit (beyond it,
  fail over instead of waiting), a circuit breaker per upstream, upstreams in priority order, and
  an opt-in fallback model per app. A stream fails over only before its first event.
- **Caching:** an exact cache, and a semantic cache that apps opt into, for one-turn questions
  only. Answers that stopped at `max_tokens`, used live server tools, or broke mid-stream are
  never cached. `x-gateway-cache: bypass | refresh` per request.
- **Budgets:** daily token and dollar budgets per app, with in-flight requests reserved so
  concurrent requests can't overspend; a requests-per-minute limit. A spent budget is a 429 the
  SDK doesn't retry, with `retry-after` at the UTC reset.
- **Prompt versions:** `prompts/<name>/<version>.md`, chosen with `x-gateway-prompt: name` (weighted
  split, sticky per user) or `name@v1` (pinned). Requests with their own `system` prompt get its
  hash in the ledger.
- **Observability:** an OpenTelemetry span per request with `gen_ai.*` attributes and child spans;
  Prometheus metrics at `/metrics`; a provisioned Grafana dashboard; a built-in `/dashboard`
  (spend, savings, hit rate, p95, circuits, budgets); a SQLite and JSONL ledger, one row per request.

Every response says what happened: `x-gateway-upstream`, `x-gateway-cache`,
`x-gateway-attempts`, `x-gateway-cost-usd`, `x-gateway-prompt-version`, `x-gateway-request-id`.

## Run it

```bash
uv sync
uv run pytest -q                                  # 355 tests, no network, no API key

# Gateway in front of two mock upstreams, no API key needed:
export GATEWAY_KEY_LOADTEST=dev-key
uv run llm-gateway mock --port 9101 &
uv run llm-gateway mock --port 9102 &
uv run llm-gateway serve --config config/loadtest.yaml --port 8080
# then: http://localhost:8080/dashboard

# The whole stack (gateway, mocks, Jaeger, Prometheus, Grafana):
cp .env.example .env    # fill in keys; generate app keys with: uv run llm-gateway new-key
docker compose up --build
```

To use the real API, run with `config/gateway.yaml` and set `ANTHROPIC_API_KEY`. To check a
deployment against the real API cheaply, run `config/smoke.yaml` and `scripts/smoke_real_api.py`
(Haiku 5.5 only, capped at $0.05 a day by the gateway's own budget). To point
Projects 1–3 at the gateway, see [docs/integration.md](docs/integration.md). To deploy on AWS
(ECS Fargate), see [deploy/aws/README.md](deploy/aws/README.md).

## What was not tested

- **The real Anthropic API, beyond a smoke test.** The tests and load tests use the mock upstream.
  A smoke test (`scripts/smoke_real_api.py`, 8 checks on Haiku 5.5, $0.0001) passed against the
  real API through the gateway: failover from a dead upstream, exact and semantic cache hits,
  streaming, tool use, `count_tokens`, the API's own 400 passed through with its request-id, and
  the model allowlist ([results](evals/results/real-api-smoke-2026-12-13.json)). Real latency
  under load, long streams and the OpenAI-compatible upstream were not tested against real servers.
- **Docker and Compose.** Docker isn't installed on the dev machine. CI builds the image and
  smoke-tests the container; the Compose stack (Jaeger, Prometheus, Grafana) hasn't been run.
- **AWS.** The deployment guide and task definition are written, not deployed.
- **Linux performance.** All numbers are from Windows, where uvloop is unavailable.
- **Projects 1–3 under real traffic.** Each ran end to end through the gateway against the real
  API (one question, one claim, one document, each twice; results in
  [DECISIONS.md](DECISIONS.md)), but not at volume or over days. That run found that threaded
  agent requests must never be cached, now fixed and tested.

## Layout

```
src/llm_gateway/
  app.py            the HTTP app and the request path
  router.py         retries, circuit breakers, failover, model fallback
  resilience.py     backoff and the circuit breaker
  cache/            exact cache, semantic cache, embedders, what may be cached
  budget.py         daily budgets and rate limits
  ledger.py         SQLite and JSONL usage ledger
  prompts.py        prompt registry
  telemetry.py      OpenTelemetry spans and Prometheus metrics
  pricing.py        model prices and cost per request
  upstreams/        Anthropic and OpenAI-compatible adapters, the upstream HTTP client
  mock_upstream.py  a fake Anthropic API that injects failures
config/             gateway.yaml (real API), loadtest.yaml, compose.yaml
prompts/            versioned system prompts
evals/              semantic cache calibration: labelled pairs, script, results
loadtest/           Locust workload, runner, results
deploy/             Prometheus, Grafana, AWS
```

[PROJECT_PLAN.md](PROJECT_PLAN.md) has the problem and scope; [DECISIONS.md](DECISIONS.md) has
each decision, what it was based on, and what came of it.
