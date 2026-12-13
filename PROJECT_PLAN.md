# Project Plan: LLM Gateway

## Problem

Projects 1–3 (coverage policy assistant, claims triage agent, claims document extraction) each
call the Anthropic API directly. Nothing sits between them and the provider, so:

- one rate limit or overload error fails the request, unless each app retries on its own;
- nobody sees total spend, or spend per app, until the invoice;
- a runaway loop in one app can burn the shared budget;
- the same policy question is paid for again every time a reviewer asks it;
- prompt changes are buried in each app's code, with no record of which version served a request.

- **User:** the engineer who runs these apps (an internal AI platform team, in a real company).
- **Input:** Anthropic Messages API requests from the apps.
- **Output:** the same responses, plus failover, caching, budgets, prompt versions, traces and a
  cost dashboard.
- **Success check:** the apps work unchanged except for `ANTHROPIC_BASE_URL` and their key; a load
  test reaches 100+ req/s with p95 under 2 s and a cache hit rate above 40%, and requests keep
  succeeding while one upstream fails.

## Evidence

The AI Engineering Field Guide's job data (9,760 postings, Feb–Nov 2026):

- roles near AI (platform, infrastructure, tooling) grew from 22% to 33% of postings;
- observability is named in 2,018 postings and monitoring in 1,414;
- interviewers test cost and latency reasoning: token budgets, model routing, caching;
- one public take-home asked for exactly this: routing, exact and semantic caching, failover with
  health checks, tracing, 100+ req/s, p95 under 2 s, cache hit rate above 40%.

## Version 1

- `POST /v1/messages` compatible with the Anthropic API, streaming and not.
- Per-app keys, so every request is attributed to an app.
- Retries with backoff, `retry-after`, a circuit breaker per upstream, failover in priority order.
- Exact cache, and a semantic cache that apps opt into.
- Daily token and dollar budgets per app, and a request rate limit.
- A prompt registry with pinned versions and weighted splits between versions.
- A JSONL and SQLite usage ledger, Prometheus metrics, OpenTelemetry traces, a built-in dashboard.
- A mock upstream that injects failures, and a Locust load test.

## Not in version 1

- Multi-instance state: caches, budgets and breakers live in one process.
- Amazon Bedrock and Vertex upstreams, which need their own request signing.
- Message Batches and the Files API.
