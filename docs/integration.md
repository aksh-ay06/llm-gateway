# Pointing Projects 1–3 at the gateway

All three projects build their client with `anthropic.Anthropic()` and no arguments, so the SDK
reads its base URL and key from the environment. None of them needs a code change.

| Project | Code | Gateway app | Set in its `.env` |
|---|---|---|---|
| Coverage policy assistant | `coverage_assistant/answer.py` | `coverage-assistant` | `ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY=$GATEWAY_KEY_COVERAGE` |
| Claims exception triage agent | `claims_triage/agent.py` | `claims-triage` | `ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY=$GATEWAY_KEY_TRIAGE` |
| Claims document extraction | `claims_extract/llm.py` | `claims-extract` | `ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY=$GATEWAY_KEY_EXTRACT` |

```bash
# in each project's .env
ANTHROPIC_BASE_URL=http://localhost:8080      # or the internal ALB address on AWS
ANTHROPIC_API_KEY=<the app's gateway key>     # not an Anthropic key
```

`ANTHROPIC_API_KEY` takes precedence over an `ant auth login` profile, so setting it is enough to
route a project through the gateway. Unset both variables to go back to calling the API directly.

**Eval runs use a second key.** Each project has an eval app (`coverage-assistant-evals`,
`claims-triage-evals`, `claims-extract-evals`) with both caches off and no model fallback, so an
eval measures the model, never the cache or a substitute model, and its spend shows apart from
production on the dashboard. Run an eval with `ANTHROPIC_API_KEY=$GATEWAY_KEY_<APP>_EVALS`; no
code change and no `x-gateway-cache` header needed.

Generate a key with `uv run llm-gateway new-key`. Give the key to the project, and put it (or its
SHA-256, as `key_sha256`) in the gateway's config. The gateway never forwards an app's key
upstream; it uses its own Anthropic credentials.

## What each project gets

**Coverage policy assistant.** Its questions repeat across reviewers, so the app has the
semantic cache on. Its answer prompt moves into the gateway's registry as `coverage-answer`
(v1 and v2 are copied from the project's `prompts/`). To serve it from the gateway, send the
header and drop `system`:

```python
client.messages.create(..., extra_headers={"x-gateway-prompt": "coverage-answer"})  # or "coverage-answer@v1"
```

This is optional: with no header, the project's own system prompt is used and the ledger records
its SHA-256, so a prompt change still shows up on the dashboard. Evals that use the header should pin a
version (`coverage-answer@v2`).

**Claims triage agent.** It uses tools across several turns, so only the exact cache is on. It
is allowed to fall back from Opus 5.5 to Sonnet 5.5 when every Opus upstream fails. A fallback
model can't read Opus 5.5's thinking blocks (the API drops them), so a run that falls back mid-way
continues without its earlier reasoning. The response header `x-gateway-model-fallback: true`
says when that happened, and the agent's run log should record it.

Its agent runs on the SDK's tool runner, which uses message threads: the API holds the
conversation, and each later turn sends only what's new. The gateway never caches threaded
requests and sends each later turn to the upstream that holds the thread. If that upstream is
down, the SDK is told the thread is gone and replays the conversation on another one by itself.

**Claims document extraction.** Its tier calls are one-shot and deterministic for a given
document, so the exact cache saves a re-run when a document is re-extracted.

## Errors the projects will see

| Situation | Status | SDK exception | Retried by the SDK? |
|---|---|---|---|
| Daily budget used up | 429 | `RateLimitError` | No (`x-should-retry: false`; resets 00:00 UTC) |
| Over requests-per-minute | 429 | `RateLimitError` | Yes, after `retry-after-ms` |
| Every upstream overloaded or its circuit open | 529 | `APIStatusError` (529, `overloaded_error`) | Yes |
| Every upstream rate-limited | 429 | `RateLimitError` | Yes, after the upstream's `retry-after` |
| Model not allowed for the app | 403 | `PermissionDeniedError` | No |
| Bad or missing gateway key | 401 | `AuthenticationError` | No |
| Request error from the API (bad field and so on) | 400 | `BadRequestError` | No; the API's own message is passed through |
| Stream broken after it started | event `error` in the stream | `APIError` from the stream | No |

Every response carries `x-gateway-request-id`, which is the key to the request's row in the
ledger and its trace.
