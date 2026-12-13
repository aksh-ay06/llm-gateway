# Decision Log

Each entry records a decision that changes how the gateway behaves or how it is measured: what I
chose, why, and the result. I built this with Claude Code as a pair programmer. Claude drafted the
code, the plan and these entries; the decisions are mine.

---

## 2026-12-13: Speak the Anthropic Messages API, not a generic one

- **The gateway exposes `POST /v1/messages` in Anthropic's shape.** Projects 1–3 all use the
  Anthropic Python SDK, so pointing them at the gateway is two environment variables:
  `ANTHROPIC_BASE_URL` and `ANTHROPIC_API_KEY` (set to the app's gateway key). No code changes.
- **Upstream calls use httpx, not the SDK.** A proxy must forward fields, beta headers and stream
  events it doesn't know about, unchanged. The SDK would parse them into its own types first.
  The SDK is still used in the tests, as the client, to prove compatibility.
- **The other "provider" is an OpenAI-compatible server (vLLM, Ollama), for plain text only.**
  Translating tools, structured output, images or citations would change what the client gets
  back, so those requests skip it. A wrong-shaped answer is worse than a failed request.
- **The SDK honours `x-should-retry: false`.** The gateway sends it on errors that retrying can't
  fix (budget exhausted, bad key), so a client doesn't burn its retries on them.

## 2026-12-13: The semantic cache threshold, from labelled pairs

I first set the threshold at 0.92 by feel. Then I measured it.

- **The set:** 54 pairs of coverage questions (`evals/semantic_pairs.jsonl`). 24 can share one
  answer. 30 can't, and are built to be hard: they swap a code, a population, a setting, a device
  or a negation, and keep the rest of the wording.
- **Two guards:** every token containing a digit (codes, claim IDs, amounts, dates) must match
  exactly, and so must the negation words.
- **Results, at the lowest threshold with zero false hits:**

  | Embedder | Threshold | Paraphrases caught | Different pairs the guards stopped |
  |---|---|---|---|
  | Hashing (no model) | 0.90 | 33% (8/24) | 1 |
  | all-MiniLM-L6-v2 | 0.975 | 46% (11/24) | 3 |
  | bge-small-en-v1.5 | 0.975 | 58% (14/24) | 2 |

- **What I learned:**
  - Neural embedders score the most dangerous pairs higher than real paraphrases: "covered"
    vs "not covered" scores 0.98–0.99, and CPT 99213 vs 99214 scores 0.96–0.99. Without the
    guards, no threshold below 0.99 would be safe.
  - Added qualifiers ("…in children", "…replacement", "continuous glucose monitor") pass both
    guards and score 0.90–0.96. They set the threshold, not the paraphrases.
  - My 0.92 guess was wrong in both directions: too strict for the hashing embedder (it scores
    real paraphrases 0.53–0.81) and too loose for the neural ones.
- **Decision:** hashing at 0.90 by default (no extra dependencies); bge-small at 0.975 with the
  `st` extra. The semantic cache stays opt-in per app, and only for one-turn text questions.
  Projects 2 and 3 keep it off: a near-match on a different claim is a wrong answer.
- **Limit:** zero false hits on 30 pairs is not proof of safety. The pair set should grow from
  real traffic: log near-misses (similarity just under the threshold) and label them.
- **A regression test** (`test_calibrated_default_threshold_has_no_false_hits_on_the_pair_set`)
  fails if a change to the embedder brings back a false hit.

## 2026-12-13: State lives in one process

- **Caches, budget counters, rate limiters and circuit breakers are in memory.** The usage ledger
  (SQLite) is the only thing on disk, and budgets are reloaded from it at startup.
- **So the gateway runs as one process.** `llm-gateway serve --workers 4` refuses to start:
  four workers would each enforce the whole daily budget and warm four separate caches.
- **What it costs:** one process tops out at ~235 req/s on the dev laptop (below). That is above
  the target, and far above what Projects 1–3 send. Running several instances needs the exact
  cache and the budget counters in Redis; that is the first item after version 1.

## 2026-12-13: The load test found the connection pool, not the gateway, was the limit

- **Symptom:** at 300 req/s offered, throughput stuck near 165 req/s and the gateway sat at one
  full core, with cache hits (which never leave the process) taking seconds.
- **Profile** (cProfile on the live server under Locust): most CPU was in httpcore's
  `_assign_requests_to_connections` — 20 million `is_idle()` calls in 35 s. httpcore 1.0 rescans
  the pool on every request, and its cleanup step counts idle connections once per idle
  connection, so the cost per request grows with the square of the pool size. An LLM gateway needs
  a large pool, because every upstream call holds a connection for seconds.
- **What didn't work:** a smaller pool per upstream (still quadratic), and a semaphore in front
  of httpcore so it never queues (the cleanup scan remained).
- **Fix:** upstream calls go through `httpx-aiohttp`, which runs httpx requests on aiohttp's
  connection pool and maps its errors to httpx's. The adapters and their tests didn't change. A
  per-upstream FIFO semaphore caps open requests and exports `gateway_upstream_in_flight`.
- **Result, back to back on the same machine state, 150 req/s offered:**

  | Upstream client | Served | p95 | p95 cache hits |
  |---|---:|---:|---:|
  | httpx, one shared pool (commit cb73771) | 80 req/s | 5.8 s | 2.9 s |
  | httpx, bounded pool per upstream | 77–85 req/s | 5.5–5.9 s | 2.5–2.8 s |
  | httpx-aiohttp, bounded per upstream | 145 req/s | 1.09 s | 0.34 s |

- **The ceiling now:** ~235 req/s at 300 offered (p95 2.8 s), with the remaining time in
  Windows' IOCP event loop. uvloop doesn't run on Windows; on Linux it should be higher, but I
  haven't measured it.
- **On the numbers themselves:** the laptop's speed drifted between runs (power and other apps).
  The same old commit served 147 req/s in the morning and 80 in the afternoon. Only back-to-back
  comparisons are evidence; every results file records the machine and settings.
- `server.upstream_http: httpx` keeps httpx's own client as an option.

## 2026-12-13: The mock rejects fast and answers slowly

The first mock waited the full model latency before returning an injected 429 or 529. The real
API rejects in milliseconds, so that charged every failover a whole extra model call and made
failover look slower than it is. The mock now waits `error_latency_ms` (20 ms) before an error
and the full latency before an answer.

## 2026-12-13: What the load test shows, and what it doesn't

At 150 req/s offered, 60 s per scenario, mocks answering in 0.8 s ± 0.4 s:

| Scenario | Served | Errors | Cache hit rate | p95 |
|---|---:|---:|---:|---:|
| Healthy upstreams | 146.8 req/s | 0% | 80.9% | 1.06 s |
| Primary fails 12% of calls (529, 429) | 146.6 req/s | 0% | 80.9% | 1.06 s |
| Primary down for 30% of the run, with failover | 146.3 req/s | 0% | 80.8% | 1.08 s |
| The same outage, failover off | 146.8 req/s | 8.6% (20.3% during it) | 86.6% | 0.96 s |

- **Failover:** every request during the outage succeeded. The primary's circuit opened 5 times
  (it probes every 5 s and fails again while the outage lasts), so most requests skipped the dead
  upstream instead of paying for a failed attempt.
- **Without failover**, 20% of requests failed during the outage, all of them cache misses. The
  cache kept the other 80% working. Errors continued for a few seconds after the outage, until
  the circuit's cooldown let a probe through.
- **The cache hit rate is a property of the workload, not the gateway.** The load test asks 400
  distinct questions with a Zipf popularity (s = 1.1), in three wordings, plus 15% one-off
  questions. Real reviewer traffic may repeat less. The number to watch in production is the
  dashboard's hit rate, not this one.
- **Not measured:** the real API (its latency, and long streamed answers that hold a connection
  for tens of seconds), Linux, and the Docker image under load.

## 2026-12-13: Smoke test against the real API

Eight checks through the gateway on Haiku 5.5, with the anthropic SDK as the client: 8/8 passed,
$0.0001 in total (`evals/results/real-api-smoke-2026-12-13.json`). The smoke config's first
upstream is a dead address, so every uncached call also proved failover against the real API.
The gateway's cost estimate matched the API's usage exactly (27 input + 62 output tokens on
Haiku 5.5 = $0.0000337).

Two things it taught me:

- **My test was wrong once.** I expected the API to reject `max_tokens: 0`, and it accepted it.
  The gateway was right to pass it through: it should never second-guess what the API accepts.
  The check now uses an unknown field, which the API does reject.
- **The gateway dropped Anthropic's `request-id` on passed-through errors.** The error body came
  through, but without the id an app can't quote a failure to Anthropic support. Fixed: the
  provider's request-id now rides along on 4xx responses, and the mock sends one on its errors so
  the tests cover it.

The run used a short-lived OAuth token from `ant auth login`, sent upstream as a bearer token
(upstream `auth.type: bearer`). It was read into an environment variable for the run, never
printed, logged or written, which the run checks by grepping its own log and results.

## 2026-12-13: Projects 1-3 through the gateway, and message threads

Each project ran end to end through the gateway against the real API, with only
`ANTHROPIC_BASE_URL` and `ANTHROPIC_API_KEY` changed (about $0.27 in total, each app capped at $1
in the run's config):

| Project | What ran | Result through the gateway |
|---|---|---|
| 1, coverage assistant | `coverage ask`, the same question twice | Answered with citations ($0.066); the repeat was an exact cache hit, $0 |
| 2, triage agent | `triage run CLM-000350`, twice | Proposed `recommend_deny` in 3 steps both times ($0.074, then $0.056 with Anthropic's prompt cache) |
| 3, extraction | `extract run` on one claim, twice | Extracted on Haiku 5.5 ($0.0005); the repeat was an exact cache hit, $0 |
| 3, eval key | the same document twice | Both calls went to the API: eval keys never use the cache |

**The bug it found.** Project 2 failed on its second run. Its agent uses the SDK's tool runner,
which uses message threads (beta): after the first turn, the SDK sends only the new messages and
`thread: {type: continue, previous_message_id}`, and the API holds the rest. The gateway served
turn 1 from its exact cache under a new id, the API had no thread for that id, and turn 2 got a
404. The SDK recovers from exactly that (it replays the conversation as a new thread) when the
error carries `error.details.error_code: thread_not_found`, but the gateway had treated the 404
as "this upstream lacks the model", tried the fallback model, and replaced the API's error with
its own, details gone.

The fix, in three parts:

- **Threaded requests are never cached** (lookup or store): a continue depends on state the API
  holds, and a cached reply's id has no thread behind it.
- **A continue goes to the upstream that created its thread** (reply id -> upstream, in memory,
  last 100,000 replies), and threaded requests never fall back to another model. If that upstream
  is down, the gateway answers `thread_not_found` itself, and the SDK replays the conversation as
  a new thread on whichever upstream is up. A test drives the real SDK through exactly that.
- **Thread errors pass through untouched**: no failover, no retry (409 `thread_already_continued`
  is normally retryable), no circuit-breaker failure.

The mock upstream now holds threads per upstream, the way the API does, and 15 tests cover this;
with the fix removed, 4 of them fail, one of them the real SDK repeating Project 2's failure.

**Still open.** The projects compute their own cost from `usage`, so a gateway cache hit is logged
in the project as if it were paid (Project 1's log says $0.066 for the cached repeat; the gateway's
ledger says $0). The gateway's ledger is right; reading `x-gateway-cost-usd` in each project would
fix their logs. Eval runs are unaffected, since eval keys never hit the cache.
