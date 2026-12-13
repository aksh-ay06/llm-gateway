# Load test

```bash
uv sync --group load
uv run --group load python loadtest/run.py                       # 4 scenarios x 60 s, 150 req/s
uv run --group load python loadtest/run.py --only baseline --users 300 --seconds 60
UPSTREAM_HTTP=httpx uv run --group load python loadtest/run.py --only baseline   # the old client
```

Each scenario gets fresh mock upstreams and a fresh gateway (cold caches, empty ledger). Results
go to `results/<date>/`: one JSON per scenario (steady state, whole run, per outage phase, and
the gateway's own summary) and `summary.md`.

- `locustfile.py`: the Locust user (one request per second, 20% streamed).
- `workload.py`: the questions and their popularity. Separate from Locust because importing Locust
  monkey-patches the standard library with gevent, which breaks asyncio in the same process.
- `run.py`: starts the processes, injects the failures, computes the numbers.

Results on 2026-12-13, and what they mean, are in DECISIONS.md.
