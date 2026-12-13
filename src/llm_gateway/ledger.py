"""The usage ledger: one row per request, in SQLite (for budgets and the dashboard) and,
optionally, one JSON line per request (for grep and log shipping).

Writes go through a queue and a single background task, in batches, so a request never waits on
disk. `flush()` drains the queue (tests, shutdown).
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_day(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


@dataclass
class UsageRecord:
    id: str
    ts: float
    app: str
    requested_model: str
    model: str | None = None
    upstream: str | None = None
    status: int = 200
    error_type: str | None = None
    stream: bool = False
    cache: str = "miss"  # miss | exact | semantic | bypass | off
    prompt: str | None = None
    prompt_version: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float | None = None
    saved_usd: float | None = None
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    attempts: int = 0
    failover: bool = False
    model_fallback: bool = False
    similarity: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def day(self) -> str:
        return utc_day(self.ts)

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.cache_read_tokens + self.cache_write_tokens


COLUMNS = [
    "id", "ts", "day", "app", "requested_model", "model", "upstream", "status", "error_type", "stream",
    "cache", "prompt", "prompt_version", "input_tokens", "output_tokens", "cache_read_tokens",
    "cache_write_tokens", "cost_usd", "saved_usd", "latency_ms", "ttft_ms", "attempts", "failover",
    "model_fallback", "similarity",
]

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS requests (
    id TEXT PRIMARY KEY, ts REAL NOT NULL, day TEXT NOT NULL, app TEXT NOT NULL,
    requested_model TEXT, model TEXT, upstream TEXT, status INTEGER, error_type TEXT, stream INTEGER,
    cache TEXT, prompt TEXT, prompt_version TEXT, input_tokens INTEGER, output_tokens INTEGER,
    cache_read_tokens INTEGER, cache_write_tokens INTEGER, cost_usd REAL, saved_usd REAL,
    latency_ms REAL, ttft_ms REAL, attempts INTEGER, failover INTEGER, model_fallback INTEGER,
    similarity REAL
);
CREATE INDEX IF NOT EXISTS requests_app_day ON requests (app, day);
CREATE INDEX IF NOT EXISTS requests_ts ON requests (ts);
"""


class Ledger:
    def __init__(self, path: str, log_path: str | None = None, batch_size: int = 200, interval_s: float = 0.2):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        if path != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size
        self.interval_s = interval_s
        self._queue: asyncio.Queue[UsageRecord] | None = None
        self._task: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        self.write_errors = 0

    # --- writing -------------------------------------------------------------------------------

    def start(self) -> None:
        if self._task is None:
            self._queue = asyncio.Queue()
            self._task = asyncio.create_task(self._run())

    def record(self, rec: UsageRecord) -> None:
        if self._queue is None:  # not started (sync tests): write straight away
            self._write([rec])
        else:
            self._queue.put_nowait(rec)

    async def _run(self) -> None:
        assert self._queue is not None
        while True:
            first = await self._queue.get()
            batch = [first]
            deadline = time.monotonic() + self.interval_s
            while len(batch) < self.batch_size:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self._queue.get(), timeout))
                except asyncio.TimeoutError:
                    break
            async with self._lock:
                await asyncio.to_thread(self._write, batch)
            for _ in batch:
                self._queue.task_done()

    async def flush(self) -> None:
        if self._queue is not None:
            await self._queue.join()

    async def close(self) -> None:
        await self.flush()
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        self.conn.close()

    def _write(self, batch: list[UsageRecord]) -> None:
        rows = []
        for r in batch:
            d = asdict(r)
            d["day"] = r.day
            rows.append(tuple(int(d[c]) if isinstance(d[c], bool) else d[c] for c in COLUMNS))
        try:
            self.conn.executemany(
                f"INSERT OR REPLACE INTO requests ({','.join(COLUMNS)}) VALUES ({','.join('?' * len(COLUMNS))})", rows)
            self.conn.commit()
        except sqlite3.Error:
            self.write_errors += 1
        if self.log_path:
            try:
                with self.log_path.open("a", encoding="utf-8") as f:
                    for r in batch:
                        d = asdict(r)
                        d["day"] = r.day
                        f.write(json.dumps(d, separators=(",", ":")) + "\n")
            except OSError:
                self.write_errors += 1

    # --- reading -------------------------------------------------------------------------------

    def day_totals(self, day: str) -> dict[str, tuple[int, float]]:
        """Tokens and dollars per app for one UTC day, for budgets after a restart."""
        cur = self.conn.execute(
            "SELECT app, COALESCE(SUM(input_tokens+output_tokens+cache_read_tokens+cache_write_tokens),0),"
            " COALESCE(SUM(cost_usd),0) FROM requests WHERE day=? GROUP BY app", (day,))
        return {app: (int(t), float(c)) for app, t, c in cur.fetchall()}

    def summary(self, since_ts: float) -> dict[str, Any]:
        q = self.conn.execute
        by_app = [dict(zip(("app", "requests", "errors", "cache_hits", "tokens", "cost_usd", "saved_usd"), row)) for row in q(
            "SELECT app, COUNT(*), SUM(status>=400), SUM(cache IN ('exact','semantic')),"
            " SUM(input_tokens+output_tokens+cache_read_tokens+cache_write_tokens),"
            " ROUND(COALESCE(SUM(cost_usd),0),6), ROUND(COALESCE(SUM(saved_usd),0),6)"
            " FROM requests WHERE ts>=? GROUP BY app ORDER BY app", (since_ts,)).fetchall()]
        by_model = [dict(zip(("model", "requests", "cost_usd", "input_tokens", "output_tokens"), row)) for row in q(
            "SELECT COALESCE(model, requested_model), COUNT(*), ROUND(COALESCE(SUM(cost_usd),0),6),"
            " SUM(input_tokens), SUM(output_tokens) FROM requests WHERE ts>=? GROUP BY 1 ORDER BY 3 DESC",
            (since_ts,)).fetchall()]
        by_upstream = [dict(zip(("upstream", "requests", "failovers"), row)) for row in q(
            "SELECT upstream, COUNT(*), SUM(failover) FROM requests WHERE ts>=? AND upstream IS NOT NULL"
            " GROUP BY upstream ORDER BY 2 DESC", (since_ts,)).fetchall()]
        lat = [r[0] for r in q("SELECT latency_ms FROM requests WHERE ts>=? AND status<400 AND cache NOT IN ('exact','semantic') ORDER BY latency_ms",
                               (since_ts,)).fetchall()]
        hourly = [dict(zip(("hour", "requests", "cost_usd", "cache_hits", "errors"), row)) for row in q(
            "SELECT CAST(ts/3600 AS INTEGER)*3600, COUNT(*), ROUND(COALESCE(SUM(cost_usd),0),6),"
            " SUM(cache IN ('exact','semantic')), SUM(status>=400) FROM requests WHERE ts>=? GROUP BY 1 ORDER BY 1",
            (since_ts,)).fetchall()]
        recent = [dict(zip(COLUMNS, row)) for row in q(
            f"SELECT {','.join(COLUMNS)} FROM requests ORDER BY ts DESC LIMIT 25").fetchall()]
        total = sum(a["requests"] for a in by_app)
        hits = sum(a["cache_hits"] or 0 for a in by_app)
        return {
            "since_ts": since_ts,
            "requests": total,
            "cache_hit_rate": round(hits / total, 4) if total else 0.0,
            "cost_usd": round(sum(a["cost_usd"] for a in by_app), 6),
            "saved_usd": round(sum(a["saved_usd"] for a in by_app), 6),
            "latency_ms_upstream": {"p50": _pct(lat, 50), "p95": _pct(lat, 95), "p99": _pct(lat, 99), "n": len(lat)},
            "by_app": by_app, "by_model": by_model, "by_upstream": by_upstream, "hourly": hourly, "recent": recent,
        }


def _pct(sorted_vals: list[float], p: float) -> float | None:
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(sorted_vals) - 1)
    return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo), 2)
