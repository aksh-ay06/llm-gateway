"""Run the load-test scenarios end to end and write the results.

    uv run --group load python loadtest/run.py              # all scenarios, 60 s each
    uv run --group load python loadtest/run.py --only baseline --seconds 20

For each scenario this starts two mock upstreams and a fresh gateway (cold caches, empty ledger),
runs Locust headless against it, injects the scenario's failures, and then computes throughput,
latency percentiles, cache hit rate and error rate from Locust's per-request log. Results go to
loadtest/results/<date>/: one JSON per scenario and a summary.md.

Nothing here calls the real API: the upstreams are llm_gateway.mock_upstream.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
GW_PORT, P1, P2 = 8089, 9101, 9102
KEY = "loadtest-key"

# Upstream latency for a short answer: 0.8 s +/- 0.4 s, uniform. Errors return in 20 ms.
LATENCY = ["--latency-ms", "800", "--jitter-ms", "400"]

SCENARIOS = {
    "baseline": {
        "about": "Both upstreams healthy.",
        "primary": [], "failover": True, "outage": None,
    },
    "flaky-primary": {
        "about": "Primary returns 529 on 8% and 429 (retry-after 1 s) on 4% of calls; secondary healthy.",
        "primary": ["--p529", "0.08", "--p429", "0.04", "--retry-after-s", "1"], "failover": True, "outage": None,
    },
    "outage-with-failover": {
        "about": "Primary answers 503 to everything from 35% to 65% of the run; secondary healthy.",
        "primary": [], "failover": True, "outage": (0.35, 0.65),
    },
    "outage-without-failover": {
        "about": "The same outage with the secondary upstream disabled: what failover is worth.",
        "primary": [], "failover": False, "outage": (0.35, 0.65),
    },
}


def post_json(url: str, data: dict) -> None:
    req = urllib.request.Request(url, data=json.dumps(data).encode(), headers={"content-type": "application/json"})
    urllib.request.urlopen(req, timeout=5).read()


def wait_http(url: str, timeout: float = 30) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=1).read()
            return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError(f"{url} did not come up")


def pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    vals = sorted(vals)
    k = (len(vals) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(vals) - 1)
    return round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 1)


def window_stats(rows: list[dict], start: float, end: float) -> dict:
    w = [r for r in rows if start <= r["t"] < end]
    if not w:
        return {"requests": 0}
    ok = [r for r in w if r["ok"]]
    hits = [r for r in ok if r["cache"] in ("exact", "semantic")]
    misses = [r for r in ok if r["cache"] not in ("exact", "semantic")]
    via_secondary = [r for r in misses if r["upstream"] == "mock-secondary"]
    return {
        "requests": len(w),
        "req_per_s": round(len(w) / (end - start), 1),
        "error_rate": round(1 - len(ok) / len(w), 4),
        "errors_by_status": _count(str(r["status"]) for r in w if not r["ok"]),
        "cache_hit_rate": round(len(hits) / len(ok), 4) if ok else None,
        "exact_hits": sum(r["cache"] == "exact" for r in ok),
        "semantic_hits": sum(r["cache"] == "semantic" for r in ok),
        "latency_ms_all": {"p50": pct([r["ms"] for r in ok], 50), "p95": pct([r["ms"] for r in ok], 95),
                           "p99": pct([r["ms"] for r in ok], 99)},
        "latency_ms_misses": {"p50": pct([r["ms"] for r in misses], 50), "p95": pct([r["ms"] for r in misses], 95)},
        "latency_ms_hits": {"p50": pct([r["ms"] for r in hits], 50), "p95": pct([r["ms"] for r in hits], 95)},
        "answered_by_secondary": len(via_secondary),
        "retried_or_failed_over": sum(1 for r in misses if r["attempts"] and int(r["attempts"]) > 1),
    }


def _count(items) -> dict:
    out: dict[str, int] = {}
    for i in items:
        out[i] = out.get(i, 0) + 1
    return out


def run_scenario(name: str, spec: dict, seconds: int, users: int, out_dir: Path, py: str) -> dict:
    env = {**os.environ, "GATEWAY_KEY_LOADTEST": KEY, "PYTHONUNBUFFERED": "1"}
    work = Path(tempfile.mkdtemp(prefix=f"gw-{name}-"))
    cfg = yaml.safe_load((ROOT / "config/loadtest.yaml").read_text())
    cfg["server"]["ledger_path"] = str(work / "usage.sqlite")
    cfg["upstreams"][0]["base_url"] = f"http://127.0.0.1:{P1}"
    cfg["upstreams"][1]["base_url"] = f"http://127.0.0.1:{P2}"
    cfg["upstreams"][1]["enabled"] = spec["failover"]
    if os.environ.get("UPSTREAM_HTTP"):
        cfg["server"]["upstream_http"] = os.environ["UPSTREAM_HTTP"]
    cfg_path = work / "gateway.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    procs: list[subprocess.Popen] = []
    log_files = []

    def start(args: list[str], tag: str) -> None:
        f = open(work / f"{tag}.log", "w")
        log_files.append(f)
        procs.append(subprocess.Popen([py, "-m", "llm_gateway.cli", *args], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT))

    try:
        start(["mock", "--port", str(P1), "--seed", "1", *LATENCY, *spec["primary"]], "mock-primary")
        start(["mock", "--port", str(P2), "--seed", "2", *LATENCY], "mock-secondary")
        start(["serve", "--config", str(cfg_path), "--port", str(GW_PORT), "--log-level", "warning"], "gateway")
        for port in (P1, P2):
            wait_http(f"http://127.0.0.1:{port}/_stats")
        wait_http(f"http://127.0.0.1:{GW_PORT}/healthz")

        req_log = work / "requests.jsonl"
        locust_env = {**env, "LOCUST_LOG": str(req_log)}
        t_start = time.time()
        outage_at = None
        if spec["outage"]:
            a, b = spec["outage"]
            outage_at = (t_start + a * seconds, t_start + b * seconds)

            def outage():
                time.sleep(a * seconds)
                post_json(f"http://127.0.0.1:{P1}/_control", {"force_status": 503})
                time.sleep((b - a) * seconds)
                post_json(f"http://127.0.0.1:{P1}/_control", {"force_status": None})

            threading.Thread(target=outage, daemon=True).start()
        locust = subprocess.run(
            [py, "-m", "locust", "-f", str(ROOT / "loadtest/locustfile.py"), "--headless", "--only-summary",
             "-u", str(users), "-r", str(max(10, users // 2)), "-t", f"{seconds}s", "--stop-timeout", "5",
             "--host", f"http://127.0.0.1:{GW_PORT}", "--loglevel", "WARNING"],
            cwd=ROOT, env=locust_env, capture_output=True, text=True)
        t_end = time.time()
        summary = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{GW_PORT}/admin/summary?hours=1", timeout=10).read())
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
        for f in log_files:
            f.close()

    rows = [json.loads(line) for line in req_log.read_text().splitlines() if line.strip()]
    if not rows:
        raise RuntimeError(f"{name}: no requests recorded\n{locust.stdout[-2000:]}\n{locust.stderr[-2000:]}")
    first, last = min(r["t"] for r in rows), max(r["t"] for r in rows)
    steady_from = first + 5  # skip the ramp-up
    result = {
        "scenario": name, "about": spec["about"], "seconds": seconds, "users": users,
        "offered_req_per_s": users,  # each user sends one request per second
        "steady_state": window_stats(rows, steady_from, last),
        "whole_run": window_stats(rows, first, last + 0.001),
        "gateway": {k: summary[k] for k in ("requests", "cache_hit_rate", "cost_usd", "saved_usd", "latency_ms_upstream", "by_upstream")}
                   | {"circuits": {n: {"times_opened": u["times_opened"]} for n, u in summary["upstreams"].items()}},
    }
    if outage_at:
        a, b = outage_at
        result["phases"] = {
            "before_outage": window_stats(rows, steady_from, a),
            "during_outage": window_stats(rows, a, b),
            "after_outage": window_stats(rows, b, last + 0.001),
        }
    (out_dir / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{name}: {json.dumps(result['steady_state'])}", flush=True)
    return result


def summarize(results: list[dict], out_dir: Path, users: int, seconds: int) -> None:
    lines = [
        f"# Load test results ({date.today().isoformat()})",
        "",
        f"Locust, {users} users each sending 1 request/s ({users} req/s offered), {seconds} s per scenario, fresh "
        "gateway (cold caches) per scenario. Mock upstreams answer in 0.8 s +/- 0.4 s and reject in 20 ms. "
        "Gateway, mocks and Locust ran on one machine: "
        f"{platform.platform()}, {platform.processor() or platform.machine()}, Python {platform.python_version()}. "
        "Steady state excludes the first 5 s of ramp-up. Latency is measured by Locust, end to end.",
        "",
        "| Scenario | Req/s | Errors | Cache hit rate | p50 | p95 | p95 cache misses | p95 cache hits |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        s = r["steady_state"]
        lines.append(f"| {r['scenario']} | {s['req_per_s']} | {s['error_rate']:.2%} | {s['cache_hit_rate']:.1%} | "
                     f"{s['latency_ms_all']['p50']:.0f} ms | {s['latency_ms_all']['p95']:.0f} ms | "
                     f"{s['latency_ms_misses']['p95']:.0f} ms | {s['latency_ms_hits']['p95']:.0f} ms |")
    outage = [r for r in results if "phases" in r]
    if outage:
        lines += ["", "## During the outage", "",
                  "| Scenario | Phase | Requests | Errors | p95 | Answered by secondary |", "|---|---|---:|---:|---:|---:|"]
        for r in outage:
            for phase, s in r["phases"].items():
                if s["requests"]:
                    lines.append(f"| {r['scenario']} | {phase.replace('_', ' ')} | {s['requests']} | {s['error_rate']:.2%} | "
                                 f"{s['latency_ms_all']['p95'] or 0:.0f} ms | {s['answered_by_secondary']} |")
    lines += ["", "Each scenario's JSON has the full numbers (errors by status, exact vs semantic hits, "
              "retries, circuit openings, spend and savings as the gateway logged them).", ""]
    (out_dir / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--users", type=int, default=150)
    ap.add_argument("--only", nargs="*", choices=list(SCENARIOS))
    ap.add_argument("--out", default=str(ROOT / "loadtest/results" / date.today().isoformat()))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = [run_scenario(n, SCENARIOS[n], a.seconds, a.users, out, sys.executable) for n in (a.only or SCENARIOS)]
    summarize(results, out, a.users, a.seconds)


if __name__ == "__main__":
    main()
