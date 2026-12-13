"""Traces (OpenTelemetry) and metrics (Prometheus).

Every request gets a `gateway.request` span, with child spans for the cache lookup and the
upstream call, and `gateway.stream` for the part of a streamed answer after the headers went out.
Attributes follow the OpenTelemetry GenAI conventions where they exist (`gen_ai.*`), and
`gateway.*` for the rest. Spans are exported over OTLP/HTTP when `server.otlp_endpoint` is set.

Metrics are served at /metrics for Prometheus. Gauges (circuit state, budget use, cache size) are
read from the gateway at scrape time, so they are never stale.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SimpleSpanProcessor
from opentelemetry.trace import Span, Status, StatusCode
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from prometheus_client.core import GaugeMetricFamily

if TYPE_CHECKING:  # pragma: no cover
    from .ledger import UsageRecord
    from .router import RouteInfo

log = logging.getLogger("llm_gateway.telemetry")

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120, 300)
CIRCUIT_VALUE = {"closed": 0, "half_open": 1, "open": 2}


class Telemetry:
    def __init__(self, service_name: str, otlp_endpoint: str | None = None, exporter: SpanExporter | None = None):
        self.provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        if otlp_endpoint:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            endpoint = otlp_endpoint.rstrip("/")
            if not endpoint.endswith("/v1/traces"):
                endpoint += "/v1/traces"
            self.provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        if exporter is not None:  # tests
            self.provider.add_span_processor(SimpleSpanProcessor(exporter))
        # A provider of our own, not the global one: two gateways in one process (tests) don't mix.
        self.tracer = self.provider.get_tracer("llm_gateway")

        self.registry = r = CollectorRegistry()
        self.requests = Counter("gateway_requests", "Requests handled", ["app", "model", "status", "cache"], registry=r)
        self.latency = Histogram("gateway_request_duration_seconds", "Time to full response", ["app", "cache", "stream"],
                                 buckets=LATENCY_BUCKETS, registry=r)
        self.ttft = Histogram("gateway_time_to_first_token_seconds", "Streams: time to first content delta", ["app", "model"],
                              buckets=LATENCY_BUCKETS, registry=r)
        self.tokens = Counter("gateway_tokens", "Tokens billed by upstreams", ["app", "model", "type"], registry=r)
        self.cost = Counter("gateway_cost_usd", "Estimated spend in USD", ["app", "model"], registry=r)
        self.saved = Counter("gateway_cache_saved_usd", "Spend avoided by cache hits, in USD", ["app", "cache"], registry=r)
        self.attempts = Counter("gateway_upstream_attempts", "Calls to upstreams", ["upstream", "outcome"], registry=r)
        self.failovers = Counter("gateway_failovers", "Requests answered by an upstream other than the first one tried",
                                 ["app", "upstream"], registry=r)
        self.model_fallbacks = Counter("gateway_model_fallbacks", "Requests answered by a fallback model", ["app", "model"], registry=r)
        self._gateway: Any = None

    def bind_gateway(self, gw: Any) -> None:
        self._gateway = gw
        self.registry.register(_GatewayCollector(gw))

    # --- tracing -------------------------------------------------------------------------------

    @contextmanager
    def span(self, name: str, ctx: Any, parent: Span | None = None) -> Iterator[Span]:
        context = trace.set_span_in_context(parent) if parent is not None else None
        with self.tracer.start_as_current_span(name, context=context, record_exception=False,
                                               set_status_on_exception=False) as span:
            if name == "gateway.request":
                ctx.span = span
                span.set_attribute("gateway.request_id", ctx.request_id)
            yield span

    def start_span(self, name: str, parent: Span | None) -> Span:
        """A span that is not made current: for the part of a stream that runs in a generator."""
        context = trace.set_span_in_context(parent) if parent is not None else None
        return self.tracer.start_span(name, context=context)

    # --- per request ---------------------------------------------------------------------------

    def observe(self, rec: "UsageRecord", route: "RouteInfo | None", span: Span | None) -> None:
        if span is not None and span.is_recording():
            attrs = {
                "gen_ai.system": "anthropic",
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": rec.requested_model,
                "gen_ai.response.model": rec.model or "",
                "gen_ai.usage.input_tokens": rec.input_tokens,
                "gen_ai.usage.output_tokens": rec.output_tokens,
                "gen_ai.usage.cache_read_input_tokens": rec.cache_read_tokens,
                "gen_ai.usage.cache_creation_input_tokens": rec.cache_write_tokens,
                "gateway.app": rec.app,
                "gateway.cache": rec.cache,
                "gateway.stream": rec.stream,
                "gateway.upstream": rec.upstream or "",
                "gateway.attempts": rec.attempts,
                "gateway.failover": rec.failover,
                "gateway.model_fallback": rec.model_fallback,
                "gateway.cost_usd": rec.cost_usd if rec.cost_usd is not None else -1.0,
                "http.response.status_code": rec.status,
            }
            if rec.prompt_version:
                attrs["gateway.prompt_version"] = rec.prompt_version
            if rec.prompt:
                attrs["gateway.prompt"] = rec.prompt
            if rec.similarity is not None:
                attrs["gateway.cache.similarity"] = rec.similarity
            if rec.ttft_ms is not None:
                attrs["gateway.ttft_ms"] = rec.ttft_ms
            span.set_attributes(attrs)
            if route:
                for i, a in enumerate(route.attempts):
                    span.add_event("upstream_attempt_failed", {
                        "gateway.attempt": i + 1, "gateway.upstream": a.upstream, "gen_ai.request.model": a.model,
                        "http.response.status_code": a.status or 0, "error.type": a.kind,
                        "gateway.latency_ms": round(a.latency_ms, 2), "gateway.waited_s": round(a.waited_s, 3)})
            if rec.status >= 400 or rec.error_type:
                span.set_status(Status(StatusCode.ERROR, rec.error_type or str(rec.status)))
                if rec.error_type:
                    span.set_attribute("error.type", rec.error_type)

        model = rec.model or rec.requested_model or "unknown"
        hit = rec.cache in ("exact", "semantic")
        self.requests.labels(rec.app, model, str(rec.status), rec.cache).inc()
        self.latency.labels(rec.app, "hit" if hit else "miss", str(rec.stream).lower()).observe(rec.latency_ms / 1000)
        if rec.ttft_ms is not None:
            self.ttft.labels(rec.app, model).observe(rec.ttft_ms / 1000)
        for kind, n in (("input", rec.input_tokens), ("output", rec.output_tokens),
                        ("cache_read", rec.cache_read_tokens), ("cache_write", rec.cache_write_tokens)):
            if n:
                self.tokens.labels(rec.app, model, kind).inc(n)
        if rec.cost_usd:
            self.cost.labels(rec.app, model).inc(rec.cost_usd)
        if hit and rec.saved_usd:
            self.saved.labels(rec.app, rec.cache).inc(rec.saved_usd)
        if route:
            for a in route.attempts:
                self.attempts.labels(a.upstream, f"error_{a.status or a.kind}").inc()
            if route.upstream:
                self.attempts.labels(route.upstream, "ok").inc()
        if rec.failover and rec.upstream:
            self.failovers.labels(rec.app, rec.upstream).inc()
        if rec.model_fallback:
            self.model_fallbacks.labels(rec.app, model).inc()

    def metrics(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST

    def mount(self, app: Any, gw: Any) -> None:
        from fastapi.responses import Response

        @app.get("/metrics")
        async def metrics() -> Response:
            body, ctype = self.metrics()
            return Response(body, media_type=ctype)

    def shutdown(self) -> None:
        try:
            self.provider.shutdown()
        except Exception:  # pragma: no cover - exporter already gone
            log.debug("tracer shutdown failed", exc_info=True)


class _GatewayCollector:
    """Gauges read at scrape time."""

    def __init__(self, gw: Any):
        self.gw = gw

    def collect(self):
        circuit = GaugeMetricFamily("gateway_circuit_state", "0 closed, 1 half-open, 2 open", labels=["upstream"])
        for name, b in self.gw.router.breakers.items():
            circuit.add_metric([name], CIRCUIT_VALUE[b.state])
        yield circuit
        inflight = GaugeMetricFamily("gateway_upstream_in_flight", "Requests open to each upstream", labels=["upstream"])
        for name, c in self.gw.clients.items():
            n = getattr(c._transport, "in_flight", None)
            if n is not None:
                inflight.add_metric([name], n)
        yield inflight
        used = GaugeMetricFamily("gateway_budget_used", "Today's usage per app (UTC day)", labels=["app", "unit"])
        limit = GaugeMetricFamily("gateway_budget_limit", "Daily budget per app", labels=["app", "unit"])
        for a in self.gw.cfg.apps:
            s = self.gw.budgets.snapshot(a.name)
            used.add_metric([a.name, "tokens"], s["used_tokens"])
            used.add_metric([a.name, "usd"], s["used_usd"])
            if a.daily_token_budget is not None:
                limit.add_metric([a.name, "tokens"], a.daily_token_budget)
            if a.daily_usd_budget is not None:
                limit.add_metric([a.name, "usd"], a.daily_usd_budget)
        yield used
        yield limit
        entries = GaugeMetricFamily("gateway_cache_entries", "Entries in each cache", labels=["cache"])
        entries.add_metric(["exact"], len(self.gw.exact))
        entries.add_metric(["semantic"], len(self.gw.semantic))
        yield entries
