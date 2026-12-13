# Load test results (2026-12-13)

Locust, 150 users each sending 1 request/s (150 req/s offered), 60 s per scenario, fresh gateway (cold caches) per scenario. Mock upstreams answer in 0.8 s +/- 0.4 s and reject in 20 ms. Gateway, mocks and Locust ran on one machine: Windows-11-10.0.26300-SP0, Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, Python 3.12.16. Steady state excludes the first 5 s of ramp-up. Latency is measured by Locust, end to end.

| Scenario | Req/s | Errors | Cache hit rate | p50 | p95 | p95 cache misses | p95 cache hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 146.8 | 0.00% | 80.9% | 42 ms | 1061 ms | 1222 ms | 292 ms |
| flaky-primary | 146.6 | 0.00% | 80.9% | 47 ms | 1063 ms | 1233 ms | 365 ms |
| outage-with-failover | 146.3 | 0.00% | 80.8% | 40 ms | 1081 ms | 1239 ms | 289 ms |
| outage-without-failover | 146.8 | 8.59% | 86.6% | 37 ms | 964 ms | 1243 ms | 267 ms |

## During the outage

| Scenario | Phase | Requests | Errors | p95 | Answered by secondary |
|---|---|---:|---:|---:|---:|
| outage-with-failover | before outage | 1596 | 0.00% | 1150 ms | 0 |
| outage-with-failover | during outage | 2688 | 0.00% | 1084 ms | 483 |
| outage-with-failover | after outage | 3496 | 0.00% | 998 ms | 132 |
| outage-without-failover | before outage | 1606 | 0.00% | 1137 ms | 0 |
| outage-without-failover | during outage | 2739 | 20.30% | 255 ms | 0 |
| outage-without-failover | after outage | 3502 | 3.37% | 977 ms | 0 |

Each scenario's JSON has the full numbers (errors by status, exact vs semantic hits, retries, circuit openings, spend and savings as the gateway logged them).
