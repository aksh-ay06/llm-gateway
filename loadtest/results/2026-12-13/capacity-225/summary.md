# Load test results (2026-12-13)

Locust, 225 users each sending 1 request/s (225 req/s offered), 60 s per scenario, fresh gateway (cold caches) per scenario. Mock upstreams answer in 0.8 s +/- 0.4 s and reject in 20 ms. Gateway, mocks and Locust ran on one machine: Windows-11-10.0.26300-SP0, Intel64 Family 6 Model 142 Stepping 12, GenuineIntel, Python 3.12.16. Steady state excludes the first 5 s of ramp-up. Latency is measured by Locust, end to end.

| Scenario | Req/s | Errors | Cache hit rate | p50 | p95 | p95 cache misses | p95 cache hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 201.7 | 0.00% | 81.6% | 180 ms | 1831 ms | 1506 ms | 1932 ms |

Each scenario's JSON has the full numbers (errors by status, exact vs semantic hits, retries, circuit openings, spend and savings as the gateway logged them).
