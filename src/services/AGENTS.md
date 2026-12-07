# SERVICES AGENTS

## OVERVIEW
Service layer for monitoring, cache optimization, and query measurement.
There is no `distributed/` package and no cluster management code.

## STRUCTURE
* `monitoring/`: Performance monitoring and system notifications.
* `optimization/`: Cache backends, cache management, and cache metrics.
* `query_measurement.py`: Query timing and response measurement records.

## WHERE TO LOOK
| Task | File | Role |
| :--- | :--- | :--- |
| Performance Monitoring | `src/services/monitoring/performance_monitor.py` | `PerformanceMonitor`, response-time and memory tracking |
| Notifications | `src/services/monitoring/notification_system.py` | `SystemNotifier` status and error alerting |
| Cache Backends | `src/services/optimization/backends.py` | `MemoryCache`, `DiskCache`, `ObjectCache`, `SemanticCache` |
| Cache Management | `src/services/optimization/caching_optimizer.py` | `CacheManager` and `get_cache_manager()` |
| Cache Metrics | `src/services/optimization/_metrics.py` | `CacheStatistics` |
| Query Measurement | `src/services/query_measurement.py` | `QueryMeasurement`, `QueryTiming`, `QueryFlags` |

## CONVENTIONS
* Use `logging` for all service-level events.
* Mandatory type annotations for all public methods.
* Use `threading.RLock` for thread-safe state management within services.

## ANTI-PATTERNS
* No direct UI calls from services.
* No hardcoded thresholds; use `config.yml` or service parameters.
* Avoid long-running synchronous blocks in `async` services.
