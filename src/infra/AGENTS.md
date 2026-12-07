# Infrastructure Agents

## OVERVIEW
This package is currently empty of implementation. It holds only `__init__.py`.
Deployment, rollback, migration, and task-execution modules do not exist here.

## WHERE TO LOOK
| Task | File | Role |
| :--- | :--- | :--- |
| Notifications | `src/services/monitoring/notification_system.py` | `SystemNotifier` for system status and error alerting |
| Resource pooling | `src/core/resource_manager.py` | Model and retriever pools with VRAM pressure eviction |

## CONVENTIONS
- Report errors via `SystemNotifier`.
- Never use bare `except: pass` in recovery logic.

## ANTI-PATTERNS
- Do not document modules that are not in this package.
- Do not add deployment or rollback logic here without a concrete caller.
