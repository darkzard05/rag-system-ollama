# AGENTS.md - src/common

## OVERVIEW
Shared utilities, configuration management, and resilience patterns for the RAG system.

## STRUCTURE
- `config.py`: Loads application settings from `config.yml` and environment variables.
- `exceptions.py`: Custom exception hierarchy (e.g., `PDFProcessingError`, `VectorStoreError`).
- `text_utils.py`: Text processing and specialized tokenization (e.g., `bm25_tokenizer`).
- `utils.py`: General purpose utility functions (hashing, background workers, cache helpers).
- `constants.py`: Global constants.
- `logging_config.py`: Standardized logging configuration.
- `resilience.py`: Resilience patterns for external calls (`CircuitBreaker`).
- `async_worker.py`: Async task executor replacing `nest_asyncio`.
- `ranking.py`: Shared ranking/score helpers — `top_k_indices` (stable top-k) and `safe_score` (the only malformed score/confidence coercion owner).
- `doc_fields.py`: The only owner of dual-format (`Document` attribute vs persisted dict) `page_content`/`metadata` extraction — `doc_page_text` / `get_doc_metadata`. Never hand-roll a `.get("page_content")`/`getattr` pair for a document payload anywhere in `src/`; `ui.components.common` re-exports the owners. Gate: `tests/unit/test_doc_field_extraction_gate.py` (repo-wide scan + rot-checked allowlist for non-document payloads).
- `embedding_cache.py`: The only owner of the embedding cache entry schema — `embedding_cache_key` (`emb:{model}:{xxh64}`, normalizes internally), `normalize_embedding_text`, `embedding_cache_payload`, `CACHE_VERSION`. Never hand-write an `emb:` key f-string elsewhere; gate: `tests/unit/test_embedding_cache_schema_gate.py`.

## WHERE TO LOOK
| Task | File | Notes |
|------|------|-------|
| Add new shared exception | `src/common/exceptions.py` | Inherit from `PDFProcessingError` |
| Add new configuration field | `src/common/config.py` | Load via `config.yml` key or env var |
| Add text processing utility | `src/common/text_utils.py` | Consider tokenization impact |
| Update global constants | `src/common/constants.py` | |
| Modify logging behavior | `src/common/logging_config.py` | |
| Add resilience pattern | `src/common/resilience.py` | |
| Run async background work | `src/common/async_worker.py` | Prefer `AsyncWorker` over raw threads |

## CONVENTIONS
- All custom exceptions must inherit from `PDFProcessingError`.
- Mandatory type annotations for all function signatures.
- Strictly follow `ruff` formatting and linting.

## ANTI-PATTERNS
- No bare `except: pass`.
- No hardcoded configuration; use `config.py` or environment variables.
- No business logic in `src/common/`; keep it for shared utilities only.
