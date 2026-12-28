# API Domain

## OVERVIEW
Provides external access to RAG capabilities via a FastAPI server with REST endpoints and SSE streaming (real-time streaming is SSE-only).

## STRUCTURE
- `api_server.py`: Main FastAPI application, REST endpoints, auth bootstrap, PDF library, ownership registry.
- `schemas.py`: Pydantic models for request/response validation.
- `streaming_handler.py`: SSE (Server-Sent Events) management for real-time streaming.
- `routes_session.py`: Read-only session introspection (documents/messages/build-progress) + model catalog; authorizes through `_deps._authorize_read` (never claims ownership).

## ENDPOINTS
| Method | Path | Auth | Description |
|--------|------|------|-------------|
| POST | `/api/v1/login` | – | username/password → `{access_token, token_type, expires_in, session_id}` |
| POST | `/api/v1/logout` | Bearer | Revokes the presented Bearer token; optional body `session_id` |
| GET | `/api/v1/health` | – | Server status |
| POST | `/api/v1/upload` | Bearer | Upload a PDF; persists to the library and binds ownership |
| POST | `/api/v1/query` | Bearer | Non-streaming RAG query |
| POST | `/api/v1/stream_query` | Bearer | SSE RAG streaming; emits `event: error` on processing failure (VectorStoreError et al.) |
| DELETE | `/api/v1/session/{session_id}` | Bearer | Delete session data (owner only) |
| GET | `/api/v1/session/{session_id}/documents` | Bearer | List the session document pool (owner only; `pdf_path` never exposed) |
| GET | `/api/v1/session/{session_id}/messages` | Bearer | Chat history (owner only; scalar-safe projection, no runtime payloads) |
| GET | `/api/v1/session/{session_id}/build-progress` | Bearer | Build progress snapshot (owner only; `build_token` never exposed) |
| GET | `/api/v1/models` | Bearer | Ollama model catalog (any authenticated user, read-only) |
| GET | `/api/v1/admin/stats` | Bearer | System + auth stats (admin role only) |
| GET | `/api/v1/pdf/{hash}` | Bearer | Serve a PDF from the library (owner only) |

## AUTH & OWNERSHIP
- **Bootstrap** (`_bootstrap_credentials`): admin account (username `admin_user`, role `admin`) created at boot. Uses `TEST_ADMIN_PASSWORD` (else a random password is generated and printed to stderr once) and `TEST_API_KEY` (else a random 24h key is generated and printed to stderr once). Credentials go to **stderr**, never the file logger.
- **State persistence**: users/sessions/API keys + a durable **deny-list** (revocation) are persisted to `AUTH_STATE_FILE` (default `.model_cache/auth_state.json`). JWT secret is persisted to `AUTH_SECRET_FILE` (default `.model_cache/.jwt_secret`, `0o600`) when `JWT_SECRET_KEY` is unset. Revocation survives restarts.
- **Ownership policy**: files **fail-closed** (unbound file or foreign uploader → `403` on `/api/v1/pdf/{hash}`); every uploader of identical bytes is granted access because the hash is the content. Sessions are first-wins at upload start: a new session id may be claimed by its first authenticated uploader, but a live session whose binding expired is not claimable and returns `403`.

## PDF LIFECYCLE
- Uploads are persisted content-addressed (`{hash}.pdf`) under `PDF_STORAGE_DIR` = `data/temp/pdf_library` and retained 30 days via the retention sweep (`_sweep_expired_library_files`).
- API uploads set session `pdf_library_path`, so session cleanup does **not** delete library files. UI-session temp files (no `pdf_library_path`) are still deleted on session cleanup and are not API-serveable.

## CONVENTIONS
- Use Pydantic for all request/response validation.
- Use `StreamingResponse` for long-running RAG queries.
- All endpoints except `login`/`health` require authentication via `verify_token` (JWT or API key).
- Read-only session endpoints authorize through `_deps._authorize_read(session_id, user_id, srv)` — the single owner of the validate → reject-foreign → 404-when-missing → authorize preamble (never claims). Pass the handler's `_app_server_module()` result as `srv` so per-module test patching survives. Gate: `tests/unit/test_readonly_auth_owner_gate.py`.
- Route/schema changes regenerate `docs/api/openapi.json` with `python scripts/maintenance/export_openapi.py` in the same commit; `tests/unit/test_openapi_drift_gate.py` byte-compares the committed spec against the live app schema on every unit run.
- Sources lists are filtered through `api._deps._is_source_document` (the only shape owner) on both the `query_rag` and SSE paths — scalars/None/page_content-less entries must never reach the wire as fabricated empty sources; `tests/unit/test_api_doc_to_source_contract.py` pins owner acceptance and both builders (`3b14954` family).

## ANTI-PATTERNS
- Do not put business logic in `api_server.py`; delegate to `core/`.
- Do not bypass `AuthenticationManager` for any endpoint.
- Do not re-derive the read-only authorization preamble (or call `_reject_foreign_session_owner` directly) in a route module; every copy drifts from the 403-before-404 oracle rule and the no-claim rule.
- Do not hand-roll document field extraction (`_doc_to_source` delegates to `common.doc_fields.doc_page_text`/`get_doc_metadata`); a second copy of the `.get`/`getattr` dual-format dance drifts from the owner — `tests/unit/test_doc_field_extraction_gate.py` rejects it repo-wide.
- Avoid long-running synchronous tasks in FastAPI endpoints; use `async` and `StreamingResponse`.
