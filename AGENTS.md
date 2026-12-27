# PROJECT KNOWLEDGE BASE

**Generated:** 2026-12-07
**Branch:** main

## OVERVIEW
GraphRAG-Ollama is a high-performance, local Retrieval-Augmented Generation (RAG) solution using LangGraph for orchestration, Ollama for local LLMs, and Streamlit for the UI. It features header-aware semantic chunking and a specialized coordinate cache for efficient PDF highlighting.

## STRUCTURE
```
rag-system-ollama/
├── src/
│   ├── core/       # 🧠 RAG Engine, Semantic Chunker, Graph Builder, Session
│   │   ├── graph/  # LangGraph split nodes (_retrieval/_grade_verify/_generate/_partial_citations)
│   │   └── build_state.py  # BuildState SSoT for doc analysis panel
│   ├── ui/         # 🎨 Streamlit UI (components/, styles/) & Bridge
│   │   └── components/doc_analysis/  # Doc analysis panel (panel/viewmodel/actions)
│   ├── api/        # 🌐 API Server & SSE Streaming
│   ├── common/     # ⚙️ Shared Utilities & Config
│   ├── cache/      # 💾 Vector & Coordinate Caching
│   ├── infra/      # 🛠️ System Notifier
│   ├── security/   # 🛡️ Auth & Cache Security
│   └── services/   # 📊 Monitoring & Optimization
├── tests/          # ✅ Unit, Integration, Security & E2E Tests
├── scripts/          # 🧪 Benchmarks, Evaluation & Maintenance
└── config.yml      # 📝 Centralized System Configuration
```

## WHERE TO LOOK
| Task | Location | Notes |
|------|----------|-------|
| RAG Pipeline | `src/core/rag_core.py` | `RAGSystem` orchestration flow |
| Semantic Chunking | `src/core/chunking.py` | `split_documents()` orchestration entry |
| Pure Splitter | `src/core/semantic_chunker.py` | `EmbeddingBasedSemanticChunker` (header-aware) |
| Graph Workflow | `src/core/graph/graph_builder.py` | LangGraph nodes + `build_graph()` (split: `_retrieval/_grade_verify/_generate/_partial_citations`) |
| Build State | `src/core/build_state.py` | `BuildState` SSoT for document analysis panel |
| Partial Citations | `src/core/graph/_partial_citations.py` | `PartialCitationScanner` for mid-stream `citations_add` |
| Session State | `src/core/session/manager.py` | `SessionManager` (SSoT, thread-safe) |
| UI Bridge | `src/ui/bridge.py` | Syncs `SessionManager` ↔ `st.session_state` |
| UI Layout | `src/ui/ui.py` | Main Streamlit page structure |
| API Server | `src/api/api_server.py` | FastAPI/SSE implementation |
| System Config | `config.yml` | Model names, prompts, chunk sizes |
| Coordinate Cache | `src/cache/coord_cache.py` | PDF highlight coordinate management |

## CODE MAP
| Symbol | Type | Location | Role |
|--------|------|----------|------|
| `RAGSystem` | Class | `src/core/rag_core.py` | Main RAG orchestrator |
| `PipelineBuilder` | Class | `src/core/pipeline_builder.py` | Pipeline build/caching service |
| `EmbeddingBasedSemanticChunker` | Class | `src/core/semantic_chunker.py` | Header-aware document splitter |
| `split_documents` | Function | `src/core/chunking.py` | Chunking orchestration entry |
| `build_graph` | Function | `src/core/graph/graph_builder.py` | LangGraph state graph construction |
| `CoordCacheManager` | Class | `src/cache/coord_cache.py` | Manages PDF coordinate caching + `annotation_memo` TTL table |
| `BuildState` | Dataclass | `src/core/build_state.py` | Document analysis panel SSoT (`apply_event`, `initial_build_state`) |
| `PartialCitationScanner` | Class | `src/core/graph/_partial_citations.py` | Mid-stream citation detection for `citations_add` |
| `SessionManager` | Class | `src/core/session/manager.py` | Thread-safe state management with build-state SSoT, doc-pool copy isolation, tombstone deletes (import: `from core.session import SessionManager`) |
| `UIBridge` | Class | `src/ui/bridge.py` | Syncs `SessionManager` ↔ Streamlit state |
| `ResourceManager` | Class | `src/core/resource_manager.py` | LRU model/retriever pools with VRAM pressure eviction |
| `ModelManager` | Class | `src/core/model_loader.py` | LLM/embedding/flashrank facade |
| `bind_inference` / `generation_options` | Function | `src/core/_loaders.py` | Only supported way to bind ChatOllama inference options (always injects `num_ctx`; re-exported via `core.model_loader`; gate: `tests/unit/test_llm_options_gate.py`) |

## CONVENTIONS
- **Python 3.11+**: Use `X | Y` for unions. (3.11 is required by the pillow 13 / filelock 4.2 security floors; ruff `target-version` and mypy `python_version` in `pyproject.toml` target py311/3.11.)
- **Formatting**: Strictly `ruff` (Double quotes, 88 chars).
- **Typing**: Mandatory type annotations for all signatures (`mypy`).
- **Imports**: Sorted via `ruff`. Lazy imports for heavy modules (`torch`, `fitz`).
- **Commits**: Commit messages must always be in English.

## ANTI-PATTERNS (THIS PROJECT)
- **No Bare Excepts**: Never use `except: pass`. Use specific exceptions from `src/common/exceptions.py`.
- **No Hardcoded Secrets**: All credentials must be in `.env` or `config.yml`.
- **No UI Logic in Core**: Keep `src/ui/` separate from business logic in `src/core/`.
- **No stray CJK/kana/Cyrillic in Korean text**: Comments, docstrings, and messages are Korean/English only. Japanese/Chinese characters that slip into Korean prose mid-word are generation artifacts, not content — 15 such sites shipped before being fixed (`4d569ad`). The text-hygiene gate `tests/unit/test_text_hygiene_gate.py` scans every tracked text file and rejects them; see that module for the exact rejected character classes and the pinned allowlist.

## CHAT AUTO-SCROLL INVARIANTS (src/ui)
- **Single writer**: only the `ui.py` smart scroller may write `scrollTop` on the chat
  scroller. `chat_autoscroll.py` is an observe-only probe — it plants
  `#chat-autoscroll-sentinel` and holds an `IntersectionObserver` for bottom
  proximity, and must never scroll. A second writer races the latch and dies
  mid-stream.
- **`overflow-anchor: none` is mandatory** on the single-scroller rule
  (`main.css`). Chromium scroll anchoring otherwise keeps its anchor node
  visually stable during streaming, adjusts `scrollTop` itself, and cancels the
  auto-follow yank. The scroll event then dispatches late against a grown
  `scrollHeight`, so the self-heal reads a phantom distance as user intent and
  latches auto-follow off. Symptom: streaming silently stops following the
  bottom with no error. Do not add `!important` to it — the `!important` budget
  in `tests/unit/test_task5_hygiene.py` is a hard gate.
- **Latch truth comes from input events, and `scroll` is only a heuristic**:
  `userScrolledUp` is set by `wheel` and cleared by wheel-down-near-bottom. The
  `scroll` listener self-heals missed cases; it declares `yankTarget` so its own
  programmatic scrolls are not mistaken for user intent.
- **Scroller resolution**: anchor on `[data-testid="stChatInput"]`'s column
  `stVerticalBlock`. With a PDF loaded the main block holds 5 `stColumn` nodes,
  so `:last-child` lands on a gutter sliver whose `scrollHeight === clientHeight`
  and every scroll is a no-op.
- **Testing**: `tests/unit/test_autoscroll_tether_gate.py` runs the formal
  verifier's layers (source tether, bounded interleaving model, fault
  injection) against the live `ui.py` / `main.css` / `chat_autoscroll.py` on
  every unit run, so a scroll-write outside the owner, a dropped
  `overflow-anchor: none` on the single-scroller rule, or a stale dedupe
  baseline fails CI — not just a manual verifier run. Assert browser scroll
  behavior only after forcing real overflow (`scrollHeight > clientHeight`).
  If the column does not scroll, wheel events are no-ops and the assertions
  pass vacuously.

## UNIQUE STYLES
- **Reference-based Metadata Offloading**: Coordinates are stored in a separate cache to keep FAISS indices lean.
- **Header-Aware Chunking**: Chunks are grouped by Markdown headers to preserve structural context.

## COMMANDS
```bash
# Run Application
streamlit run src/main.py

# Quality Assurance
ruff check .
ruff format .
mypy src
pytest tests/unit
python -m pytest tests/integration/test_pipeline_build_once.py
# Live E2E (real PDF + Ollama; not pytest-collected):
#   python scripts/verification/verify_full_pipeline.py
# Stream tail / citation gates:
#   python scripts/measure_tail.py && python scripts/verify_citation_tail.py && python scripts/gate_tail.py
# Key-docs drift check / unified sync (readme.md + scripts/README.md + docs/README.md):
#   python scripts/maintenance/update_docs.py --check   # nightly docs-drift gate command
#   python scripts/maintenance/update_docs.py --write   # converge after adding/renaming scripts or docs

# CI also enforces (see .github/workflows/ci.yml)
bandit -r src/ -ll
pytest --cov=src tests/unit
# Nightly only (non-gating, see .github/workflows/ci-extended.yml):
#   python scripts/maintenance/ci_parity.py --only nightly
#   (docs-drift, pip-audit, verify-requirements)

# Push (pre-push hook ci-parity runs automatically; --no-verify 금지)
git push origin main
```

### Background server startup
Never gate a background server on a fixed `Start-Sleep` / `sleep`. Poll the
health endpoint at 1s intervals, max 10 attempts, and fail loudly on the last
attempt. A fixed sleep either wastes time on a fast boot or races a slow one.

```powershell
# PowerShell (this shell)
Start-Process -FilePath "python" `
  -ArgumentList "-m","streamlit","run","src/main.py","--server.port","8501","--server.headless","true" `
  -RedirectStandardOutput "$env:TEMP\app8501.log" `
  -RedirectStandardError  "$env:TEMP\app8501.err" `
  -WindowStyle Hidden

$ok = $false
foreach ($i in 1..10) {
    Start-Sleep -Seconds 1
    try {
        if ((Invoke-WebRequest "http://127.0.0.1:8501/_stcore/health" -TimeoutSec 5 -UseBasicParsing).Content -eq "ok") {
            Write-Output "ready after ${i}s"; $ok = $true; break
        }
    } catch { }
}
if (-not $ok) { Write-Error "server not healthy after 10 attempts"; exit 1 }
```

```bash
# bash equivalent
for i in $(seq 1 10); do
    sleep 1
    if [ "$(curl -fsS http://127.0.0.1:8501/_stcore/health)" = "ok" ]; then
        echo "ready after ${i}s"; break
    fi
    [ "$i" -eq 10 ] && { echo "server not healthy after 10 attempts" >&2; exit 1; }
done
```

## NOTES
- The system is optimized for local execution via Ollama.
- Pull the configured models before running: `qwen3:4b-instruct-2507-q4_K_M` (LLM, set in `config.yml`) and `nomic-embed-text-v2-moe` (default embedding, code default in `src/common/config.py`).
- Unit coverage is reported by the test gate but does not block merges (no coverage floor); docs-drift, pip-audit, and verify-requirements run nightly as non-gating checks. `scripts/maintenance/verify_integrity.py` runs a full style/typing/RAG-logic check.

## RULES / ENFORCEMENT
| Rule | Why | Enforcement | Evidence / Notes |
|------|-----|-------------|------------------|
| Korean/English text never carries stray CJK/kana/Cyrillic; tracked text is UTF-8 without BOM; text-mode `open()` passes `encoding=` | AI-assisted Korean comments repeatedly slipped Japanese/Chinese characters mid-word (15 sites fixed in `4d569ad`), PowerShell `>` wrote UTF-16 `docs/api/openapi.json` (`54a0ac0`, `620040b`), and 3 `open()` calls lacked `encoding=` | `tests/unit/test_text_hygiene_gate.py` scans every tracked UTF-8 text file (minus `reports/`, `tests/data/`, binaries, non-UTF-8) for CJK ideographs / kana / Cyrillic (pinning the 3 intentional foreign-script files by exact character-set snapshot), rejects non-UTF-8 or BOM-prefixed tracked text files, and checks that text-mode `open()` calls in `src/`/`scripts/` pass explicit `encoding=`; runs in the pre-push `tests` group and CI | Proven: catches the 13 pre-fix fragments from `4d569ad`, real UTF-16 `54a0ac0^:docs/api/openapi.json`, and real pre-fix `9927dca:src/cache/vector_cache.py` unencoded `open()` calls (`753d4f0`). |
| Coord cache reads must apply TTL through one shared check | Batch/sync/async/memo read paths drifted and served expired coords | TTL lives in the shared `_COORD_SELECT_SQL` / `_COORD_BATCH_SELECT_SQL` / `_MEMO_SELECT_SQL` (with `_ttl_cutoff()`); `tests/unit/test_coord_ttl_gate.py` rejects any payload-serving SELECT that omits the predicate | Repeated fixes: `f692938`, `b6e4f08`, `1f79ef7`, `2b64bf2` (RT-R1-001/ADV-R2-004 class). |
| Coord-cache writes carry the write-generation guard through one serialized owner | Sync/async save paths each copied the generation recheck and sync lock sequence, so a clear could be undone by a late save resurrecting deleted rows | `CoordCacheManager._sync_guarded_insert` is the only sync lock/recheck/insert/commit owner; `_bump_write_generation_locked`/`_reset_write_generations` are the only generation mutators; every INSERT OR REPLACE path calls `_generation_stale`; `tests/unit/test_coord_write_generation_gate.py` rejects direct sync SQL/lock duplication, inline snapshot comparisons, and unguarded inserts and pins stale memo/coord saves | Repeated fixes: `bdba848`, `74bafdf`, `b13e57e`, `d4d14c7`, `6fe0cdf`, `e628dfd`, `10ccb22`. |
| Engine cache writes must bind to the build that produced the engine | Reading session `file_hash` at cache-write time allowed late builds to bind to newer uploads | `EngineCacheManager.set_engine(session_id, engine, file_hash)` requires non-empty `file_hash`; `tests/unit/test_engine_cache_gate.py` rejects session-derived hashes at call sites | Repeated fixes: `1ff4700`, `a370d44`, `a0ee09e`, `0db2ddb` (ADV-R4-002 class). |
| Build terminal state is sticky; stale workers must not overwrite outcomes | Late async finalize/rollback/progress overwrote newer build state, and late finalizes resurrected cleared slots | Build state lifecycle is split: `core/build_state.py` owns `initial_build_state()`/`apply_event()` (the BuildState dataclass and pure transition), while `SessionManager.update_build_state()`/`finalize_build_state()` in `core/session/manager.py` are the only writers that mutate stored `phase`/`finished_at`; `finalize_build_state()` keeps sticky-terminal + empty-slot + per-build-token guards, `update_build_state()` rejects a foreign `build_token` pre-apply (production caller in `main.py` passes it) and ignores every non-terminal event without a token (only `CANCELLED` sets the user-facing `rebuild_cancelled` flag; terminal states require `finalize_build_state()`), and the generic `SessionManager.set(build_state=...)` path rejects terminal current/v, foreign token, identity mismatch and monotonicity regression and blocks resurrection of a cleared build token; both resets bump the session generation the model-swap worker checks; `tests/unit/test_build_state_stickiness_gate.py`, `tests/unit/test_build_state_set_guards.py`, `tests/unit/test_worker_build_identity_regressions.py` and `tests/unit/test_build_state.py::test_update_build_state_ignores_tokenless_non_terminal_event` pin every path and reject the 599e6d3/5a84d45/1b3a078/d2e92f3 shapes | RT-R2-001; `c1dfa65`, `fcfe7e8`, `7f8f986`, `599e6d3`, `14effe8`, `5a84d45`, `1b3a078`, `d2e92f3`, `654f505`, `5bb7cda`. |
| Session authorization is read-only; claiming is a separate explicit step | A combined check-and-claim helper reserved the id when a handler authorized before validating the request | `_authorize_session()` never mutates `_session_owners`; `_deps._bind_session_owner()` is the only claim; `tests/unit/test_session_owner_gate.py` rejects any other function that assigns/updates the registry, not just a helper name | Repeated fixes: `e2ce863`, `b538621`, `3bbe9f0`/`4d10aa2`, `012f644`. |
| Session id identity is canonicalized in one helper and the context reads/writes one canonical value | Inline `isinstance(sid, str)`/`str(sid)` coercions and raw `_session_id_var.set` calls kept reappearing across new read/lock/registry paths, splitting state from the same logical id used as a string later | `SessionManager._canonical_sid` is the only identity coercion; `_remember_context_sid` is the only `_session_id_var` writer and calls `_canonical_sid`; functions taking `sid`/`session_id` that touch a session registry must call `_canonical_sid`/`_resolve_sid` first; `tests/unit/test_session_canonicalization_gate.py` rejects each pre-fix shape and pins non-string/falsy id behavior | Repeated fixes: `ecb660f`, `bfb9cc9`, `b3f50f7`, `601f7d1`; single-writer context ownership and canonicalization gate. |
| Model-JSON repair uses one helper at every LLM boundary | The strict-parse-then-repair block was copy-pasted and drifted between nodes | `core.graph._graph_core.loads_with_repair()`; `tests/unit/test_json_repair_gate.py` rejects direct `_repair_json` calls or re-implemented repair outside `_graph_core` | Repeated fixes: `a24e0b8`, `4f7b935`, `df028a8`, `5afb53d`, `569dc7a`. |
| JSON string-escape decoding has one owner | The broken-JSON recovery path and the streaming `final_answer` scanner each hand-copied the escape table and surrogate-pair logic; the streaming copy missed `b`/`f`/`r` and split surrogate pairs (`fd12108`, `78c4507`, `67b50f3`) | `common.json_escapes` owns `JSON_ESCAPE_DECODE` / `decode_json_escape` / `combine_surrogate_pair`; `common/final_answer.py` and `core/graph/_graph_core.py` delegate to it; `tests/unit/test_json_escape_owner_gate.py` rejects local escape maps or surrogate arithmetic outside the owner and pins parity with `json.loads` | Repeated fixes: `fd12108`, `78c4507`, `67b50f3`; single-sourced in this change; gate proven on both `67b50f3^` sources. |
| The citations-array key is located by one shared locator | The streaming scanner and broken-JSON recovery were hardened separately; recovery still took the first match and recovered fake citations from nested or answer-echoed keys | `core.graph._citation_keys` owns `CITATIONS_KEY` / `CitationsArrayKeyLocator` / `find_citations_array_key`; both paths call it; `tests/unit/test_citation_key_gate.py` rejects local key constants/searches and pins both decoys | Scanner: `3e7b6da`, `29c88c3`. Recovery: `9b3c31f`, `df028a8`. |
| Prewarm callback/future lifecycle is single-owned and guard-complete | Prewarm coordinates repeatedly leaked across turn, reset, session, and document-hash boundaries | `ui/components/reference_plan.py` owns prewarm registries; `tests/unit/test_prewarm_lifecycle_gate.py` rejects external registry mutation, missing turn/reset/plan-hash guards, and completion-time file_hash reads | Repeated fixes: `eecde3e`, `4dd520b`, `eaa4463`, `51da415`, `985fdb6`, `608b05c`, `7ff799c`, `2a1ce27`, `2335338`, `d40c0de`, `f152c2c`. |
| No silent exception swallowing (`except X: pass`, `except X: continue`, bare `except:`) | Silent failure hides corruption/security issues; an error path that does nothing is invisible in production | Ruff `E722` (bare except), `S110` (try-except-pass), `S112` (try-except-continue) in `pyproject.toml`; swallowed exceptions are logged, narrowed, or re-raised; use specific exceptions from `src/common/exceptions.py`. Explicit `contextlib.suppress(NarrowError)` is allowed; prefer narrow types. Same command (`ruff check .`) runs locally and in CI (`scripts/maintenance/ci_parity.py`); `tests/unit/test_lint_hygiene_gate.py` pins the ruff codes and proves `ruff check` rejects reconstructed past mistakes | Rule + `4b2c288`; 16 `except X: pass` sites converted; proven: pre-fix `src/common/pdf_utils.py` from git HEAD trips `S110`. Anti-pattern listed in root + `src/core`/`src/common`/`src/infra` `AGENTS.md`. |
| No dead lint suppression (`# noqa` for unused/not-enabled rules, `# type: ignore` that suppresses nothing) | Suppressions that suppress nothing hide real lint/type errors and rot when rule selection changes | Ruff `RUF100` (unused `noqa`); mypy `warn_unused_ignores = true`. Any remaining exception must name the offending line, the rule, and a reason. NOTE: apply `ruff check --fix` with full project rule selection, never `--select RUF100` (would strip noqa codes for inactive rules). Same command (`ruff check .` / `mypy src`) runs locally and in CI; `tests/unit/test_lint_hygiene_gate.py` pins the config | Repeated: `2831b6c`; ~95 dead directives removed; proven: `src/core/pipeline_builder.py` from `2831b6c~1` trips `RUF100`; `mypy --warn-unused-ignores` flags unused ignore. |
| Cache/pool/singleton keys are derived from the full identity, in one place | Keys built from a bare `file_hash`, a mutable session re-read, or a missing embedder identity served another build's/model's entry | `ResourceCoordinator.retriever_pool_key(file_hash, embedder_key)` + `_embedder_identity` (prepare and build share it); query-cache paths read `_config_file_hash(config)` before the session hash; embedder wrappers delegate `model`/`model_name`; the fallback reranker singleton rechecks embedder identity; `tests/unit/test_cache_identity_gate.py` rejects bare-file_hash pool access, surfaced calls without `embedder_key`, and session-first cache namespaces | Repeated fixes: `44605ab` (pool), `5f456e2` (query cache), `751bad9` (embedder wrapper), `f0aae60` (fallback singleton), `d80c5dd` (reference rows). |
| Every pipeline phase boundary checkpoints cancellation before committing | A cancel landing during an unchecked phase (cache load, chunking, graph compile inside register) still committed the engine and reported success | `_build_impl` calls `_check()` after the cache load, after chunking/indexing, and after register before the cache save; both `_register_and_finalize` call sites thread `check_cancelled`/`cancel`, which rechecks after the register+`build_graph` gather and before `set_engine`; `tests/unit/test_pipeline_cancel_gate.py` pins each checkpoint position | Repeated fixes: `00af3b5` (before chunking), `d7e9fd6` (cache load), `9f80bcb` (during register compile). |
| Stored/shared state leaves or enters its owner only as a copy | Returning live session state, accepting uncopied caller containers on write, or tagging pool-shared Documents/cached vectors let callers rewrite stored state outside the lock | `SessionManager.get` copies via `_copy_value`; `get_messages`/`get_doc_pool` copy per dict; build-state accessors return `copy.copy(...)`; `set`/`add_doc_to_pool` copy via `_copy_value_for_write`; `add_message` copies plain `list`/`dict` kwargs; `AuthenticationManager.get_session` returns `copy.copy(session)`; rerankers `_copy_document` before tagging and copy cached embedding vectors on read/write; `tests/unit/test_copy_isolation_gate.py` pins every boundary | Repeated fixes: `966b4c2`, `a38063b`, `f0aae60`, `4aeda7b`, `8746202`, `568f8c5`, `5b9e9f1`, `cd9b669`, `49eec61`; widened in `49b10e3` and proven against `5b9e9f1^`, `568f8c5^`, `cd9b669^`, and `49eec61^`. |
| Page numbers are parsed by one shared strict parser | The same strict page parse was hand-copied in UI, highlight, and memo-cache modules and drifted — the UI copy accepted unbounded raw ints and float-routed strings while sibling copies capped them, so fixes landed in one copy at a time | `common.utils.strict_page_int` is the only page parser; `ui.components.common.coerce_page` and `cache.coord_cache._memo_page_int` are thin wrappers (memo uses `allow_nonpositive=True` for legacy 0-based pages, compared for equality then dropped); `tests/unit/test_page_coercion_gate.py` rejects any local page-digit regex or non-thin page-parse function outside the owner | `c83f62e` single-sourced ui only; `3033dca` fixed the decimal-string form in that copy alone; copies removed in `d093aa2`. |
| `citations_add` batches are normalized at the producer and on the wire | Malformed-field rounds hardened only the UI merge while the API wire forwarded raw producer fields (`base_index`, `arr_len`, `items`) to SSE clients, re-deriving "malformed" at every boundary; the UI merge and wire normalizer then kept mirrored parsing copies that drifted | `common.citations_add.parse_citations_add_batch` is the only malformed-field decision and integral-float parser; `normalize_citations_add` and UI `merge_citations_add` both call it; `_dispatch_citation_add` and `chunk_to_stream_events` normalize before emitting/forwarding; `tests/unit/test_citations_add_gate.py` rejects an unnormalized construction site and `tests/unit/test_citations_add_decision_gate.py` rejects re-derived field parsing and pins raw/normalized merge agreement | Repeated fixes: `c122e67`, `12c0d43`, `4c16308`, `4a9a9cb`-era stream rounds, `b5204f3`, `cf770d9`, `2dab8d8`, `589890d`, `02de40b`, `6bf9917`, `0ee29b1`, `41884bb`, `8eabe29`; single-sourced in `f4f5f22` and shared parser round. |
| Token-cache writes recheck capture generation and binding, not identity alone | A capture that went stale mid-encode stored under a same-object rebind because the write path checked tokenizer identity only; different-object swap tests cannot catch this, and the fix shipped untested | `_embedding_token_counts` writes only when `cacheable and bound` and, under the lock, both `_token_count_cache_tokenizer is tokenizer` and `_token_capture_generation == generation` hold; generation is stamped in `_fresh_tokenizer_capture` before the factory runs; `tests/unit/test_token_cache_stale_write_gate.py` pins the same-object rebind behavior and rejects dropping any guard (proven: fails on pre-`b666206` code) | Repeated fixes: `5e081a7` (capture-start stamp), `b666206` (generation recheck), `71a0f87`; gated in `998af1a`. |
| Top-k selection is stable on score ties | `np.argsort(scores)[::-1]` reverses equal-score indices, so head candidates fall out of top-k; the BM25 backend and semantic reranker each shipped it and each was fixed at its own site | `common.ranking.top_k_indices(scores, k)` is the only top-k path (negated scores + `kind="stable"`); `tests/unit/test_ranking_tie_order_gate.py` rejects any direct `argsort` call in `src/` outside that helper and pins tie order | Repeated fixes: `997ef44` (BM25), `52ea4bb` (reranker); single-sourced in `9542221`. |
| A release removes exactly the reservation the handler observed | Logout/delete read an owner entry, acted outside the lock, then popped the id unconditionally; a same-user rebind refreshed the tuple and the pop removed the newer reservation | `_deps._release_session_owner(session_id, snapshot)` is the only compare-and-pop path; handlers read via `_session_owner_entry`; `tests/unit/test_owner_release_gate.py` rejects direct `_session_owners` mutation outside `_deps.py` and pins the snapshot call sites | Repeated fixes: `74c4fde`, `49361ac`, `b4e59df`, `ebb8c91`, `524be86`; single-sourced in `211daae`. |
| Durable identities never come from `id()` | CPython recycles an address after the object dies, so a new embedder could inherit a dead one's pool/cache namespace; three fixes chased it | `common.identity.stable_instance_identity(obj)` (monotonic token + weakref check) is the only nameless identity source; `tests/unit/test_instance_identity_gate.py` rejects `id()`-formatted f-strings, `id()` used as dict keys, and `id()` nested in collection literals (composite registry keys) in `src/`, and pins production call sites | Repeated fixes: `e76571d`, `8adf53d`, `0b70191`; single-sourced in `cf43808`; gate widened to dict keys in `ac0d152`/`f028f06`/`7c38ac7`, and to tuple-element keys in `41efa65` after the `5f79319`/`5909fb7` regression re-added `id(fut)`. |
| Auth expiries are finite through one check | Inline `isinstance`/`math.isfinite` checks drifted across API-key, JWT, token, and persisted-state expiry boundaries; NaN/Infinity never expired and huge ints raised | `security.auth_system._is_finite_number` is the only finiteness check (positive variant for `expires_in`); `tests/unit/test_auth_finite_expiry_gate.py` rejects inline `math.isfinite` in the module and pins every expiry boundary | Repeated fixes: `a026c35`, `2eae3d9`, `4b92bd1`, `61c2075`; single-sourced in `2aa7972`. |
| SSE wire payloads are sanitized at the encoder choke point | Per-branch wire guards drifted eight times — each round guarded the event field that crashed orjson last while `format_sse_event` still dumped raw payloads and the serializability probe was copied per module | `api.sse_helpers.json_sanitize`/`json_safe_value` own the orjson contract; `format_sse_event` sanitizes every payload before encoding (cycle-safe, list slots preserved); `_doc_to_source` reuses the probe; `tests/unit/test_sse_wire_gate.py` fails any other `orjson.dumps` under `src/api` and pins circular/shared/list-slot shapes | Repeated fixes: `642ac64`, `75e69e4`, `8c7cc0b`, `d21ca86`, `8d501fb`, `eb9ce91`, `825eef1`, `f27cd1c`; single-sourced in `2074d87`. |
| Auth identifiers and credentials are string-checked through one helper | Non-string guards were added boundary by boundary, each fixing the site that raised TypeError last (unhashable dict keys, `.encode()` on passwords) while sibling boundaries stayed unguarded and raised on the same inputs | `security.auth_system._is_str` is the only `isinstance(..., str)` check in the module; `tests/unit/test_auth_str_guard_gate.py` rejects inline string checks, pins every public boundary to the helper, and behavior-pins non-string rejection at each boundary | Repeated fixes: `b9bd700`, `7e51af0`, `ca52b2e`, `0ad9078`, `0d39f3a`, `68aa6c3`; single-sourced in `96a2250`. |
| Query/stream session preparation is one shared helper | The validate/mismatch/pin/length/read-only-authorize/document-check/claim/init sequence was copy-pasted into `query_rag` and `stream_query_rag`, so the no-oracle ordering and claim-after-valid rules had to land twice | `api.routes_chat._prepare_query_session` is the only path for both handlers; `tests/unit/test_query_session_prep_gate.py` fails sequence calls inside the handlers (`delete_session` intentionally out of scope: read-only authorize + snapshot release) | Handler copies carried "same as query_rag" comments; owner-ordering rule in the session-authorization row above; single-sourced in `5d2cd70`. |
| Reference-region open/continue/close transitions have one state owner | Sharing only the title predicate left `_postprocess_metadata` synchronizing `ref_start_idx`, previous-section state, and separate open/close rules; Bibliography and body-heading fixes kept undoing each other | `core.reference_region.ReferenceRegion` owns the transitions and delegates exact-title decisions to `common.constants.is_reference_section`; `tests/unit/test_reference_region_gate.py` pins TOC/Korean/numbered-title/body-heading/metadata sequences and rejects inline state in the metadata loop | Repeated fixes: `52985ec`, `afa9949`, `c5ad0ce`, `d60c392`, `1cbcd54`, `5052336`; new behavior checks were run against the real pre-fix sources and failed on `d60c392^`, `1cbcd54^`, `5052336^`, and `c5ad0ce^`. |
| Greeting-only intent is decided by one pure classifier | Inline substring, stem-ending, query-length, and remainder checks were patched independently; word-internal matches and greeting-plus-content queries were repeatedly routed to general chat while long pure greetings went to RAG | `common.query_signals.is_greeting_only` is the only classifier and `preprocess` must delegate to it; `tests/unit/test_greeting_signal_gate.py` pins Korean/Latin boundaries, fillers, long greetings, and content-bearing queries and rejects inline regex/state in `preprocess` | Repeated fixes: `65a415c`, `d6a5352`, `0743f8f`, `47e0048`, `b7d9930`; all 8 new behavior checks were run against the real pre-fix sources and failed on each corresponding parent revision. |
| Evaluation and repro classifiers delegate to the production signal owners | `eval_quality.py` kept the pre-`65a415c` greeting substring/length copy while `repro_reference_citations.py` kept a substring reference regex, so offline reports disagreed with the fixed runtime | `eval_quality._is_general_intent` wraps `is_greeting_only`; `repro_reference_citations.is_reference_like` wraps `is_reference_section`; `tests/unit/test_evaluation_classifier_parity.py` pins parity and rejects reintroduced local decisions | Before the fix, the new module failed 9 checks on the actual copied implementations (`which?`, `누구나`, `hi CM3?`, long greetings, `Reference Frame Transformation`, `참고문헌`, and both non-thin wrappers). |
| PDF component imports and cache eviction stay behind the script-thread lifecycle owner | Background pre-import cached an unregistered module, and later direct render imports bypassed the warmup's registry healing; retry/latch/context/in-flight fixes otherwise had to be rediscovered at each call site | `_warm_pdf_viewer_component` owns registration and eviction; `_load_pdf_viewer_component` is the only render accessor and fails closed before a render-side import unless the registry confirms registration; `tests/unit/test_pdf_viewer_component_gate.py` rejects other import/delete owners and background pre-import, while `test_viewer_warmup.py` pins the real accessor, no-context/exhausted-retry refusal, and retry/registry/context/race behavior | Repeated fixes: `65a0410`, `441a99e`, `edb0d15`, `62c5725`, `cf98977`, `971f5ba`, `e53ad93`, `d9940b3`; the new gate failed on the actual direct render before the change and on real `65a0410^` background import and `441a99e` direct-render sources. |
| Git push must never bypass pre-push hooks | `--no-verify` skips ci-parity (ruff, mypy, bandit, integration, unit tests), allowing broken code or accidentally tracked files to reach `origin` | Use `git push origin main` without `--no-verify`; the pre-push hook runs ci-parity before accepting the push. Prior `--no-verify` pushes (`d5864cf`, `62393c0`) bypassed a pre-existing unit test failure; this rule prevents recurrence. | Korean: 푸시 시 `--no-verify` 사용 금지. 프리 푸시 훅(ci-parity)이 반드시 실행되어야 함. |
| The tracked tree never contains tool/agent state, secrets, or scratch dumps | Agent sessions repeatedly committed `.opencode/`, `.agents/`, `.superpowers/`, notepads, and report dumps (cleanups `79debc0`, `d5864cf`, `62393c0`); the last two reached origin on `--no-verify` pushes, and `ci.yml`'s paths filter skips dotfile-only pushes entirely | `scripts/maintenance/check_tracked_files.py` is the single denylist (tool/agent-state dirs at any depth, runtime-data dirs top-level only, secrets/notepads at any depth, case-insensitive matching, path patterns, reasoned `ALLOWED_PATHS` exceptions) and also rejects `.gitignore` `!` negations that re-include denied state, with glob candidates expanding `[...]` classes so a class cannot hide a literal; approved exceptions go in `ALLOWED_PATHS` with a reason, never in a negation; it runs as ci_parity group `hygiene` in the pre-push hook AND in the always-on `.github/workflows/hygiene.yml` (no paths filter); `tests/unit/test_tracked_files_gate.py` re-flags every path from the three cleanups and pins the wiring | Proven: the checker fails on `79debc0^` (56 paths), `d5864cf^` (5), `62393c0^` (2, incl. the `!.opencode/lsp.json` negation vector); the current tree passes. |
| ChatOllama `options` dicts are assembled by one owner | ChatOllama sends only the bound `options` dict (instance fields are not merged), so each hand-rolled dict that dropped `num_ctx` tore down the prewarmed runner and paid a default-context reload — the omission shipped three times (warmup `54db889`, grade `edced0c`, condense `40d418a`), each fix re-copying the same comment at its own site | `core._loaders.generation_options`/`bind_inference` is the only options assembler and the only supported bind path (always injects `num_ctx`, no override parameter; re-exported via `core.model_loader`); `tests/unit/test_llm_options_gate.py` rejects any `.bind(options=...)`, `options={...}` literal, `["options"] = {...}` store, or `num_ctx`/`num_predict` dict-literal key in `src/` outside the owner and pins the owner behavior | Repeated fixes: `54db889`, `edced0c`, `40d418a`; single-sourced in `abfbf2d`; proven: the detector flags the real pre-fix sources at `54db889^`, `edced0c^`, `40d418a^` and the pre-refactor generate subscript store at `62b98cf` (`36b6d34`). |
| Per-session in-memory registries are bounded with eviction | Long-lived servers accumulated session-keyed dicts without caps (`_PREWARM_SESSION_SEQ` in `9718e70`, `CircuitBreakerRegistry.session_breakers` in `ce954b6`, `_BUILD_RERUN_LAST` in `470111b`) | `main._record_build_rerun_last` is the only writer for `_BUILD_RERUN_LAST` (FIFO cap 512); `_synced_sids` (cap 64), `_PREWARM_SESSION_SEQ` (cap 512), and `session_breakers` (LRU cap 512) are evicted past cap; `tests/unit/test_bounded_registry_gate.py` pins eviction and rejects direct `_BUILD_RERUN_LAST[...]` writes | Proven: AST check rejects real pre-fix `9927dca:src/main.py` direct writes (`470111b`). |
| User-facing UI strings stay in `ui.strings` with en/ko symmetry | Single-language literals and dead pre-i18n constants bypassed `ui_lang` switching (`43c5368`, `0f81e87`) | `tests/unit/test_i18n_ssot.py` enforces en/ko key symmetry, unread-key and `PHASE_KEYWORDS` bi-directionality, AST anti-spoofing, and dropped-key warnings; dead `MSG_PDF_VIEWER_NO_FILE`/`_GENERIC_STREAMING_MSG` removed (`0f81e87`) | Enforced in unit tests; dead constants replaced in tests with `t("viewer_no_pdf")`/`t("stream_err_generic")`. |
| Chat input disables when not ready and keeps raw exceptions out of assistant body | Dead-gate input allowed submits before a PDF was ready and raw `str(exc)` leaked into message text | `tests/unit/test_chat_input_gate.py` pins `disabled=True` when not ready, submit refusal, and friendly error persistence | Enforced in unit tests. |
| Every settings-dialog control locks during generation | New settings controls shipped unlocked repeatedly: Reset All disabled in `c7149da`, locked caption added in `4a98330`, generation sliders/toggles added without `disabled=is_generating` in `c9977e9` and fixed after review in `d6d8ba8`; the language selector stayed unlocked | `tests/unit/test_settings_control_lock_gate.py` inspects every interactive `st.*` widget call in `_render_settings_internal` and requires `disabled=` to reference `is_generating`; a behavior test renders with `is_generating=True` and asserts every widget is disabled; proof flags `d6d8ba8^` | Repeated fixes: `c7149da`, `4a98330`, `c9977e9`, `d6d8ba8`; gate added with language-selector fix. |
| LLM and embedding selectors lock together when Ollama is unreachable | Only one selector could be disabled on connection loss, allowing invalid selection | `tests/unit/test_sidebar_embed_gate.py` asserts both `model_selector_d0` and `embedding_model_selector_d0` receive `disabled=True` when `ollama_reachable=False` | Enforced in unit tests. |
| A cached model list never substitutes for Ollama reachability | Resolving models in the modal defaulted unknown reachability to `True` (`c6ea18b`, fixed in `d6d8ba8`), re-enabling selectors while Ollama was down; the earlier selector lock was `c3c8a76`; `0dbe518` then routed the modal through the resolver, but the resolver itself derived `reachable` from the cached or fallback model list, so a stale cache or a cache-miss default claimed up while Ollama was down (`4746b2d` interrogation finding) | `_render_settings_modal` resolves reachability through `resolve_available_models_for_ui()` whenever `ollama_reachable` is unknown, even with cached models, and the resolver takes `reachable` from the live `_quick_probe_port` check, never from the cached or fallback model list; `tests/unit/test_settings_reachability_gate.py` rejects constant `reachable` assignments and sentinel-derived reachability in the resolver, behavior-pins both probe directions against a stale cache, and proof-flags `4746b2d` | Repeated fixes: `c3c8a76`, `c6ea18b`, `d6d8ba8`; gate pin `d36c69e`, resolver live-probe fix in this change. |
| UI layout keeps input-first DOM, CSS `order: 1`, and the `!important` budget | Reordering `render_main_content` or adding `!important` broke streaming focus/scroll rules | `tests/unit/test_task5_hygiene.py` pins DOM order, `order: 1`, `:focus-visible`, `!important` budget, and required i18n keys | Enforced in unit tests. |
| CI-installed requirements files remain pip-resolvable | Dependency edits drifted into unresolvable pins before CI failed | `tests/unit/test_verify_requirements_gate.py` validates the requirements resolvability checker | Enforced in unit tests and pre-push hook (`e36f7c6`). |
| Grade `_safe_invoke` preserves config LLM identity for unnamed wrappers | Passing hardcoded `DEFAULT_OLLAMA_MODEL` masked session-selected models when `bind()` returned a wrapper without `.model`/`.model_name` | `core.graph._grade_verify.grade_documents` passes `_grade_model_identity(config) or DEFAULT_OLLAMA_MODEL`; pinned by `tests/unit/test_grade_context_bind.py::test_grade_safe_invoke_uses_session_model_for_unnamed_wrapper` | Fixed in `fe2019c`. |
| SessionManager test doubles implement the real surface; production never probes capabilities | Partial test fakes (missing `session_exists`/`delete`/generation-turn methods) led to `getattr`/`callable` fallbacks in production, and `MagicMock`-based doubles returned mocks instead of failing loudly | Production calls SessionManager methods directly; SessionManager doubles are plain classes; `tests/unit/test_session_manager_surface_gate.py` rejects `getattr`/`hasattr`/`setattr`/`delattr` probes of SessionManager in `src/` and `MagicMock`/`Mock` subclasses named `*SessionManager*` in `tests/`, and pins real pre-fix revisions | Repeated fixes: `5ebb855`, `91d03be`, `5e3f755`, `1b2a8a7`, `967c8de`; gate added in `7de3e4c`. |
| Id-less chat messages derive unique widget keys from one owner | Persisted messages with `None`/empty `msg_id` collided on Streamlit widget keys, and the fallback was reimplemented in separate components | `ui.widget_keys.message_key_owner` / `message_widget_key` own all message widget keys; `tests/unit/test_message_widget_key_gate.py` rejects local `itertools.count`/`key_owner` sequences and raw `msg_id` key interpolation in `ui/` outside `widget_keys.py`, and pins real pre-fix revisions | Repeated fixes: `c0e0edc`, `9ffc541`, `2218fdf`; single-sourced in `5830126`. |
| Model identity extraction has one owner and never falls back to hardcoded defaults when a session/config model is bound | Identity extraction via `getattr`/attribute loops duplicated across preload, cache checks, grade, and wrapper delegates; unnamed wrappers and hardcoded defaults masked session-selected models | `core.model_identity.model_identity` (model then model_name, bounded wrapper unwrapping) is the only identity extractor; `_safe_invoke` receives config identity or the explicit default; preload scheduling requires a model; `tests/unit/test_model_identity_gate.py` rejects local identity `getattr`/loops, default-model `_safe_invoke` arguments, and argument-less preload scheduling, and pins real pre-fix revisions | Repeated fixes: `7d0ac2f`, `e6620a5`, `fe2019c`; single-sourced in `5f1ed76`. |
| Generation-turn flag writes and turn refcounts are owned only by SessionManager | Stale workers cleared `is_generating_answer` for newer generations and concurrent turns shared one flag without refcounting; acquire/release/clear sequences were copied at each call site | `SessionManager.begin_generation_turn` / `finish_generation_turn` / `clear_generation_flags` own all flag transitions and `_active_turn_counts`; `tests/unit/test_generation_turn_ownership_gate.py` rejects direct `SessionManager.set` writes for generation flags and raw turn-counter methods/attrs outside `core/session/manager.py`, pins concurrent and reset behavior, and fails on real pre-fix revisions | Repeated fixes: `bf4e5c1`, `6bcce03`, `fd18fa1` (adjacent stale-generation guards: `276d446`, `bf9b923`); single-sourced in `befd529`. |
| Abandoned speculative generation never writes the query cache | Speculative generate ran the full node including its tail cache write; when grade routed to transform, the discarded answer (generated from docs marked irrelevant) was persisted and replayed on the next identical query without retrieval, grade, or verification | The speculative task stashes cache-write kwargs on the task object and only the adopting generate node schedules the write once the answer is served; `tests/unit/test_speculative_cache_write_gate.py` proves abandoned tasks schedule no write and adopted tasks write the served answer once | Fixed in `085ee6b`; behavior gate added with the fix. |
| App entry points set the KMP duplicate OpenMP guard before heavy imports | `faiss-cpu` and `torch` ship conflicting OpenMP runtimes; launching Streamlit/FastAPI without `KMP_DUPLICATE_LIB_OK=TRUE` set before heavy imports aborted the process with `OMP Error #15` on the first faiss search after torch init | `src/main.py` and `src/api/api_server.py` call `os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")` before importing streamlit/fastapi/torch/faiss or project packages; `tests/unit/test_omp_guard_gate.py` AST-checks both entry points and rejects the no-guard and guard-too-late pre-fix shapes | Fixed in `8b13c4e`; gate added with the fix. |
| Chat autoscroll invariants are anchored to the live source and enforced on every unit run | The invariants live in JS embedded in `ui.py`, a CSS rule, and the observe-only probe; the formal verifier ran only via the manual skill, so a latch-breaking edit passed pytest + pre-push + CI. The class recurred five times (`f46662c` single-writer design, `c001def`/`58cd801` scroller cache + retry, `4c91f12` marker placement, `cf9a61f` yank baseline, `7553ec0` wheel baseline); each fix added its own tether rule after the bug shipped | `scripts/verification/formal_verify_autoscroll_latch.py` `source_tether()` is the single owner of the source contract (single scroll writer across `src/ui`, rule-scoped `overflow-anchor: none` on the single-scroller rule, dedupe-baseline freshness after yank/wheel-resume); `tests/unit/test_autoscroll_tether_gate.py` runs its layers A/B/C inside `pytest tests/unit` on every pre-push and in CI, and a second-writer exception goes in the verifier's `WRITER_EXCEPTIONS` with a reason | Proof: the gate rejects the real pre-fix sources — `cf9a61f^` (yank without baseline sync), `7553ec0^` (wheel-resume without baseline refresh), `f46662c^` (single-scroller rule without `overflow-anchor: none`) — and a reconstructed second scroll writer in the probe; the vacuous presence-only G3 check in `test_deepwork_p4_streaming_tail.py` was removed. |

