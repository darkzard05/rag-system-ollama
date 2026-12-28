# AGENTS.md - Core RAG Engine

## OVERVIEW
Core RAG engine orchestrating document processing, semantic chunking, hybrid retrieval, and LangGraph-based self-correcting workflows.

## STRUCTURE
| Component | Location | Role |
|-----------|----------|------|
| RAG Orchestrator | `src/core/rag_core.py` | Main `RAGSystem` interface and lifecycle management |
| LangGraph Workflow | `src/core/graph/` | Self-correcting RAG graph (preprocess, retrieve, grade, rewrite, generate); `graph_builder.py` wires `_retrieval`/`_grade_verify`/`_generate`/`_graph_core`/`_speculative_gen` modules |
| Semantic Chunking | `src/core/semantic_chunker.py` | Embedding-based semantic text splitting |
| Hybrid Retrieval | `src/core/retriever_factory.py` | BM25 + Vector (FAISS) hybrid search logic |
| Session Management | `src/core/session/` | Thread-safe `SessionManager` |
| Document Processing | `src/core/document_processor.py` | PDF loading, text extraction, and hash computation |
| Model Management | `src/core/model_loader.py` | LLM and Embedding model lifecycle |
| Resource Pool | `src/core/resource_manager.py` | Global registry for vector stores, retrievers, and inference locks |
| Reranking | `src/core/async_reranker.py` | `AsyncCrossEncoderReranker` (FlashRank cross-encoder with `engine: auto`), falls back to bi-encoder `AsyncSemanticReranker` on failure |
| Graph State Reducers | `src/api/schemas.py` | `reset_or_append` (`search_queries`) / `reset_or_add` (`retry_count`) turn-boundary reset reducers |
| Streaming Consumption | `src/ui/components/streaming.py` | `consume_stream_into_message` persists streamed answers synchronously (no polling fragment) |
| Chunking Utils | `src/core/chunking.py` | Low-level document splitting utilities |

## WHERE TO LOOK
- **Modify RAG Pipeline**: `src/core/rag_core.py`
- **Update Workflow Logic**: `src/core/graph/graph_builder.py`
- **Adjust Chunking Strategy**: `src/core/semantic_chunker.py`
- **Tweak Retrieval/Reranking**: `src/core/retriever_factory.py` or `src/core/async_reranker.py`
- **Manage Session State**: `src/core/session/manager.py`

## CONVENTIONS
- **Statefulness**: Always use `SessionManager` for stateful operations.
- **Async First**: All core RAG operations are asynchronous; ensure proper `await` usage.
- **Entry Point**: Use `RAGSystem` as the primary interface for all RAG-related tasks.
- **Typing**: Mandatory type annotations for all signatures.

## ANTI-PATTERNS
- **Bypassing Session**: Do not manage session state manually; use the `session/` module.
- **Hardcoded Models**: Never hardcode model names; use `ModelManager`.
- **UI Logic in Core**: Keep all business logic in `src/core/`; `src/ui/` is for presentation only.
- **Bare Exceptions**: Never use `except: pass`. Use specific exceptions from `src/common/exceptions.py`.
- **Hand-rolled ChatOllama options**: Never assemble an `options={...}` dict for `.bind()` by hand — ChatOllama sends only the bound dict (instance fields are not merged), so a dict missing `num_ctx` reloads the model at Ollama's default context and tears down the prewarmed runner. Use `core._loaders.bind_inference` (single owner; always injects `num_ctx`); `tests/unit/test_llm_options_gate.py` rejects hand-rolled options outside `core/_loaders.py`.
- **Hand-rolled score coercion**: Never `float()` a `score`/`rerank_score`/`confidence` metadata lookup or store one raw — it raises on None/strings and lets NaN through (NaN comparisons are always False). Use `common.ranking.safe_score` (single owner; None/invalid/NaN → 0.0); `tests/unit/test_safe_score_gate.py` rejects raw shapes and proof-flags the real pre-fix sources at `d9fe0ea^`/`e20daaa^`.
- **Inline header/split judgment**: Header classification, chunker merge adjacency, incomplete-header markers, TITLE-slot consumption, budget-shrink requeue, mid-page section splitting, and short-chunk informativeness are all behavior-pinned (`tests/unit/test_chunking_header_judgment_gate.py`, `tests/unit/test_loader_midpage_split.py`, `tests/unit/test_retrieval_short_chunk_judgment.py`). Eight judgment fixes shipped without pins before the gates landed — change a judgment only together with its pin, and never re-derive one inline in a caller.
- **Embedding cache key schema**: The `emb:{model}:{xxh64}` key scheme, the whitespace normalization feeding it, and the payload shape are **owned by `common.embedding_cache`**. Never hand-write the key elsewhere. `chonkie_adapter` mirrors the chunker; both delegate to the owner. P1 (`f9792a8`) fixed a lookup/store normalization split inside the chunker, `8d43a9a` created the chonkie mirror by hand-copying three days later with no parity check, and round-9 (`9d9b0b8`) had no behavior pin for the non-finite guard. Gate: `tests/unit/test_embedding_cache_schema_gate.py`.
- **Unguarded hydrator extraction**: Never index a PDF page or extract coordinates without the entry validation (`document_hydrator`: page-range rejection + on-disk hash verification). Page 0 wraps to the last page and replaced files poison the coord cache under the old hash; `tests/unit/core/test_document_hydrator_input_validation.py` pins both (`6685479`, `469181a`).
- **Hand-rolled document field extraction**: Never read `page_content`/`metadata` off a document-or-dict payload with a hand-copied `.get`/`getattr`/`hasattr` pair — use `common.doc_fields.doc_page_text`/`get_doc_metadata` (the only owners; `ui.components.common` re-exports them for UI callers). The copies that survived outside `src/ui` drifted independently (the `_speculative_gen` getattr-only copy hashed dict reprs; the `_grade_verify` hasattr guard silently scored dict documents 0.0); `tests/unit/test_doc_field_extraction_gate.py` rejects the shape repo-wide with a rot-checked allowlist for non-document payloads.
