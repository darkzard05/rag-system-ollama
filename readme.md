# GraphRAG-Ollama

> **A High-Performance, Local Retrieval-Augmented Generation (RAG) Solution with Modern UI.**  
> Optimized for extreme speed and precision using `LangGraph` orchestration, local `Ollama` models, and a sleek Streamlit interface.

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org)
[![Backend: LangGraph](https://img.shields.io/badge/Orchestrator-LangGraph-informational.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📸 Preview

![Application Interface](assets/image1.png)

*GraphRAG-Ollama features a refined sidebar, real-time status logging, and a professional PDF viewer with a grouped-control navigation toolbar. The unified chat timeline surfaces every pipeline stage — document indexing, retrieval, streaming generation, and the final cited answer with page-level references.*

---

## ⚡ Key Highlights (2026-10 Updated)

### 🚀 **Extreme Performance & Efficiency**
- **Header-Aware Semantic Chunking:** Beyond simple text splitting, our system respects Markdown headers (`#`, `##`). It prevents context contamination between sections and injects structural metadata (`current_section`) into every chunk.
- **99.8% Metadata Optimization:** Implements **Reference-based Metadata Offloading**. Word coordinates for highlighting are stored in a dedicated side-cache (`CoordCacheManager`), reducing FAISS index RAM usage by over 99% while maintaining sub-millisecond hydration during retrieval.
- **FlashRank Semantic Reranking:** Integrated `FlashRank` (v0.2.0) with ONNX runtime. The cross-encoder re-evaluates search results on CPU and cleanly separates relevant documents (score ≥ `min_score_to_skip`, default 0.70 for FlashRank / 0.45 for semantic bi-encoder) from out-of-scope ones, enabling the fast-path grade short-circuit (`rag.reranker.engine`: `auto` / `flashrank` / `semantic`).

### 🧠 **Intelligent Reasoning & Citations**
- **Configurable Prompt System:** All RAG prompts (`grading`, `rewriting`, `QA`) are externalized in `config.yml`. They use generalized instructions to handle complex model names and technical terms without hardcoding.
- **Section-Aware Citations:** Implements an advanced citation processor that extracts section names and matches them with document metadata. Provides **Interactive Citation Badges** with sub-second preview tooltips.
- **Relevant Entity Extraction:** The LLM is strictly instructed to extract key technical entities during the grading phase, ensuring transparency in its reasoning process.

### 🛡️ **Reliability & Integrity**
<!-- TEST_COUNTS_START -->
- **544 unit test files** (plus 32 integration test files) covering Graph Flow, RAG Orchestration, Document Processing, Advanced Citations, concurrency, and streaming.
- **CI-enforced integrity:** `ruff check`, `ruff format --check`, `mypy src`, `bandit`, and 32 integration test files (auth/ownership/PDF/SSE). Unit coverage is reported by the test gate but does not block merges.
<!-- TEST_COUNTS_END -->
- **Ghosting-Free UI:** Advanced `st.fragment` and `st.empty` placeholder management prevents visual glitches during real-time streaming.
- **Robust PDF handling:** Corrupt PDFs are rejected upfront on upload; the viewer stays crash-proof and layout-preserved.

### 🆕 Recent Improvements (2026-06 → 10)
- **Reasoning extraction:** `models.thinking` enables Ollama native reasoning streams, surfaced in the UI as a native "reasoning expander" with a condensed pipeline summary per answer.
- **Faster first query:** embedding model, FlashRank ONNX, and the default LLM are preloaded at build time (silently skipped on failure); `num_ctx` raised to 10240.
- **GPU batch embedding:** the Ollama embedder now picks batch size from available VRAM (`embedding_batch_size: auto`), cutting embedding HTTP round-trips.
- **Non-blocking cache I/O:** DiskCache operations run on a worker thread (`asyncio.to_thread`) with an incremental size counter and an optional `persist_to_disk=False` fast path.
- **Streamlit 1.66.1:** current pin; hash-based PDF serving (`/api/v1/pdf/{hash}`) is path-injection-safe with multi-page highlight coordinates.
- **Eval harness:** `scripts/evaluation/eval_quality.py` measures P@1/MRR@5/TTFT/tokens-per-sec + LLM judge score per run into `reports/`.
- **Incremental citations (2026-09 → 10):** streaming now emits `citations_add` events as citations are confirmed mid-stream (`PartialCitationScanner`), merged client-side without waiting for the final answer.
- **Lean retrieval + coord memo (2026-09 → 10):** FAISS stores lean metadata (coordinates stripped to `CoordCacheManager` + TTL `annotation_memo`); retriever restored to `k=18`, rerank pool `top_k=10`, grading window `grade_top_n=5` (F3 rank-drop fix: citations observed at rank 4–5).
- **BuildState SSoT + reference prewarm (2026-10):** document analysis panel unified on `BuildState`; reference list prefetches/hydrates non-blocking with order preservation and session-copy isolation.
- **Stream tail gates (2026-10):** `scripts/measure_tail.py`, `scripts/verify_citation_tail.py`, `scripts/gate_tail.py` track first-token/TTFT/post-stream finalize gaps.

---

## 🛠️ Tech Stack
<!-- TECH_STACK_START -->
- **Streamlit**: 1.66.1
- **LangChain**: >=1.3.0
- **LangGraph**: >=1.2.0
- **PyMuPDF4LLM**: >=0.3.4
- **Ollama**: 0.6.1
- **FastAPI**: 0.133.1
<!-- TECH_STACK_END -->

---

프로젝트 구조 상세(심볼 맵 포함)는 [docs/README.md](docs/README.md) 인덱스와 [AGENTS.md](AGENTS.md) CODE MAP을 참조하세요.

---

## 🚀 Getting Started

### 1️⃣ Model Setup
<!-- BADGES_START -->
[![Model: qwen3:4b-instruct-2507-q4_K_M](https://img.shields.io/badge/Model-qwen3:4b--instruct--2507--q4_K_M-blueviolet.svg)](https://ollama.com/library/qwen3)
```powershell
# Pull the recommended models
ollama pull qwen3:4b-instruct-2507-q4_K_M
ollama pull nomic-embed-text-v2-moe  # default embedding model (src/common/config.py: DEFAULT_EMBEDDING_MODEL)
# Optional (legacy embedding model):
ollama pull nomic-embed-text
```
<!-- BADGES_END -->

### 2️⃣ Configuration
Customize your RAG behavior in `config.yml` (e.g., grading instructions, chunk sizes, model names).

### 3️⃣ Running the App
```bash
# Optimized for Windows environments
streamlit run src/main.py
```

---

## 🔐 Authentication & API

The API server bootstraps an admin account: set `TEST_ADMIN_PASSWORD` (else a random password is printed to stderr once). All API routes require a Bearer token (JWT via `/api/v1/login` or an API key). Revocation persists via `AUTH_STATE_FILE`; tokens survive restarts. API uploads are stored in `data/temp/pdf_library` and served at `/api/v1/pdf/{hash}`.

---

## 🧪 Testing & Verification

We maintain a strict **Zero-Error Policy**. Run the automated verification suite:
```powershell
# Run all unit tests
pytest tests/unit

# Live full pipeline test (real PDF + Ollama, not pytest-collected)
python scripts/verification/verify_full_pipeline.py

# Stream tail / citation gates
python scripts/measure_tail.py
python scripts/verify_citation_tail.py
python scripts/gate_tail.py

# Integrity check (style, typing, RAG logic)
python scripts/maintenance/verify_integrity.py
```

CI gating runs `ruff`, `mypy`, `bandit`, and the integration tests under `tests/integration/`. The unit gate reports coverage without a blocking floor. `pip-audit`, requirements verification, and the docs drift check (`scripts/maintenance/update_docs.py --check` over readme.md, scripts/README.md, and docs/README.md) run nightly as non-gating checks; run `update_docs.py --write` to converge them.

Install the local hooks once per clone so the pre-push gate (same commands as CI) runs on every push: after `pip install -r requirements/ci-tools.txt`, run `git config core.hooksPath .githooks`. The tracked `.githooks/pre-push` refuses refspecs that do not target the checked-out HEAD, then delegates to the pre-push gates; `.githooks/pre-commit` delegates to the pre-commit hooks.

---

## 🎯 Answer Quality & Evaluation

Evaluate retrieval and answer quality end to end with the built-in harness:

```bash
# Full run: retrieval + generation + judge scoring
python scripts/evaluation/eval_quality.py --tag <tag> --testset_n 3

# Retrieval-only: skip the LLM judge for faster iteration
python scripts/evaluation/eval_quality.py --tag <tag> --no-llm
```

Each run writes `reports/eval_quality_<tag>_<ts>.json` and `.md` with per-question metrics (P@1, MRR@5, TTFT, tokens/sec) plus an average judge score.

**Reranking.** The reranker engine is selected in `config.yml` → `rag.reranker.engine`: `auto` (tries the FlashRank cross-encoder, falls back to the bi-encoder `semantic` reranker on failure), `flashrank` (forced), or `semantic` (bi-encoder). When a pipeline is built, the default LLM is preloaded automatically (silently skipped if loading fails).

**Key settings:**

<!-- SETTINGS_START -->
| Key | Default | Purpose |
|-----|---------|---------|
| `models.ollama_num_predict` | 2048 | Max generated tokens per answer |
| `models.num_ctx` | 10240 | Model context window (tokens) |
| `models.thinking` | false | Enable Ollama native reasoning extraction |
| `models.embedding_batch_size` | auto | Embedding batch size (auto = GPU VRAM-based) |
| `models.allow_concurrent_inference` | false | T2 load-test gate: effective inference bound stays 1 until load gate passes |
| `rag.retriever.search_kwargs.k` | 18 | Stage-1 candidate pool (matches `dynamic_top_k.max_candidates`) |
| `rag.retriever.min_rerank_chars` | 6 | Queries shorter than this skip FlashRank and use RRF scores |
| `rag.prompts.grading.top_k` | 10 | Final rerank selection pool (code default 5 if unset) |
| `rag.prompts.grading.grade_top_n` | 5 | Docs passed to grading (widened 3→5: citations observed at rank 4–5) |
| `rag.parsing.hydration_mode` | precision_clip | PDF coordinate extraction mode for highlighting |
| `rag.reranker.engine` | auto | Reranker engine: `auto` / `flashrank` / `semantic` (code default) |
| `rag.reranker.max_length` | 384 | FlashRank max sequence length (512 default; 384 cuts CPU rerank latency at equal golden-set context recall) |
| `rag.prompts.grading.min_score_to_skip` | 0.70 (FlashRank) / 0.45 (semantic) | Skip the LLM grade when the max rerank score reaches this (per-engine thresholds) |
| `rag.prompt_templates.citations schema` | doc_id + anchor only | `anchor` maxLength 40 is advisory in `json_object` mode; `text_span`/`section`/`page`/`score` are system-filled and must not be model-emitted |
| `rag.prompts.generate.generation_validation` | regen_on_short=true | S1 telemetry flags (over_budget_chars: 1400, regen_floor_chars: 700) |
| `global_cache.enable_vector_cache` | true | Enable vector store (indexing results) caching (code default) |
<!-- SETTINGS_END -->

---

## 📄 License
MIT License - Developed by **darkzard05**.
