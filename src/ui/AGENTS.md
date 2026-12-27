# UI AGENTS

## OVERVIEW
Streamlit-based frontend orchestration for the RAG system, managing the two-column layout (PDF Viewer | Chat) and real-time state synchronization.

## STRUCTURE
- `ui.py`: Main layout orchestration and global CSS injection.
- `bridge.py`: Real-time synchronization between `SessionManager` and `st.session_state` (with interactive key preservation).
- `components/`: Modular UI elements.
    - `chat.py`: Unified conversational timeline (single-pass render, no polling fragment), streaming message rendering, native status/expander components. Live streaming uses `_render_streaming_with_write_stream` (st.write_stream + expander-above aux_ph slot) inside `_render_unified_timeline`.
    - `streaming.py`: Async stream consumption bridge (`stream_chunks`, background worker inside) and `consume_stream_into_message` pure helper that persists the assistant message (content/thought/docs/metrics/citations, cancel detection, PDF side-effects) without a background thread.
    - `viewer.py`: PDF rendering fragment (`@st.fragment`, no timer), page navigation, annotation display.
    - `sidebar.py`: Global settings and session controls.
- `styles/`: CSS and theme assets.
    - `main.css`: Layout flex chain, responsive breakpoints, sticky chat input. Component styling delegated to native Streamlit elements.

*Removed:* `canvas.py`, `status_box.py`, `analysis.py` (dead code, replaced by message-driven timeline in `chat.py`).

## WHERE TO LOOK
| Issue | File | Notes |
|-------|------|-------|
| Layout/CSS | `src/ui/ui.py` + `src/ui/styles/main.css` | Flex chain selectors in CSS |
| PDF flickering | `src/ui/components/viewer.py` | `@st.fragment` wrapper |
| Chat timeline | `src/ui/components/chat.py` | Single-pass render (no polling fragment) |
| Streaming updates | `src/ui/components/streaming.py` | `consume_stream_into_message` persists message synchronously (no background thread) |
| State sync | `src/ui/bridge.py` + `main.py` | `UIBridge.sync_session()` |
| Sidebar/settings | `src/ui/components/sidebar.py` | |

## CONVENTIONS
- **Fragment first**: Wrap localized UI sections in `@st.fragment` to prevent full-page reruns.
- **PDF + Chat**: Separate fragments — PDF navigation does not force chat rerun, and vice versa.
- **No idle polling**: no `run_every` timers in the render path. New messages arrive via the same script run (submit path) or worker-driven `st.rerun()` (build progress); streaming joins synchronously via `st.write_stream`.
- **Everything is a message**: Document context, build progress/errors, logs, and streaming state are all stored as messages (`msg_type` discriminator) in `SessionManager.messages`.
- **Interactive key protection**: `UIBridge.sync_session()` preserves widget-bound keys during state sync.
- **Module-level callbacks**: Navigation `on_click` handlers are module-level (not per-render closures).
- **All UI in `src/ui/`**: Keep Streamlit-specific code out of `src/core/`.

## ANTI-PATTERNS
- **Full reruns for local state**: Use `@st.fragment` instead. Only `st.rerun()` when submitting a message or resetting.
- **`st.rerun()` after streaming**: Removed — the tail finalizes in-run (terminalize).
- **Direct `st.session_state` mutation**: Always go through `SessionManager` then `UIBridge`.
- **UI Logic in Core**: Keep all Streamlit-specific code within `src/ui/`.
- **Nested fragments**: `@st.fragment` cannot contain another `@st.fragment` — inline helper functions.
- **Bespoke HTML chrome**: Use native `st.status`, `st.expander`, `st.caption`, `st.popover` instead of custom HTML/CSS.
- **Bypassing `_emit_done`**: every stream-runner exit path must funnel through the `_emit_done` owner (`_done_once`-guarded); a bare `q.put(("done", ...))` or a return outside the done-emitting finally is a silent-hang regression (the `05886c1` shape). `tests/unit/test_streaming_done_guarantee.py` AST-pins the structure and behavior-pins exactly-one done through the real queue path.