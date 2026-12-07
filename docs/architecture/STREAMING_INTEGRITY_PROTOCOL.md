# 📋 RAG 시스템 스트리밍 및 출력 무결성 프로토콜 (Streaming & Integrity Protocol)

본 문서는 답변 생성 시 발생하는 **중복 출력(Double Printing)** 및 **스트리밍 지연(Buffering)** 문제를 방지하기 위한 기술적 표준과 구현 규칙을 정의합니다.

---

## 1. 주요 발생 문제 및 원인 분석

### 1.1 중복 출력 (Double Printing)
- **증상**: 동일한 답변 글자가 두 번씩 반복해서 출력됨 (예: "안안녕녕하하세세요요").
- **원인**: LangChain의 `astream_events` 사용 시 `on_chat_model_stream`과 `on_parser_stream` 이벤트가 동일한 토큰을 각각 별도로 발생시키기 때문입니다. UI에서 두 통로를 모두 수신하면 중복이 발생합니다.

### 1.2 스트리밍 지연 (Blocky Output)
- **증상**: 답변이 실시간으로 나오지 않고, 한참 기다린 후 한꺼번에 "턱" 하고 출력됨.
- **원인**: LangGraph 노드 내부에서 토큰을 수동으로 소비(`_consume_stream`)하면, 해당 노드가 완전히 종료되기 전까지 표준 이벤트가 상위 루프로 전파되지 않고 노드 내부에 "갇히게" 됩니다.

---

## 2. 표준 아키텍처 (The Golden Rule)

현재 시스템은 **"전용 커스텀 통로 단일화"** 전략을 통해 두 문제를 동시에 해결합니다.

### 규칙 1: Core 엔진은 전용 이벤트를 발송한다
- `src/core/graph/_generate.py`의 `generate_response` 노드 내에서 토큰이 생성될 때마다 `adispatch_custom_event`를 통해 **`response_chunk`**라는 이름의 커스텀 이벤트를 명시적으로 발송합니다.
- 인용이 확정되는 대로 `src/core/graph/_partial_citations.py`의 `PartialCitationScanner`가 **`citations_add`** 이벤트(`{items, base_index, arr_len, attempt}`)를 중간 발송합니다. 최종 `citations`를 기다리지 않고 점진 렌더가 가능합니다.
- 정규 SSE 순서는 7종입니다: `status / message / thought / sources / citations_add / citations / metrics` (`src/api/routes_chat.py`, `src/api/stream_pipeline.py: StreamChunk`).
- **이유**: 노드 내부 루프에서 직접 이벤트를 쏘면 노드 종료를 기다리지 않고 상위 루프로 즉시 전파됩니다 (실시간성 확보).

### 규칙 2: 전용 이벤트만 수신한다
- `src/core/rag_core.py`의 `astream` 래퍼는 `astream_events`의 `on_custom_event`를 `("custom", data)`로 전달하고, `answer_replace` 이름의 이벤트는 별도로 처리합니다. `generate`, `grade_documents`, `verify_answer` 노드의 `on_chat_model_stream` 토큰은 버립니다.
- `citations_add`는 `src/ui/components/streaming_core.py`의 `merge_citations_add`로 병합되어 `streaming.py`에서 점진 렌더됩니다.
- **이유**: 내부 노드의 표준 모델 스트림 토큰을 의도적으로 버림으로써 중복 발생 가능성을 차단합니다.

### 규칙 3: 비동기 하이드레이션 (Streaming Hydration)
- `src/core/rag_core.py`의 `astream` 래퍼는 스트리밍 중 발생하는 `retrieve` 노드의 결과(relevant_docs)를 가로채 dedup한 뒤 `_spawn_hydration_task`로 비동기 하이드레이션을 시작합니다.
- **이유**: 좌표 정보(`word_coords`)는 메모리 절감을 위해 인덱스 외부 캐시에 저장되어 있으므로, UI에 검색 결과가 전달되기 직전에 반드시 캐시에서 복구되어야 하이라이트 기능이 작동합니다.

---

## 3. 핵심 코드 레퍼런스

### Core (하이드레이션 래퍼: `src/core/rag_core.py`)
```python
async def _stream_wrapper():
    async for chunk in rag_engine.astream(...):
        # 상태 업데이트 청크에서 검색 결과를 찾아 좌표 복구
        if isinstance(chunk, dict) and "retrieve" in chunk:
            docs = chunk["retrieve"].get("relevant_docs", [])
            new_docs = _dedup_docs(docs, seen_doc_keys)
            if new_docs:
                _spawn_hydration_task(new_docs, hydration_tasks)
        yield chunk
```

### Core (발생부: `src/core/graph/_generate.py`)
```python
# llm.astream 루프 내에서 조각이 생성될 때마다 즉시 발송
async for chunk in llm.astream(messages, config=config):
    msg = getattr(chunk, "message", chunk)
    content = msg.content
    thinking = msg.additional_kwargs.get("thinking", "")
    
    if content or thinking:
        await adispatch_custom_event(
            "response_chunk",
            {"chunk": content, "thought": thinking},
            config=config,
        )
```

### Core (수신부 래퍼: `src/core/rag_core.py`)
```python
# on_custom_event는 ("custom", data)로 전달한다. answer_replace만 별도 처리한다.
if kind == "on_custom_event":
    data = event["data"]
    if event.get("name") == "answer_replace":
        replace_data = data
        yield ("replace", data)
    else:
        yield ("custom", data)
```

---

## 4. 금지 사항 (Anti-Patterns)

1.  ❌ **중복 수신 금지**: UI 코드에서 `on_parser_stream`과 `on_custom_event`를 동시에 수신하지 마십시오.
2.  ❌ **노드 내부 블로킹 금지**: `generate_response` 노드 내에서 `adispatch_custom_event` 없이 루프만 돌리면 스트리밍이 끊깁니다.
3.  ❌ **무분별한 sleep 제거**: 스트리밍 루프 내에 불필요한 `asyncio.sleep(0.01)` 등을 넣지 마십시오. 이미 0.03초 쓰로틀링이 UI 렌더링 부하를 관리하고 있습니다.

---

## 5. 검증 방법
기능 수정 후에는 반드시 아래 테스트를 실행하여 무결성을 확인하십시오.
- `pytest tests/unit/test_stream_event_contract.py`: 7종 SSE 이벤트 순서/규약 체크.
- `pytest tests/unit/test_citation_tail_timing_red.py tests/unit/test_tail_perf_spans.py tests/unit/test_finish_tail_timing.py`: tail/stall 타이밍 체크.
- `python scripts/measure_tail.py && python scripts/verify_citation_tail.py && python scripts/gate_tail.py`: 스트림 tail 게이트.
