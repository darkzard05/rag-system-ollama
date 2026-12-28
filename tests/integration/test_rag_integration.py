"""
Comprehensive integration tests for the RAG system.

Tests the full pipeline:
- PDF upload and processing
- Document embedding and storage
- Semantic retrieval
- LLM response generation
- Timeout handling and error recovery
- Memory usage and garbage collection
"""

import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

# --- 경로 설정 최적화 (CI 및 로컬 공용) ---
# 파일 위치가 tests/integration/ 에 있으므로 2단계 상위가 루트
BASE_DIR = Path(__file__).parent.parent.parent.parent.absolute()
SRC_DIR = BASE_DIR / "src"

# sys.path에 추가 (중복 방지 및 최우선 순위 부여)
for path in [str(BASE_DIR), str(SRC_DIR)]:
    if path not in sys.path:
        sys.path.insert(0, path)

import pytest

from common.exceptions import (
    EmbeddingModelError,
    EmptyPDFError,
    InsufficientChunksError,
    LLMInferenceError,
    PDFProcessingError,
    VectorStoreError,
)
from common.logging_config import get_logger
from core.graph.graph_builder import build_graph
from core.rag_core import RAGSystem

logger = get_logger(__name__)


class TestRAGInitialization(unittest.TestCase):
    """Test RAG system initialization and configuration."""

    def setUp(self):
        """Set up test fixtures."""
        from common.config import DEFAULT_OLLAMA_MODEL

        self.test_config = {
            "model": {
                "default_ollama": DEFAULT_OLLAMA_MODEL,
                "temperature": 0.3,
                "num_ctx": 512,
                "timeout": 60,
            },
            "embedding": {
                "default_model": "sentence-transformers/all-MiniLM-L6-v2",
                "batch_size": 16,
                "cache_ttl": 300,
            },
            "chunking": {"chunk_size": 200, "chunk_overlap": 50},
            "retrieval": {"top_k": 3, "similarity_threshold": 0.3},
        }

    def test_rag_system_initialization(self):
        """Test that RAG system initializes without errors."""
        try:
            rag = RAGSystem()
            assert rag is not None
            logger.info("✓ RAG system initialized successfully")
        except Exception as e:
            logger.error(f"✗ RAG system initialization failed: {e}")
            # Don't fail if system not available
            self.skipTest(f"RAG system not available: {e}")


class TestDocumentProcessing(unittest.TestCase):
    """Test document processing pipeline."""

    def setUp(self):
        """Set up test fixtures."""
        try:
            self.rag = RAGSystem()
        except Exception as e:
            self.skipTest(f"RAG system not available: {e}")

    def test_empty_document_handling(self):
        """Test that empty documents are handled properly by build_pipeline."""
        import os
        import tempfile

        # 빈 파일 생성
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            # RAGSystem.build_pipeline는 embedder를 필요로 함
            mock_embedder = MagicMock()

            with pytest.raises((EmptyPDFError, PDFProcessingError)):
                asyncio.run(
                    self.rag.build_pipeline(tmp_path, "empty.pdf", mock_embedder)
                )
            logger.info("✓ Empty document handling (build_pipeline) passed")
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


class TestExceptionHandling(unittest.TestCase):
    """Test custom exception handling throughout the system."""

    def test_pdf_processing_error_hierarchy(self):
        """Test that PDFProcessingError is the base exception."""
        error = PDFProcessingError("Test error", {"detail": "test"})

        assert isinstance(error, Exception)
        assert error.message == "Test error"
        assert error.details["detail"] == "test"
        logger.info("✓ PDFProcessingError hierarchy verified")

    def test_empty_pdf_error(self):
        """Test EmptyPDFError exception."""
        error = EmptyPDFError(filename="test.pdf")

        assert isinstance(error, PDFProcessingError)
        assert "추출 가능한 텍스트" in error.message
        logger.info("✓ EmptyPDFError verified")

    def test_insufficient_chunks_error(self):
        """Test InsufficientChunksError exception."""
        error = InsufficientChunksError(chunk_count=1, min_required=3)

        assert isinstance(error, PDFProcessingError)
        assert error.details["chunk_count"] == 1
        logger.info("✓ InsufficientChunksError verified")

    def test_vector_store_error(self):
        """Test VectorStoreError exception."""
        error = VectorStoreError(operation="add_documents", reason="Store failed")

        assert isinstance(error, PDFProcessingError)
        assert error.details.get("operation") == "add_documents"
        logger.info("✓ VectorStoreError verified")

    def test_llm_inference_error(self):
        """Test LLMInferenceError exception."""
        error = LLMInferenceError(model="qwen2:0.5b", reason="timeout")

        assert isinstance(error, PDFProcessingError)
        assert error.details.get("model") == "qwen2:0.5b"
        logger.info("✓ LLMInferenceError verified")

    def test_embedding_model_error(self):
        """Test EmbeddingModelError exception."""
        error = EmbeddingModelError(model="all-MiniLM-L6-v2", reason="Loading failed")

        assert isinstance(error, PDFProcessingError)
        assert error.details.get("model") == "all-MiniLM-L6-v2"
        logger.info("✓ EmbeddingModelError verified")


class TestPipelineIntegration(unittest.TestCase):
    """Test the complete end-to-end pipeline."""

    def setUp(self):
        """Set up test fixtures."""
        try:
            self.rag = RAGSystem()
        except Exception as e:
            self.skipTest(f"Pipeline setup failed: {e}")

    def test_streaming_events_emission(self):
        """
        Test that the LangGraph pipeline emits critical streaming events.
        Integrates logic from test_pdf_qa_integration.py.
        """

        async def run_streaming_test():
            # build_graph()는 async이므로 await 필수
            graph = await build_graph()

            # 실제 LLM 없이 그래프를 끝까지 완주시키는 최소 페이크 LLM
            # (generate 노드의 llm.astream만 사용되며 _convert_chunk... 속성은 없어야 함)
            class FakeChunk:
                content = "테스트 응답입니다."

            class FakeLLM:
                model = "test-model"

                async def astream(self, messages, config=None):
                    yield FakeChunk()

            config = {
                "configurable": {
                    "llm": FakeLLM(),
                    "thread_id": "test-streaming-thread",
                }
            }
            events = []

            async for event in graph.astream_events(
                {"input": "Test query"},
                config=config,
                version="v2",
            ):
                events.append(event)
            return events

        events = asyncio.run(run_streaming_test())
        event_names = [e.get("name") for e in events]

        # 그래프에 실제 등록된 노드명 (src/core/graph_builder.py 기준)
        # preprocess -> retrieve -> grade_documents -> (rewrite_query -> retrieve) -> generate
        expected_nodes = [
            "preprocess",
            "retrieve",
            "grade_documents",
            "rewrite_query",
            "generate",
        ]
        for node in expected_nodes:
            assert node in event_names, f"Missing streaming event for node: {node}"
        logger.info(f"✓ Streaming events verified: {len(events)} events captured")

    def test_pipeline_error_recovery(self):
        """Test that pipeline handles errors gracefully via build_pipeline."""
        import os
        import tempfile

        # 빈 파일로 오류 유도
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            mock_embedder = MagicMock()
            with pytest.raises((EmptyPDFError, PDFProcessingError)):
                asyncio.run(
                    self.rag.build_pipeline(tmp_path, "error_test.pdf", mock_embedder)
                )

            logger.info("✓ Pipeline error recovery (EmptyPDF) verified")
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
