from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from langchain_core.documents import Document
from src.core.chunking import (
    _get_optimal_batch_size,
    _is_ollama_embedder,
    _postprocess_metadata,
    split_documents,
)


def create_mock_document(
    content: str = "테스트 문서 내용", metadata: dict = None
) -> Document:
    """표준 테스트 문서 객체를 생성합니다."""
    if metadata is None:
        metadata = {"page": 1, "file_hash": "test_hash", "has_coordinates": True}
    return Document(page_content=content, metadata=metadata)


def create_mock_embedder():
    """표준 모킹 임베더를 생성합니다."""
    mock_embedder = MagicMock()
    mock_embedder.model = "test-embedding-model"
    # embed_documents mock
    mock_embedder.embed_documents.return_value = [[0.1] * 128]
    # embed_query mock
    mock_embedder.embed_query.return_value = [0.1] * 128
    return mock_embedder


@pytest.mark.asyncio
async def test_split_documents_empty_list():
    """Empty document list should return empty list and None for vectors."""
    docs, vectors = await split_documents([])
    assert docs == []
    assert vectors is None


@pytest.mark.asyncio
async def test_split_documents_already_chunked_no_overflow():
    """Documents already chunked without overflow should be returned as is."""
    doc = create_mock_document(content="chunk 1", metadata={"is_already_chunked": True})
    docs = [doc]

    mock_vector = np.array([0.1, 0.2, 0.3])

    with (
        patch(
            "src.core.chunking._embed_documents_chunks", new_callable=AsyncMock
        ) as mock_embed,
        patch("src.core.chunking.SessionManager.add_status_log") as mock_log,
    ):
        mock_embed.return_value = [mock_vector]

        split_docs, vectors = await split_documents(
            docs, embedder=create_mock_embedder()
        )

        assert len(split_docs) == 1
        assert split_docs[0].page_content == "chunk 1"
        assert vectors is not None
        np.testing.assert_array_equal(vectors[0], mock_vector)
        mock_log.assert_any_call("기존 분할 구조 활용 (1개 섹션)", session_id=None)


@pytest.mark.asyncio
async def test_split_documents_already_chunked_with_overflow():
    """Documents already chunked but with overflow should trigger sub-chunking."""
    # page_overflow_threshold_chars defaults to 2000 chars.
    long_content = "a" * 2500
    doc = create_mock_document(
        content=long_content, metadata={"is_already_chunked": True}
    )
    docs = [doc]

    with (
        patch("src.core.chunking.SEMANTIC_CHUNKER_CONFIG", {"enabled": False}),
        patch(
            "src.core.chunking.TEXT_SPLITTER_CONFIG",
            {"chunk_size": 500, "chunk_overlap": 50},
        ),
        patch("src.core.chunking._recursive_splitter_cls") as mock_splitter_func,
        patch("src.core.chunking.SessionManager.add_status_log") as mock_log,
    ):
        mock_splitter_cls = MagicMock()
        mock_splitter_func.return_value = mock_splitter_cls
        mock_splitter_inst = mock_splitter_cls.return_value
        mock_splitter_inst.split_documents.return_value = [
            create_mock_document(content="sub-chunk 1"),
            create_mock_document(content="sub-chunk 2"),
        ]

        split_docs, vectors = await split_documents(
            docs, embedder=create_mock_embedder()
        )

        assert len(split_docs) >= 2
        assert split_docs[0].page_content == "sub-chunk 1"
        mock_log.assert_any_call(
            "대형 섹션 감지: 정밀 검색을 위한 하위 분할 시작", session_id=None
        )


@pytest.mark.asyncio
async def test_split_documents_embed_never_receives_blank_pages():
    """Whitespace-only pages must not become chunks, vectors, or embed inputs."""
    docs = [
        create_mock_document(
            content="real content", metadata={"is_already_chunked": True, "page": 1}
        ),
        create_mock_document(
            content="  \n\t ", metadata={"is_already_chunked": True, "page": 2}
        ),
        create_mock_document(
            content="", metadata={"is_already_chunked": True, "page": 3}
        ),
    ]
    embed_inputs: list[list[str]] = []

    async def fake_embed(documents, embedder):
        embed_inputs.append([d.page_content for d in documents])
        return [np.array([0.1, 0.2, 0.3]) for _ in documents]

    with patch("src.core.chunking._embed_documents_chunks", side_effect=fake_embed):
        split_docs, vectors = await split_documents(
            docs, embedder=create_mock_embedder()
        )

    assert [d.page_content for d in split_docs] == ["real content"]
    assert vectors is not None
    assert len(vectors) == 1
    assert embed_inputs == [["real content"]]

    # All-blank input short-circuits before any embedding.
    with patch("src.core.chunking._embed_documents_chunks", side_effect=fake_embed):
        blank_docs, blank_vectors = await split_documents(
            [create_mock_document(content=" ", metadata={"is_already_chunked": True})],
            embedder=create_mock_embedder(),
        )
    assert blank_docs == []
    assert blank_vectors is None


@pytest.mark.asyncio
async def test_split_documents_enforces_actual_token_limit_before_embedding():
    """Punctuation-dense text (rough-undercounted) must be split to the real
    limit before the first embedder call, not embedded oversized first."""
    from src.core.chunking import _embedding_token_counts, _embedding_token_limit

    class RecordingEmbedder:
        model = "fake-model"

        def __init__(self) -> None:
            self.call_max_actual: list[int] = []

        def embed_documents(self, texts):
            counts = _embedding_token_counts(list(texts))
            self.call_max_actual.append(max(counts) if counts else 0)
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    text = "a! " * 300
    assert _embedding_token_counts([text])[0] > _embedding_token_limit()

    doc = create_mock_document(
        content=text, metadata={"is_already_chunked": True, "page": 1}
    )
    embedder = RecordingEmbedder()
    chunks, vectors = await split_documents([doc], embedder=embedder)

    limit = _embedding_token_limit()
    assert embedder.call_max_actual
    assert max(embedder.call_max_actual) <= limit
    assert chunks
    assert len(chunks) >= 2
    assert vectors is not None
    assert len(vectors) == len(chunks)
    final_counts = _embedding_token_counts([c.page_content for c in chunks])
    assert max(final_counts) <= limit


@pytest.mark.asyncio
async def test_split_documents_standard_recursive():
    """Standard recursive splitting when not already chunked."""
    doc = create_mock_document(content="Standard text content")
    docs = [doc]

    mock_embedder = create_mock_embedder()
    # Mock embedder.embed_documents to return a list of vectors
    mock_embedder.embed_documents = MagicMock(return_value=[[0.1, 0.2, 0.3]])

    with (
        patch(
            "src.core.chunking.TEXT_SPLITTER_CONFIG",
            {"chunk_size": 500, "chunk_overlap": 50},
        ),
        patch("src.core.chunking._recursive_splitter_cls") as mock_splitter_func,
        patch("src.core.chunking.SessionManager.add_status_log") as mock_log,
    ):
        mock_splitter_cls = MagicMock()
        mock_splitter_func.return_value = mock_splitter_cls
        mock_splitter_inst = mock_splitter_cls.return_value
        mock_splitter_inst.split_documents.return_value = [doc]
        split_docs, vectors = await split_documents(docs, embedder=mock_embedder)

        assert len(split_docs) == 1
        assert vectors is not None
        assert isinstance(vectors[0], np.ndarray)
        mock_log.assert_any_call("문서 분할 및 문맥 추출 중...", session_id=None)


@pytest.mark.asyncio
async def test_split_documents_semantic_chunking():
    """Semantic chunking flow when enabled."""
    doc = create_mock_document(content="Semantic text content")
    docs = [doc]

    mock_embedder = create_mock_embedder()

    with (
        patch("src.core.chunking.SEMANTIC_CHUNKER_CONFIG", {"enabled": True}),
        patch("src.core.chunking.EmbeddingBasedSemanticChunker") as mock_chunker_class,
        patch("src.core.chunking.SessionManager.add_status_log") as mock_log,
    ):
        mock_chunker_instance = mock_chunker_class.return_value
        mock_chunker_instance.split_documents = AsyncMock(
            return_value=([doc], [np.array([0.1])])
        )

        split_docs, vectors = await split_documents(docs, embedder=mock_embedder)

        assert len(split_docs) == 1
        assert vectors is not None
        np.testing.assert_array_equal(vectors[0], np.array([0.1]))
        mock_log.assert_any_call("의미론적 분할 완료 (1개 청크 생성)", session_id=None)


def test_get_optimal_batch_size_int_config():
    """Explicit int config should win over auto-detection."""
    with patch("src.core.chunking.EMBEDDING_BATCH_SIZE", 64):
        assert _get_optimal_batch_size(MagicMock()) == 64


def test_get_optimal_batch_size_hf_cuda():
    """HuggingFace embedder with model_kwargs.device=cuda uses GPU tiers."""
    embedder = MagicMock()
    embedder.model_kwargs = {"device": "cuda"}
    with (
        patch("src.core.chunking.EMBEDDING_BATCH_SIZE", "auto"),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_properties") as props,
    ):
        props.return_value.total_memory = 24 * 1024**3
        assert _get_optimal_batch_size(embedder) == 128


def test_get_optimal_batch_size_ollama_gpu():
    """Ollama embedder gets GPU batch size when CUDA is available.

    Regression: OllamaEmbeddings has no model_kwargs.device, so it used to
    always fall through to the CPU branch (batch <= 16), multiplying HTTP
    round trips on GPU machines.
    """
    with (
        patch("src.core.chunking.EMBEDDING_BATCH_SIZE", "auto"),
        patch("src.core.chunking._is_ollama_embedder", return_value=True),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_properties") as props,
    ):
        props.return_value.total_memory = 8 * 1024**3
        assert _get_optimal_batch_size(MagicMock()) == 64


def test_get_optimal_batch_size_ollama_cpu():
    """Ollama embedder on a CPU-only machine keeps the conservative batch."""
    with (
        patch("src.core.chunking.EMBEDDING_BATCH_SIZE", "auto"),
        patch("src.core.chunking._is_ollama_embedder", return_value=True),
        patch("torch.cuda.is_available", return_value=False),
        patch("src.core.chunking.EMBEDDING_DEVICE", "auto"),
        patch("src.core.chunking.os.cpu_count", return_value=8),
    ):
        assert _get_optimal_batch_size(MagicMock()) == 8


def test_is_ollama_embedder():
    """Detector recognizes real OllamaEmbeddings instances."""
    from langchain_ollama import OllamaEmbeddings

    assert _is_ollama_embedder(OllamaEmbeddings(model="test-embedding")) is True
    assert _is_ollama_embedder(MagicMock()) is False


def test_postprocess_metadata_inheritance():
    """Metadata annotation: chunk_index, is_content, is_reference, is_anchor."""
    doc1 = create_mock_document(
        content="Normal content about AI.", metadata={"page": 1}
    )
    doc2 = create_mock_document(content="More content about ML.", metadata={"page": 1})

    _postprocess_metadata([doc1, doc2])

    assert doc1.metadata["chunk_index"] == 0
    assert doc2.metadata["chunk_index"] == 1
    assert doc1.metadata["is_content"] is True
    assert doc2.metadata["is_content"] is True
    assert doc1.metadata["is_reference"] is False
    assert doc2.metadata["is_reference"] is False


def test_postprocess_metadata_reference_detection():
    """Detection of reference sections."""
    # Test English keyword
    doc_en = create_mock_document(content="## References\n[1] source")
    _postprocess_metadata([doc_en])
    assert doc_en.metadata["is_reference"] is True
    assert doc_en.metadata["is_content"] is False

    # Test reference section spans multiple docs
    docs = [
        create_mock_document(content="## References\n[1] source"),
        create_mock_document(content="Another reference entry"),
    ]
    _postprocess_metadata(docs)
    assert docs[0].metadata["is_reference"] is True
    assert docs[1].metadata["is_reference"] is True

    # Test non-reference content
    doc_normal = create_mock_document(content="## Appendix\nNext section")
    _postprocess_metadata([doc_normal])
    assert doc_normal.metadata["is_reference"] is False
    assert doc_normal.metadata["is_content"] is True


def test_postprocess_metadata_noise_detection():
    """Detection of noise (DOI, etc.)."""
    doc_noise = create_mock_document(
        content="This is a DOI: 10.1000/123456 and another DOI: 10.1001/789012 and a third DOI: 10.1002/345678"
    )
    _postprocess_metadata([doc_noise])
    assert doc_noise.metadata["is_content"] is False

    doc_comma = create_mock_document(
        content="a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t, u, v, w, x, y, z, 1, 2, 3"
    )
    _postprocess_metadata([doc_comma])
    assert doc_comma.metadata["is_content"] is False
