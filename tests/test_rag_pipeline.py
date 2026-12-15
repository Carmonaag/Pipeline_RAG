import importlib
import sys
import types
from unittest.mock import MagicMock, patch

import pytest
from rag_pipeline import RAGPipeline


@pytest.fixture
def mock_config(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake_key")
    import config

    config.Config.GROQ_API_KEY = "fake_key"
    return config


@patch("rag_pipeline.qdrant_client.QdrantClient")
@patch("rag_pipeline.Qdrant")
@patch("rag_pipeline.FastEmbedEmbeddings")
@patch("rag_pipeline.ChatGroq")
def test_pipeline_initialization(mock_chat, mock_embed, mock_qdrant, mock_client, mock_config):
    """Testa se o pipeline inicializa corretamente com mocks."""
    pipeline = RAGPipeline()
    assert pipeline.client is not None
    assert pipeline.vector_store is not None
    assert pipeline.rag_chain is not None


@patch("document_loaders.DocumentLoaderFactory")
@patch("rag_pipeline.RecursiveCharacterTextSplitter")
def test_add_documents_rebuilds_rag_chain(mock_splitter, mock_factory, mock_config):
    """Testa que add_documents usa DocumentLoaderFactory e recria rag_chain quando clear_existing=True."""
    mock_loader = MagicMock()
    mock_loader.load.return_value = ["doc1", "doc2"]
    mock_factory.is_supported.return_value = True
    mock_factory.get_loader.return_value = mock_loader

    mock_splitter_instance = MagicMock()
    mock_splitter_instance.split_documents.return_value = ["chunk1", "chunk2"]
    mock_splitter.return_value = mock_splitter_instance

    with patch("rag_pipeline.qdrant_client.QdrantClient"), \
         patch("rag_pipeline.Qdrant"), \
         patch("rag_pipeline.FastEmbedEmbeddings"), \
         patch("rag_pipeline.ChatGroq"):
        pipeline = RAGPipeline()
        initial_chain = pipeline.rag_chain
        pipeline.add_documents(["dummy_path.txt"], clear_existing=True)

        mock_factory.is_supported.assert_called_with("dummy_path.txt")
        mock_factory.get_loader.assert_called_with("dummy_path.txt")
        pipeline.vector_store.add_documents.assert_called_with(["chunk1", "chunk2"])
        assert pipeline.rag_chain is not initial_chain


def test_sanitize_upload_filename_rejects_traversal(tmp_path):
    dummy_st = types.ModuleType("streamlit")
    dummy_st.cache_resource = lambda fn: fn
    with patch.dict(sys.modules, {"streamlit": dummy_st}):
        if "main" in sys.modules:
            importlib.reload(sys.modules["main"])
        import main

        assert main.sanitize_upload_filename("../../etc/passwd") == "passwd"
        assert main.sanitize_upload_filename(r"C:\fakepath\relatorio.pdf") == "relatorio.pdf"
        with pytest.raises(ValueError):
            main.sanitize_upload_filename("..")
        with pytest.raises(ValueError):
            main.sanitize_upload_filename("")
        resolved = main.build_safe_upload_path(str(tmp_path), "../doc.txt")
        assert resolved == (tmp_path / "doc.txt").resolve()
