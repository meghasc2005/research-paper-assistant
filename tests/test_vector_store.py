"""Tests for vector store operations."""

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document


def _make_mock_store(existing_papers=None):
    """
    Create a mock Chroma store for testing.
    Does NOT connect to real ChromaDB or Ollama.
    The _collection.get() return value is pre-seeded with
    metadata matching the provided existing_papers list.
    """
    store = MagicMock()
    papers = existing_papers or []
    metadatas = [{"source": p} for p in papers]
    store._collection.get.return_value = {"metadatas": metadatas}
    return store


# ── list_papers tests ──────────────────────────────────────────────

def test_list_papers_returns_empty_for_new_store():
    from core.vector_store import list_papers
    store = _make_mock_store([])
    result = list_papers(store)
    assert result == []


def test_list_papers_returns_sorted_unique_names():
    from core.vector_store import list_papers
    # Duplicate "z_paper.pdf" should be deduplicated; result sorted
    store = _make_mock_store(["z_paper.pdf", "a_paper.pdf", "z_paper.pdf"])
    result = list_papers(store)
    assert result == ["a_paper.pdf", "z_paper.pdf"]


# ── add_documents tests ────────────────────────────────────────────

def test_add_documents_skips_duplicate_paper():
    from core.vector_store import add_documents
    store = _make_mock_store(["existing.pdf"])
    docs = [
        Document(
            page_content="content",
            metadata={
                "source": "existing.pdf",
                "page": 1,
                "total_pages": 1,
                "chunk_index": 0,
                "file_path": "/tmp/existing.pdf",
            },
        )
    ]
    result = add_documents(docs, store)
    assert result == 0
    store.add_documents.assert_not_called()


def test_add_documents_adds_new_paper():
    from core.vector_store import add_documents
    store = _make_mock_store([])
    docs = [
        Document(
            page_content="content",
            metadata={
                "source": "new.pdf",
                "page": 1,
                "total_pages": 1,
                "chunk_index": 0,
                "file_path": "/tmp/new.pdf",
            },
        )
    ]
    result = add_documents(docs, store)
    assert result == 1
    store.add_documents.assert_called_once()


# ── delete_paper tests ─────────────────────────────────────────────

def test_delete_paper_returns_false_on_exception():
    from core.vector_store import delete_paper
    store = MagicMock()
    store._collection.delete.side_effect = Exception("DB error")
    result = delete_paper("missing.pdf", store)
    assert result is False


# ── get_paper_chunk_count tests ────────────────────────────────────

def test_get_paper_chunk_count_returns_zero_on_error():
    from core.vector_store import get_paper_chunk_count
    store = MagicMock()
    store._collection.get.side_effect = Exception("error")
    result = get_paper_chunk_count("paper.pdf", store)
    assert result == 0
