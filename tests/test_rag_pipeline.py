"""Tests for RAG pipeline orchestration."""

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document


def _make_empty_store():
    """Create a mock Chroma store with no indexed papers."""
    store = MagicMock()
    store._collection.get.return_value = {"metadatas": []}
    return store


# ── ingest_paper tests ─────────────────────────────────────────────

def test_ingest_paper_returns_error_for_missing_file():
    from core.rag_pipeline import ingest_paper
    store = MagicMock()
    result = ingest_paper("/nonexistent/path/paper.pdf", store)
    assert result["status"] == "error"
    assert result["chunks_added"] == 0


# ── query_papers tests ─────────────────────────────────────────────

def test_query_papers_returns_no_papers_when_store_empty():
    from core.rag_pipeline import query_papers
    store = _make_empty_store()
    llm = MagicMock()
    with patch("core.rag_pipeline.list_papers", return_value=[]):
        result = query_papers("test question", store, llm)
    assert result["status"] == "no_papers"
    assert result["chunks_used"] == 0
    assert result["sources"] == []


def test_query_papers_returns_error_dict_on_exception():
    from core.rag_pipeline import query_papers
    store = MagicMock()
    llm = MagicMock()
    with patch(
        "core.rag_pipeline.list_papers",
        side_effect=Exception("DB down"),
    ):
        result = query_papers("question", store, llm)
    assert result["status"] == "error"
    assert "sources" in result
    assert "chunks_used" in result


# ── compare_papers tests ───────────────────────────────────────────

def test_compare_papers_returns_error_dict_on_exception():
    from core.rag_pipeline import compare_papers
    store = MagicMock()
    llm = MagicMock()
    with patch(
        "core.rag_pipeline.retrieve_for_comparison_with_scores",
        side_effect=Exception("retrieval failed"),
    ):
        result = compare_papers("question", "a.pdf", "b.pdf", store, llm)
    assert result["status"] == "error"
    assert "sources_a" in result
    assert "sources_b" in result
