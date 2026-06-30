"""Tests for citation formatting and confidence scoring."""

import pytest
from langchain_core.documents import Document

from utils.citation_formatter import (
    _compute_confidence,
    build_context_string,
    format_citations,
    get_confidence_emoji,
)


def _make_doc(
    source="paper.pdf",
    page=1,
    chunk_index=0,
    content="Sample text about machine learning research. " * 5,
):
    """Helper: create a Document with standard test metadata."""
    return Document(
        page_content=content,
        metadata={"source": source, "page": page, "chunk_index": chunk_index},
    )


# ── _compute_confidence tests ──────────────────────────────────────

def test_confidence_high_for_high_score():
    assert _compute_confidence(0.80) == "High"


def test_confidence_medium_for_mid_score():
    assert _compute_confidence(0.60) == "Medium"


def test_confidence_low_for_low_score():
    assert _compute_confidence(0.30) == "Low"


def test_confidence_medium_for_none_score():
    assert _compute_confidence(None) == "Medium"


def test_confidence_boundary_high():
    # Exactly 0.75 should be "High"
    assert _compute_confidence(0.75) == "High"


def test_confidence_boundary_medium():
    # Exactly 0.50 should be "Medium"
    assert _compute_confidence(0.50) == "Medium"


# ── get_confidence_emoji tests ─────────────────────────────────────

def test_confidence_emoji_high():
    assert get_confidence_emoji("High") == "🟢"


def test_confidence_emoji_medium():
    assert get_confidence_emoji("Medium") == "🟡"


def test_confidence_emoji_low():
    assert get_confidence_emoji("Low") == "🔴"


def test_confidence_emoji_unknown_defaults_to_medium():
    assert get_confidence_emoji("Unknown") == "🟡"


# ── format_citations tests ─────────────────────────────────────────

def test_format_citations_returns_6_fields():
    docs = [_make_doc()]
    result = format_citations(docs)
    assert len(result) == 1
    citation = result[0]
    assert "source"           in citation
    assert "page"             in citation
    assert "snippet"          in citation
    assert "chunk_index"      in citation
    assert "similarity_score" in citation
    assert "confidence"       in citation


def test_format_citations_deduplicates_same_page():
    docs = [_make_doc(page=3), _make_doc(page=3)]
    result = format_citations(docs)
    assert len(result) == 1


def test_format_citations_sorts_by_source_then_page():
    docs = [
        _make_doc(source="b.pdf", page=2),
        _make_doc(source="a.pdf", page=5),
        _make_doc(source="a.pdf", page=1),
    ]
    result = format_citations(docs)
    assert result[0]["source"] == "a.pdf"
    assert result[0]["page"]   == 1
    assert result[1]["page"]   == 5
    assert result[2]["source"] == "b.pdf"


def test_format_citations_truncates_long_snippet():
    long_content = "A" * 500
    docs = [
        Document(
            page_content=long_content,
            metadata={"source": "p.pdf", "page": 1, "chunk_index": 0},
        )
    ]
    result = format_citations(docs)
    # 200 chars + "..." = 203 max
    assert len(result[0]["snippet"]) <= 203


def test_format_citations_with_scores():
    docs = [_make_doc()]
    result = format_citations(docs, similarity_scores=[0.82])
    assert result[0]["similarity_score"] == 0.82
    assert result[0]["confidence"] == "High"


def test_format_citations_empty_input():
    result = format_citations([])
    assert result == []


# ── build_context_string tests ─────────────────────────────────────

def test_build_context_string_includes_source_header():
    docs = [_make_doc(source="paper.pdf", page=3)]
    result = build_context_string(docs)
    assert "[Source: paper.pdf, Page 3]" in result


def test_build_context_string_empty_returns_empty_string():
    result = build_context_string([])
    assert result == ""


def test_build_context_string_separates_chunks():
    docs = [_make_doc(page=1), _make_doc(page=2)]
    result = build_context_string(docs)
    assert "---" in result
