"""Tests for PDF text processing utilities."""

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document

from utils.text_cleaner import (
    clean_text,
    clean_document_text,
    is_meaningful_text,
)
from core.pdf_processor import chunk_documents


# ── clean_text tests ───────────────────────────────────────────────

def test_clean_text_collapses_multiple_spaces():
    result = clean_text("hello    world   test")
    assert "  " not in result
    assert result == "hello world test"


def test_clean_text_collapses_excessive_newlines():
    result = clean_text("line1\n\n\n\n\nline2")
    assert "\n\n\n" not in result


def test_clean_text_removes_null_bytes():
    result = clean_text("hello\x00world")
    assert "\x00" not in result


def test_clean_text_handles_none_input():
    result = clean_text(None)
    assert result == ""


def test_clean_text_handles_empty_string():
    result = clean_text("")
    assert result == ""


# ── clean_document_text tests ──────────────────────────────────────

def test_clean_document_text_removes_standalone_page_numbers():
    text = "Introduction\n42\nThis paper presents"
    result = clean_document_text(text)
    lines = result.split("\n")
    assert "42" not in [line.strip() for line in lines if line.strip()]


def test_clean_document_text_removes_separator_lines():
    text = "Some content\n----\nMore content"
    result = clean_document_text(text)
    assert "----" not in result


def test_clean_document_text_removes_doi_lines():
    text = "DOI: 10.1234/paper\nAbstract: This paper"
    result = clean_document_text(text)
    assert "DOI:" not in result


# ── is_meaningful_text tests ───────────────────────────────────────

def test_is_meaningful_text_rejects_short_text():
    assert is_meaningful_text("hi") is False


def test_is_meaningful_text_rejects_numbers_only():
    assert is_meaningful_text("1234 5678 9012 3456 7890") is False


def test_is_meaningful_text_accepts_real_text():
    text = (
        "This paper presents a novel approach to transformer "
        "architectures for natural language processing tasks."
    )
    assert is_meaningful_text(text) is True


def test_is_meaningful_text_respects_custom_min_length_pass():
    text = "Short text"
    assert is_meaningful_text(text, min_length=5) is True


def test_is_meaningful_text_respects_custom_min_length_fail():
    text = "Short text"
    assert is_meaningful_text(text, min_length=100) is False


# ── chunk_documents tests ──────────────────────────────────────────

def test_chunk_documents_preserves_source_metadata():
    doc = Document(
        page_content="A" * 2000,
        metadata={
            "source": "test.pdf",
            "page": 1,
            "total_pages": 5,
            "file_path": "/tmp/test.pdf",
        },
    )
    chunks = chunk_documents([doc])
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.metadata["source"] == "test.pdf"
        assert chunk.metadata["page"] == 1


def test_chunk_documents_adds_chunk_index():
    doc = Document(
        page_content="B" * 2000,
        metadata={
            "source": "test.pdf",
            "page": 1,
            "total_pages": 1,
            "file_path": "/tmp/test.pdf",
        },
    )
    chunks = chunk_documents([doc])
    for i, chunk in enumerate(chunks):
        assert chunk.metadata["chunk_index"] == i


def test_chunk_documents_handles_empty_list():
    result = chunk_documents([])
    assert result == []
