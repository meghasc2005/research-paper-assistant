"""
Citation formatting utilities.

Converts retrieved LangChain Document chunks into structured
citation objects for display in the Streamlit UI.

Citation schema (6 fields per Master Context Section 8):
    source           : str          — source PDF filename
    page             : int          — 1-indexed page number
    snippet          : str          — first 200 chars of chunk text
    chunk_index      : int          — chunk position in document
    similarity_score : float | None — cosine similarity from vector search
    confidence       : str          — "High" | "Medium" | "Low"

Confidence thresholds:
    similarity_score >= 0.75  → "High"
    similarity_score >= 0.50  → "Medium"
    similarity_score <  0.50  → "Low"
    similarity_score is None  → "Medium" (default when unavailable)
"""

import logging
from typing import List, Optional

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# ── Constants
SNIPPET_MAX_LENGTH = 200

# Confidence thresholds (Master Context Section 8)
CONFIDENCE_HIGH_THRESHOLD   = 0.75
CONFIDENCE_MEDIUM_THRESHOLD = 0.50


def _compute_confidence(score: Optional[float], coverage: Optional[float] = None) -> str:
    """
    Map similarity score and optional context coverage to a human-readable confidence label.
    """
    if score is None:
        return "Medium"
    
    effective_score = float(score)
    if coverage is not None:
        effective_score = 0.8 * effective_score + 0.2 * float(coverage)

    if effective_score >= CONFIDENCE_HIGH_THRESHOLD:
        return "High"
    if effective_score >= CONFIDENCE_MEDIUM_THRESHOLD:
        return "Medium"
    return "Low"


def format_citations(
    chunks: List[Document],
    similarity_scores: Optional[List[float]] = None,
    query: Optional[str] = None,
) -> List[dict]:
    """
    Convert retrieved chunks into structured citation objects with section metadata and multi-factor confidence.
    """
    if not chunks:
        return []

    seen: set = set()
    citations: List[dict] = []

    # Calculate query coverage across all chunks if query provided
    coverage = None
    if query:
        q_terms = set(query.lower().split())
        all_text = " ".join(c.page_content.lower() for c in chunks)
        if q_terms:
            matched = sum(1 for t in q_terms if t in all_text)
            coverage = matched / len(q_terms)

    for i, chunk in enumerate(chunks):
        source      = chunk.metadata.get("source", "Unknown")
        page        = chunk.metadata.get("page", 0)
        section     = chunk.metadata.get("section", "General")
        chunk_index = chunk.metadata.get("chunk_index", i)

        # Deduplicate by (source, page)
        key = (source, page)
        if key in seen:
            continue
        seen.add(key)

        score: Optional[float] = None
        if similarity_scores and i < len(similarity_scores):
            score = similarity_scores[i]

        snippet = chunk.page_content[:SNIPPET_MAX_LENGTH]
        if len(chunk.page_content) > SNIPPET_MAX_LENGTH:
            snippet += "..."

        citations.append({
            "source":           source,
            "page":             page,
            "section":          section,
            "snippet":          snippet,
            "chunk_index":      chunk_index,
            "similarity_score": score,
            "confidence":       _compute_confidence(score, coverage),
        })

    citations.sort(key=lambda c: (c["source"], c["page"]))

    logger.debug(
        "Formatted %d citations from %d chunks",
        len(citations), len(chunks),
    )
    return citations


def format_citation_display(citation: dict) -> str:
    """Format a single citation for compact inline display text."""
    sec = citation.get("section", "")
    sec_str = f" ({sec})" if sec and sec != "General" else ""
    return f"📄 {citation['source']} — Page {citation['page']}{sec_str}"


def get_confidence_emoji(confidence: str) -> str:
    """Return a coloured circle emoji corresponding to a confidence label."""
    mapping = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}
    return mapping.get(confidence, "🟡")


def build_context_string(chunks: List[Document]) -> str:
    """
    Build the context string injected into the LLM prompt, including source, page, and section headers.
    """
    if not chunks:
        return ""

    parts: List[str] = []
    for chunk in chunks:
        source = chunk.metadata.get("source", "Unknown")
        page   = chunk.metadata.get("page", "?")
        section = chunk.metadata.get("section", "")
        
        header = f"[Source: {source}, Page {page}]"
        if section and section != "Header":
            header += f" [Section: {section}]"
        parts.append(f"{header}\n{chunk.page_content}\n---")

    return "\n\n".join(parts)
