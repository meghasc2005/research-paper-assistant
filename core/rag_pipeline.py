"""
Main RAG pipeline orchestrator.

Coordinates all PDF ingestion and question-answering flows by
connecting the core modules in the correct sequence:

    Ingestion:  pdf_processor → vector_store
    Query:      retriever (with scores) → llm_chain → citation_formatter
    Comparison: retriever (per-paper) → llm_chain → citation_formatter

All public functions return structured dicts with a "status" field
so the Streamlit UI can branch on outcome without catching exceptions.
"""

import logging
import os
from typing import Optional

from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM

from core.llm_chain import answer_comparison, answer_question, get_llm
from core.pdf_processor import (
    chunk_documents,
    get_pdf_info,
    load_pdf,
    save_uploaded_file,
)
from core.retriever import (
    retrieve_chunks_with_scores,
    retrieve_for_comparison,
    retrieve_for_comparison_with_scores,
)
from core.vector_store import (
    add_documents,
    delete_paper,
    get_paper_chunk_count,
    get_vector_store,
    list_papers,
)
from utils.citation_formatter import format_citations

logger = logging.getLogger(__name__)


def ingest_paper(file_path: str, store: Chroma) -> dict:
    """
    Run the complete ingestion pipeline for a single PDF file.

    Pipeline steps:
        1. load_pdf()         — PyMuPDF text extraction (page-by-page)
        2. chunk_documents()  — RecursiveCharacterTextSplitter
        3. add_documents()    — embed + persist to ChromaDB
                                (skips if paper already indexed)

    Args:
        file_path : Absolute path to the PDF file on disk.
        store     : Active Chroma vector store instance.

    Returns:
        Result dict with keys:
            filename     (str)  — basename of the processed PDF
            chunks_added (int)  — number of chunks stored (0 if duplicate)
            pages        (int)  — total pages in PDF (0 on error)
            status       (str)  — "success" | "already_exists" | "error"
            message      (str)  — human-readable outcome description
    """
    filename = os.path.basename(file_path)
    logger.info("Starting ingestion pipeline for '%s'", filename)

    try:
        # Step 1: Load and extract text from PDF
        documents = load_pdf(file_path)

        # Step 2: Split into overlapping chunks
        chunks = chunk_documents(documents)

        # Step 3: Embed and store in ChromaDB (handles duplicate guard)
        added = add_documents(chunks, store)

        # Handle duplicate paper case
        if added == 0:
            logger.info(
                "Paper '%s' already indexed — skipping", filename
            )
            return {
                "filename":     filename,
                "chunks_added": 0,
                "pages":        0,
                "status":       "already_exists",
                "message":      "Paper already uploaded and indexed.",
            }

        # Collect page count from last document's metadata
        pages = documents[-1].metadata.get("total_pages", len(documents))

        logger.info(
            "Ingestion complete: '%s' → %d chunks from %d pages",
            filename, added, pages,
        )
        return {
            "filename":     filename,
            "chunks_added": added,
            "pages":        pages,
            "status":       "success",
            "message":      (
                f"Successfully indexed {added} chunks from {pages} pages."
            ),
        }

    except FileNotFoundError as e:
        logger.error("File not found during ingestion: %s", e)
        return {
            "filename":     filename,
            "chunks_added": 0,
            "pages":        0,
            "status":       "error",
            "message":      f"File not found: {file_path}",
        }

    except ValueError as e:
        # Raised by load_pdf() for image-only / unreadable PDFs
        logger.error("PDF text extraction failed for '%s': %s", filename, e)
        return {
            "filename":     filename,
            "chunks_added": 0,
            "pages":        0,
            "status":       "error",
            "message":      str(e),
        }

    except Exception as e:
        logger.error(
            "Unexpected error during ingestion of '%s': %s", filename, e,
            exc_info=True,
        )
        return {
            "filename":     filename,
            "chunks_added": 0,
            "pages":        0,
            "status":       "error",
            "message":      f"Ingestion failed: {str(e)}",
        }


def query_papers(
    question: str,
    store: Chroma,
    llm: OllamaLLM,
    filter_source: Optional[str] = None,
) -> dict:
    """
    Run the full Q&A query pipeline against indexed papers.

    Pipeline steps:
        1. list_papers()                  — guard: ensure papers exist
        2. retrieve_chunks_with_scores()  — similarity search + L2→sim conversion
        3. answer_question()              — LLM generation with context
        4. format_citations()             — 6-field citation objects with confidence

    Using retrieve_chunks_with_scores() (not retrieve_chunks()) ensures
    similarity scores flow through to format_citations(), enabling
    High / Medium / Low confidence badges in the UI.

    Args:
        question      : User's natural language question.
        store         : Active Chroma vector store instance.
        llm           : Active OllamaLLM instance.
        filter_source : Optional filename to restrict search to a single paper.

    Returns:
        Result dict with keys:
            answer      (str)       — LLM-generated answer
            sources     (List[dict])— 6-field citation objects
            chunks_used (int)       — number of chunks passed to LLM
            status      (str)       — "success" | "no_papers" | "error"
    """
    try:
        # Guard: ensure at least one paper has been indexed
        papers = list_papers(store)
        if not papers:
            logger.warning("query_papers called but no papers in vector store")
            return {
                "answer": (
                    "No papers have been uploaded yet. "
                    "Please upload at least one PDF using the sidebar."
                ),
                "sources":     [],
                "chunks_used": 0,
                "status":      "no_papers",
            }

        # Retrieve chunks WITH similarity scores for confidence labels
        chunks, scores = retrieve_chunks_with_scores(
            question, store, filter_source=filter_source
        )

        # Generate grounded answer via LLM
        answer = answer_question(question, chunks, llm)

        # Build citation objects with confidence scoring
        sources = format_citations(chunks, similarity_scores=scores, query=question)

        logger.info(
            "Query pipeline complete: %d chunks used, %d citations built",
            len(chunks), len(sources),
        )
        return {
            "answer":      answer,
            "sources":     sources,
            "chunks_used": len(chunks),
            "status":      "success",
        }

    except Exception as e:
        logger.error("query_papers pipeline failed: %s", e, exc_info=True)
        return {
            "answer":      f"An error occurred: {str(e)}",
            "sources":     [],
            "chunks_used": 0,
            "status":      "error",
        }


def compare_papers(
    question: str,
    source_a: str,
    source_b: str,
    store: Chroma,
    llm: OllamaLLM,
) -> dict:
    """
    Compare two specific papers on a given question.
    """
    try:
        logger.info(
            "Starting comparison pipeline: '%s' vs '%s'",
            source_a, source_b,
        )

        # Retrieve chunks with scores from each paper independently
        (chunks_a, scores_a), (chunks_b, scores_b) = retrieve_for_comparison_with_scores(
            question, store, source_a, source_b
        )

        # Generate structured comparative answer
        answer = answer_comparison(
            question, chunks_a, chunks_b, source_a, source_b, llm
        )

        sources_a = format_citations(chunks_a, similarity_scores=scores_a, query=question)
        sources_b = format_citations(chunks_b, similarity_scores=scores_b, query=question)

        logger.info(
            "Comparison pipeline complete: %d + %d citations",
            len(sources_a), len(sources_b),
        )
        return {
            "answer":    answer,
            "sources_a": sources_a,
            "sources_b": sources_b,
            "status":    "success",
        }

    except Exception as e:
        logger.error(
            "compare_papers pipeline failed: %s", e, exc_info=True
        )
        return {
            "answer":    f"Comparison failed: {str(e)}",
            "sources_a": [],
            "sources_b": [],
            "status":    "error",
        }
