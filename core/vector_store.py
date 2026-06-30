"""
ChromaDB vector store operations.

Handles creation, document ingestion, deletion, and metadata
queries of the persistent local ChromaDB vector store.

All mutating operations (add, delete) guard against common
error conditions and log results at appropriate levels.
Read-only operations (list, count) always return safe defaults
on failure rather than raising exceptions.
"""

import logging
from typing import List

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from config.settings import CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIR
from core.embedder import get_embedding_function
from core.bm25_store import invalidate_bm25_cache

logger = logging.getLogger(__name__)


def get_vector_store() -> Chroma:
    """
    Get or create the persistent ChromaDB vector store.
    """
    embedding_fn = get_embedding_function()

    store = Chroma(
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embedding_fn,
        collection_name=CHROMA_COLLECTION_NAME,
    )

    logger.info(
        "Vector store connected: collection='%s' path='%s'",
        CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIR,
    )
    return store


def add_documents(docs: List[Document], store: Chroma) -> int:
    """
    Add document chunks to the vector store.
    """
    if not docs:
        return 0

    filename = docs[0].metadata.get("source", "unknown")

    # Duplicate guard: check if paper is already indexed
    existing = list_papers(store)
    if filename in existing:
        logger.warning(
            "Paper '%s' already in vector store — skipping ingestion",
            filename,
        )
        return 0

    try:
        store.add_documents(docs)
        invalidate_bm25_cache()
        logger.info(
            "Added %d chunks for paper '%s' to vector store",
            len(docs), filename,
        )
        return len(docs)
    except Exception as e:
        logger.error("Failed to add documents for paper '%s': %s", filename, e)
        return 0


def delete_paper(filename: str, store: Chroma) -> bool:
    """
    Delete all vector store chunks belonging to a specific paper.
    """
    try:
        store._collection.delete(where={"source": filename})
        invalidate_bm25_cache()
        logger.info(
            "Deleted all chunks for paper '%s' from vector store", filename
        )
        return True
    except Exception as e:
        logger.error(
            "Failed to delete paper '%s' from vector store: %s", filename, e
        )
        return False


def list_papers(store: Chroma) -> List[str]:
    """
    List all unique paper filenames currently in the vector store.

    Fetches only metadata from ChromaDB (no embeddings returned)
    and extracts the unique "source" values using a set comprehension.

    Args:
        store: Active Chroma vector store instance.

    Returns:
        Alphabetically sorted list of unique source filenames.
        Returns an empty list if the store is empty or on any error.
    """
    try:
        result = store._collection.get(include=["metadatas"])
        metadatas = result.get("metadatas", [])

        if not metadatas:
            return []

        # Deduplicate via set comprehension, filtering empty/None values
        sources = {
            m.get("source", "")
            for m in metadatas
            if m.get("source")
        }
        papers = sorted(list(sources))
        logger.debug("Listed %d unique papers in vector store", len(papers))
        return papers
    except Exception as e:
        logger.error("Failed to list papers from vector store: %s", e)
        return []


def get_paper_chunk_count(filename: str, store: Chroma) -> int:
    """
    Count the number of stored chunks for a specific paper.

    Useful for displaying ingestion statistics in the UI without
    performing an expensive full collection scan.

    Args:
        filename : Source filename whose chunks to count (e.g. "paper.pdf").
        store    : Active Chroma vector store instance.

    Returns:
        Integer count of stored chunks for the given paper.
        Returns 0 if the paper is not found or on any error.
    """
    try:
        result = store._collection.get(
            where={"source": filename},
            include=["metadatas"],
        )
        count = len(result.get("metadatas", []))
        logger.debug("Paper '%s' has %d chunks in vector store", filename, count)
        return count
    except Exception as e:
        logger.error(
            "Failed to count chunks for '%s': %s", filename, e
        )
        return 0
