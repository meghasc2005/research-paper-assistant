"""
BM25 Index caching and hybrid retrieval support.
Lazily builds and caches an in-memory BM25 index from ChromaDB chunks.
"""

import logging
import re
from typing import List, Optional, Tuple

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

# Cached tuple: (BM25Okapi instance, List[Document], collection count)
_bm25_cache: Optional[Tuple[BM25Okapi, List[Document], int]] = None


def _tokenize(text: str) -> List[str]:
    """Simple alphanumeric lowercase tokenization for BM25."""
    return re.findall(r'\w+', text.lower())


def invalidate_bm25_cache() -> None:
    """Invalidate cached BM25 index when documents are added or deleted."""
    global _bm25_cache
    _bm25_cache = None
    logger.debug("BM25 cache invalidated.")


def get_bm25_index(store) -> Tuple[BM25Okapi, List[Document]]:
    """Get or refresh the cached BM25 index from ChromaDB documents."""
    global _bm25_cache

    try:
        count = store._collection.count()
    except Exception as e:
        logger.error("Failed to get Chroma collection count: %s", e)
        count = 0

    if _bm25_cache is not None and _bm25_cache[2] == count and count > 0:
        return _bm25_cache[0], _bm25_cache[1]

    logger.info("Building/Refreshing BM25 index for %d chunks...", count)
    try:
        result = store._collection.get(include=["documents", "metadatas"])
        texts = result.get("documents", [])
        metas = result.get("metadatas", [])
    except Exception as e:
        logger.error("Failed to fetch documents for BM25: %s", e)
        texts, metas = [], []

    docs = []
    tokenized_corpus = []
    for txt, m in zip(texts, metas):
        if txt:
            docs.append(Document(page_content=txt, metadata=m or {}))
            tokenized_corpus.append(_tokenize(txt))

    if not tokenized_corpus:
        bm25 = BM25Okapi([["empty"]])
    else:
        bm25 = BM25Okapi(tokenized_corpus)

    _bm25_cache = (bm25, docs, count)
    return bm25, docs


def bm25_search(
    query: str,
    store,
    k: int = 20,
    filter_source: Optional[str] = None,
) -> List[Document]:
    """Search top k chunks using BM25 exact keyword matching."""
    bm25, docs = get_bm25_index(store)
    if not docs:
        return []

    tokens = _tokenize(query)
    if not tokens:
        return []

    scores = bm25.get_scores(tokens)

    scored_docs = []
    for doc, sc in zip(docs, scores):
        if filter_source and doc.metadata.get("source") != filter_source:
            continue
        if sc > 0:
            scored_docs.append((doc, sc))

    scored_docs.sort(key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in scored_docs[:k]]
