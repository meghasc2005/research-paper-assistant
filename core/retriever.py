"""
Similarity and keyword hybrid retrieval from ChromaDB and BM25.

Provides chunk retrieval for three query modes:
    - All-paper search     : retrieve_chunks() with no filter
    - Single-paper search  : retrieve_chunks() with filter_source
    - Comparison mode      : retrieve_for_comparison() (two papers)

Integrates Query Understanding, Query Expansion, Hybrid Retrieval,
Metadata-aware Boosting, Cross-Encoder Reranking, and Context Compression.
"""

import logging
import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from config.settings import TOP_K_RESULTS
from core.bm25_store import bm25_search
from core.query_engine import analyze_query, get_query_intent_and_format

logger = logging.getLogger(__name__)

_reranker_instance: Optional[Any] = None


def get_reranker() -> Any:
    """Lazy-load and return the singleton CrossEncoder reranker."""
    global _reranker_instance
    if _reranker_instance is None:
        try:
            from sentence_transformers import CrossEncoder
            logger.info("Loading cross-encoder reranker model mixedbread-ai/mxbai-rerank-base-v1...")
            _reranker_instance = CrossEncoder("mixedbread-ai/mxbai-rerank-base-v1", max_length=512)
            logger.info("Reranker model loaded successfully.")
        except Exception as e:
            logger.error("Failed to load cross-encoder reranker: %s", e)
            raise
    return _reranker_instance


def _jaccard_similarity(text1: str, text2: str) -> float:
    set1 = set(text1.lower().split())
    set2 = set(text2.lower().split())
    if not set1 or not set2:
        return 0.0
    return len(set1.intersection(set2)) / len(set1.union(set2))


def _compress_context(
    candidates: List[Document], scores: List[float], max_chunks: int
) -> Tuple[List[Document], List[float]]:
    """Remove low information and highly overlapping chunks."""
    compressed_docs = []
    compressed_scores = []

    for doc, sc in zip(candidates, scores):
        content = doc.page_content.strip()
        # Filter out very short low-information chunks
        if len(content) < 60:
            continue

        # Check overlap with already selected higher-ranked chunks
        is_redundant = False
        for selected in compressed_docs:
            if _jaccard_similarity(content, selected.page_content) > 0.75 or content in selected.page_content:
                is_redundant = True
                break

        if not is_redundant:
            compressed_docs.append(doc)
            compressed_scores.append(sc)

        if len(compressed_docs) >= max_chunks:
            break

    return compressed_docs, compressed_scores


def _apply_metadata_boosting(
    query_category: str,
    candidates: List[Document],
    scores: List[float],
    prioritized_sections: Optional[List[str]] = None,
    query: str = "",
) -> List[float]:
    """Boost scores based on match between query intent and chunk section metadata."""
    boosted_scores = []
    q_lower = query.lower()

    fig_match = re.search(r'\b(?:figure|fig\.?)\s*(\d+)\b', q_lower)
    tab_match = re.search(r'\btable\s*(\d+)\b', q_lower)
    target_fig = fig_match.group(1) if fig_match else None
    target_tab = tab_match.group(1) if tab_match else None

    for doc, sc in zip(candidates, scores):
        sec = doc.metadata.get("section", "")
        boost = 1.0

        if target_fig and str(doc.metadata.get("figure_number")) == target_fig:
            boost = 1.5
        elif target_tab and str(doc.metadata.get("table_number")) == target_tab:
            boost = 1.5
        elif re.search(r'\b(figure|diagram|architecture|table|chart|graph)\b', q_lower):
            if sec in ("Figure", "Table") or doc.metadata.get("figure_number") or doc.metadata.get("table_number"):
                boost = 1.35
            elif prioritized_sections and any(p.lower() in sec.lower() or sec.lower() in p.lower() for p in prioritized_sections):
                boost = 1.25
        elif prioritized_sections and sec:
            if any(p.lower() in sec.lower() or sec.lower() in p.lower() for p in prioritized_sections):
                boost = 1.25
        elif query_category in ("Summary", "Contribution", "Architecture", "Methodology"):
            if sec in ("Abstract", "Introduction", "Methodology", "Architecture", "Conclusion"):
                boost = 1.15
        elif query_category in ("Evaluation",):
            if sec in ("Experiments", "Results", "Evaluation"):
                boost = 1.15

        boosted_scores.append(min(1.0, round(sc * boost, 4)))
    return boosted_scores


def _merge_adjacent_table_chunks(
    docs: List[Document], scores: List[float]
) -> Tuple[List[Document], List[float]]:
    """If a table spans multiple chunks, merge adjacent table chunks before sending to LLM."""
    if not docs:
        return [], []
    merged_docs = []
    merged_scores = []
    skip_indices = set()

    for i, (doc, sc) in enumerate(zip(docs, scores)):
        if i in skip_indices:
            continue
        sec = doc.metadata.get("section", "")
        tnum = doc.metadata.get("table_number")
        if sec == "Table" or tnum:
            curr_doc = doc
            curr_sc = sc
            for j in range(i + 1, len(docs)):
                if j in skip_indices:
                    continue
                next_doc = docs[j]
                next_sec = next_doc.metadata.get("section", "")
                next_tnum = next_doc.metadata.get("table_number")
                idx1 = curr_doc.metadata.get("chunk_index", -10)
                idx2 = next_doc.metadata.get("chunk_index", -20)
                if (curr_doc.metadata.get("source") == next_doc.metadata.get("source")) and (
                    (tnum and next_tnum and tnum == next_tnum)
                    or (abs(idx1 - idx2) == 1 and (next_sec == "Table" or sec == "Table"))
                ):
                    if idx1 <= idx2:
                        combined_content = curr_doc.page_content + "\n\n" + next_doc.page_content
                    else:
                        combined_content = next_doc.page_content + "\n\n" + curr_doc.page_content
                    meta = curr_doc.metadata.copy()
                    curr_doc = Document(page_content=combined_content, metadata=meta)
                    curr_sc = max(curr_sc, scores[j])
                    skip_indices.add(j)
            merged_docs.append(curr_doc)
            merged_scores.append(curr_sc)
        else:
            merged_docs.append(doc)
            merged_scores.append(sc)
    return merged_docs, merged_scores


def _rerank_documents(
    query: str,
    candidates: List[Document],
    k: int,
    scores_map: Optional[Dict[str, float]] = None,
) -> Tuple[List[Document], List[float]]:
    """Helper to rerank candidates against user query using cross-encoder."""
    if not candidates:
        return [], []

    try:
        reranker = get_reranker()
        pairs = [(query, doc.page_content) for doc in candidates]
        rerank_scores = reranker.predict(pairs)

        ranked = sorted(
            zip(candidates, rerank_scores), key=lambda x: x[1], reverse=True
        )

        # Convert logits to probability score if scores_map not available or blend
        candidate_docs = [doc for doc, _ in ranked]
        raw_logits = [sc for _, sc in ranked]

        sim_scores = []
        for doc, logit in zip(candidate_docs, raw_logits):
            sigmoid_sc = round(1 / (1 + math.exp(-float(logit))), 4)
            vec_sc = scores_map.get(doc.page_content, 0.5) if scores_map else 0.5
            # Blend reranker confidence with retrieval score
            blended = round(0.7 * sigmoid_sc + 0.3 * vec_sc, 4)
            sim_scores.append(blended)

        return candidate_docs, sim_scores
    except Exception as e:
        logger.error("Reranking failed (%s), falling back to vector scores", e)
        sim_scores = [scores_map.get(doc.page_content, 0.5) if scores_map else 0.5 for doc in candidates]
        return candidates, sim_scores


def retrieve_chunks_with_scores(
    query: str,
    store: Chroma,
    filter_source: Optional[str] = None,
    k: int = TOP_K_RESULTS,
) -> Tuple[List[Document], List[float]]:
    """
    Retrieve chunks alongside their normalised similarity scores using Hybrid Search.
    Performs a two-pass fallback if initial confidence is low.
    """
    try:
        # Step 1: Query Understanding & Expansion
        intent_info = get_query_intent_and_format(query)
        query_category = intent_info["category"]
        expanded_query = intent_info["expanded_query"]
        prioritized_sections = intent_info["prioritized_sections"]
        logger.debug("Query category: '%s', expanded query: '%s'", query_category, expanded_query[:60])

        fetch_k = 25
        # Step 2: Vector Search (Top 25)
        search_kwargs = {"k": fetch_k}
        if filter_source:
            search_kwargs["filter"] = {"source": filter_source}

        vec_results = store.similarity_search_with_score(expanded_query, **search_kwargs)
        
        score_map: Dict[str, float] = {}
        merged_candidates: List[Document] = []
        seen_content: Set[str] = set()

        for doc, raw_dist in vec_results:
            content = doc.page_content
            if content not in seen_content:
                seen_content.add(content)
                merged_candidates.append(doc)
                score_map[content] = round(1 / (1 + float(raw_dist)), 4)

        # Step 3: BM25 Search (Top 25)
        bm25_docs = bm25_search(expanded_query, store, k=fetch_k, filter_source=filter_source)
        for doc in bm25_docs:
            content = doc.page_content
            if content not in seen_content:
                seen_content.add(content)
                merged_candidates.append(doc)
                score_map[content] = 0.55  # Default baseline score for BM25-only matches

        if not merged_candidates:
            return [], []

        logger.info(
            "Hybrid search merged %d unique candidates (filter=%s)",
            len(merged_candidates), filter_source or "none",
        )

        # Step 4: Cross-Encoder Reranking
        reranked_docs, reranked_scores = _rerank_documents(
            query, merged_candidates, k=len(merged_candidates), scores_map=score_map
        )

        # Step 5: Section-Aware Metadata Boosting
        boosted_scores = _apply_metadata_boosting(query_category, reranked_docs, reranked_scores, prioritized_sections, query=query)

        # Re-sort by boosted scores
        resorted = sorted(zip(reranked_docs, boosted_scores), key=lambda x: x[1], reverse=True)
        resorted_docs = [d for d, _ in resorted]
        resorted_scores = [s for _, s in resorted]

        # Step 6: Context Compression & Top K Slice
        final_docs, final_scores = _compress_context(resorted_docs, resorted_scores, max_chunks=k)

        # Step 7: Self-Validation & Two-Pass Fallback (Requirement 4 & 13)
        if not final_docs or (final_scores and max(final_scores) < 0.48):
            logger.info("Low initial confidence (max score < 0.48 or empty). Triggering Fallback Pass 2...")
            fallback_k = max(30, k * 3)
            fallback_query = f"{query} section title figure caption table caption appendix"
            fallback_vecs = store.similarity_search_with_score(fallback_query, k=fallback_k, **({"filter": {"source": filter_source}} if filter_source else {}))
            fallback_bm25 = bm25_search(fallback_query, store, k=fallback_k, filter_source=filter_source)
            
            fb_seen = set()
            fb_candidates = []
            fb_score_map = {}
            for doc, raw_dist in fallback_vecs:
                if doc.page_content not in fb_seen:
                    fb_seen.add(doc.page_content)
                    fb_candidates.append(doc)
                    fb_score_map[doc.page_content] = round(1 / (1 + float(raw_dist)), 4)
            for doc in fallback_bm25:
                if doc.page_content not in fb_seen:
                    fb_seen.add(doc.page_content)
                    fb_candidates.append(doc)
                    fb_score_map[doc.page_content] = 0.55
            
            if fb_candidates:
                fb_docs, fb_scores = _rerank_documents(query, fb_candidates, k=k, scores_map=fb_score_map)
                final_docs, final_scores = fb_docs[:k], fb_scores[:k]

        # Merge adjacent table chunks if any table spans across chunks
        final_docs, final_scores = _merge_adjacent_table_chunks(final_docs, final_scores)

        # Step 8: Retrieval Confidence Verification
        if final_scores and max(final_scores) < 0.30:
            logger.warning(
                "Retrieval confidence insufficient after multi-pass search (max=%.3f < 0.30). Evidence insufficient.",
                max(final_scores)
            )
            return [], []

        logger.info(
            "Retrieved %d finalized chunks (min=%.3f, max=%.3f)",
            len(final_docs),
            min(final_scores) if final_scores else 0.0,
            max(final_scores) if final_scores else 0.0,
        )
        return final_docs, final_scores
    except Exception as e:
        logger.error("Hybrid scored retrieval failed: %s", e)
        return [], []


def retrieve_chunks(
    query: str,
    store: Chroma,
    filter_source: Optional[str] = None,
    k: int = TOP_K_RESULTS,
) -> List[Document]:
    """Retrieve the most semantically relevant chunks for a query."""
    docs, _ = retrieve_chunks_with_scores(query, store, filter_source=filter_source, k=k)
    return docs


def retrieve_for_comparison_with_scores(
    query: str,
    store: Chroma,
    source_a: str,
    source_b: str,
) -> Tuple[Tuple[List[Document], List[float]], Tuple[List[Document], List[float]]]:
    """Retrieve relevant chunks with scores from two specific papers independently (Requirement 2)."""
    logger.info("Comparison scored retrieval: paper_a='%s' vs paper_b='%s'", source_a, source_b)
    comparison_k = 7 # Requirement 2: Top 6-8 chunks per paper independently
    chunks_a, scores_a = retrieve_chunks_with_scores(query, store, filter_source=source_a, k=comparison_k)
    chunks_b, scores_b = retrieve_chunks_with_scores(query, store, filter_source=source_b, k=comparison_k)
    logger.info("Comparison retrieved: %d chunks from A, %d chunks from B", len(chunks_a), len(chunks_b))
    return (chunks_a, scores_a), (chunks_b, scores_b)


def retrieve_for_comparison(
    query: str,
    store: Chroma,
    source_a: str,
    source_b: str,
) -> Tuple[List[Document], List[Document]]:
    """Retrieve relevant chunks from two specific papers independently."""
    (chunks_a, _), (chunks_b, _) = retrieve_for_comparison_with_scores(query, store, source_a, source_b)
    return (chunks_a, chunks_b)
