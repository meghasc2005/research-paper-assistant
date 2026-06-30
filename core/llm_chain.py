"""
LangChain LLM interface and prompt chain construction.

Prompt templates are imported exclusively from the prompts/ package.
No prompt strings are hardcoded here — all templates live in:
    prompts/qa_prompt.py          → QA_PROMPT_TEMPLATE
    prompts/comparison_prompt.py  → COMPARISON_PROMPT_TEMPLATE

Uses LangChain Expression Language (LCEL) pipe syntax:
    chain = prompt | llm
which keeps chain construction declarative and swappable.
"""

import logging
from typing import List

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

from config.settings import LLM_MODEL, OLLAMA_BASE_URL
from core.query_engine import get_query_intent_and_format
from prompts import COMPARISON_PROMPT_TEMPLATE, QA_PROMPT_TEMPLATE
from utils.citation_formatter import build_context_string

logger = logging.getLogger(__name__)


def get_llm() -> OllamaLLM:
    """
    Create and return a configured local LLM instance.

    Uses llama3.2 via Ollama running locally. Temperature is set
    to 0.1 to minimise hallucination and keep answers grounded
    in the provided context. num_predict caps response length
    to prevent excessively long outputs.

    Returns:
        Configured OllamaLLM instance ready for chain construction.

    Raises:
        ConnectionError: If Ollama is not running or unreachable,
                         with a human-readable message pointing to
                         the fix ("ollama serve").
    """
    try:
        llm = OllamaLLM(
            model=LLM_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=0.1,
            num_predict=1024,
        )
        logger.info(
            "LLM loaded: model=%s url=%s", LLM_MODEL, OLLAMA_BASE_URL
        )
        return llm
    except Exception as e:
        logger.error("Failed to load LLM '%s': %s", LLM_MODEL, e)
        raise ConnectionError(
            f"Could not connect to Ollama at {OLLAMA_BASE_URL}. "
            "Start Ollama with: ollama serve"
        ) from e


def answer_question(
    query: str,
    chunks: List[Document],
    llm: OllamaLLM,
) -> str:
    """
    Generate a grounded answer using retrieved chunks as context.
    Enforces structured formatting rules based on inferred query intent.
    """
    if not chunks:
        logger.warning(
            "answer_question called with no chunks for query: '%s'",
            query[:80],
        )
        return "The uploaded paper does not appear to contain this information."

    context = build_context_string(chunks)
    intent_info = get_query_intent_and_format(query)

    prompt = PromptTemplate(
        template=QA_PROMPT_TEMPLATE,
        input_variables=["context", "question", "format_instruction"],
    )
    chain = prompt | llm

    try:
        logger.info(
            "Sending query to LLM (%d context chunks, format=%s)",
            len(chunks), intent_info["category"],
        )
        result = chain.invoke({
            "context": context,
            "question": query,
            "format_instruction": intent_info["format_instruction"],
        })

        # Guard against non-string LLM output (some wrappers return dicts)
        answer = result.strip() if isinstance(result, str) else str(result).strip()

        logger.info("LLM response received (%d chars)", len(answer))
        return answer

    except Exception as e:
        logger.error("LLM inference failed for QA query: %s", e)
        return (
            "An error occurred while generating the answer. "
            "Please check that Ollama is running and try again."
        )


def answer_comparison(
    query: str,
    chunks_a: List[Document],
    chunks_b: List[Document],
    source_a: str,
    source_b: str,
    llm: OllamaLLM,
) -> str:
    """
    Generate a structured comparative analysis between two papers.

    Uses COMPARISON_PROMPT_TEMPLATE (from prompts/ package) which
    instructs the LLM to structure its response with: Paper A approach,
    Paper B approach, Key differences, and a conclusion.

    Gracefully handles cases where one or both papers yield no chunks
    by substituting a descriptive placeholder in the context.

    Args:
        query    : The user's comparison question.
        chunks_a : Retrieved chunks from paper A (may be empty).
        chunks_b : Retrieved chunks from paper B (may be empty).
        source_a : Filename of paper A — used in prompt labelling.
        source_b : Filename of paper B — used in prompt labelling.
        llm      : Active OllamaLLM instance from get_llm().

    Returns:
        Comparative analysis string from the LLM.
        Returns a friendly fallback message on inference errors.
    """
    if not chunks_a and not chunks_b:
        return "The uploaded paper does not appear to contain this information."

    # Build context strings and perform independent reasoning per paper (Requirement 1 & 15)
    if chunks_a:
        context_a = build_context_string(chunks_a)
        logger.info("Performing independent analysis for Paper A (%s)", source_a)
        analysis_a = answer_question(
            f"Extract factual details regarding '{query}' from {source_a}. Do not invent facts.",
            chunks_a,
            llm,
        )
    else:
        context_a = "Paper A does not explicitly discuss this."
        analysis_a = "Paper A does not explicitly discuss this."

    if chunks_b:
        context_b = build_context_string(chunks_b)
        logger.info("Performing independent analysis for Paper B (%s)", source_b)
        analysis_b = answer_question(
            f"Extract factual details regarding '{query}' from {source_b}. Do not invent facts.",
            chunks_b,
            llm,
        )
    else:
        context_b = "Paper B does not explicitly report this."
        analysis_b = "Paper B does not explicitly report this."

    prompt = PromptTemplate(
        template=COMPARISON_PROMPT_TEMPLATE,
        input_variables=["context_a", "context_b", "analysis_a", "analysis_b", "source_a", "source_b", "question"],
    )
    chain = prompt | llm

    try:
        logger.info(
            "Sending comparison query to LLM: '%s' vs '%s' (%d+%d chunks)",
            source_a, source_b, len(chunks_a), len(chunks_b),
        )
        result = chain.invoke({
            "context_a": context_a,
            "context_b": context_b,
            "analysis_a": analysis_a,
            "analysis_b": analysis_b,
            "source_a":  source_a,
            "source_b":  source_b,
            "question":  query,
        })

        # Guard against non-string LLM output
        answer = result.strip() if isinstance(result, str) else str(result).strip()

        logger.info("LLM comparison response received (%d chars)", len(answer))
        return answer

    except Exception as e:
        logger.error("LLM comparison inference failed: %s", e)
        return (
            "An error occurred during paper comparison. "
            "Please check that Ollama is running and try again."
        )
