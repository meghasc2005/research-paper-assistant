"""
Ollama embedding interface and connection health checks.

Provides the embedding function used by ChromaDB and
utilities to verify Ollama server + model availability
before attempting any AI operations.

All connection checks return bool and never raise — safe
to call at startup to display status in the Streamlit UI.
"""

import json
import logging
import urllib.error
import urllib.request
from typing import List, Optional

from langchain_ollama import OllamaEmbeddings

from config.settings import EMBEDDING_MODEL, LLM_MODEL, OLLAMA_BASE_URL

logger = logging.getLogger(__name__)


class PrefixedOllamaEmbeddings(OllamaEmbeddings):
    """
    OllamaEmbeddings wrapper that applies task-specific prefixes.

    nomic-embed-text requires task prefixes to distinguish between
    document indexing and query retrieval:
        - Documents: 'search_document: <text>'
        - Queries:   'search_query: <text>'
    """
    query_prefix: str = "search_query: "
    doc_prefix: str = "search_document: "

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        prefixed_texts = [f"{self.doc_prefix}{t}" for t in texts]
        return super().embed_documents(prefixed_texts)

    def embed_query(self, text: str) -> List[float]:
        prefixed_text = f"{self.query_prefix}{text}"
        return super().embed_query(prefixed_text)


def get_embedding_function() -> OllamaEmbeddings:
    """
    Create and return a configured Ollama embedding function.

    Uses the embedding model specified in settings (default: nomic-embed-text)
    running locally via Ollama. The returned instance is ready to be passed
    directly to ChromaDB's Chroma() constructor.

    Returns:
        Configured OllamaEmbeddings instance.

    Raises:
        ConnectionError: If the embedding function cannot be instantiated,
                         typically because Ollama is not running.
    """
    try:
        if "nomic" in EMBEDDING_MODEL.lower():
            embeddings = PrefixedOllamaEmbeddings(
                model=EMBEDDING_MODEL,
                base_url=OLLAMA_BASE_URL,
            )
        else:
            embeddings = OllamaEmbeddings(
                model=EMBEDDING_MODEL,
                base_url=OLLAMA_BASE_URL,
            )
        logger.info(
            "Embedding function ready: model=%s url=%s (prefixed=%s)",
            EMBEDDING_MODEL, OLLAMA_BASE_URL, isinstance(embeddings, PrefixedOllamaEmbeddings),
        )
        return embeddings
    except Exception as e:
        logger.error("Failed to create embedding function: %s", e)
        raise ConnectionError(
            f"Ollama not reachable at {OLLAMA_BASE_URL}. "
            "Start Ollama with: ollama serve"
        ) from e


def check_ollama_connection() -> bool:
    """
    Check whether the Ollama server is running and reachable.

    Performs a lightweight HTTP GET to the Ollama base URL.
    This is a health-check only — never raises exceptions under
    any circumstances. Safe to call at app startup.

    Returns:
        True  if Ollama responds with HTTP 200.
        False if the server is unreachable, times out, or errors.
    """
    try:
        req = urllib.request.urlopen(OLLAMA_BASE_URL, timeout=3)
        is_up = req.status == 200
        if is_up:
            logger.debug("Ollama connection check: OK (%s)", OLLAMA_BASE_URL)
        else:
            logger.warning(
                "Ollama responded with unexpected status: %d", req.status
            )
        return is_up
    except (urllib.error.URLError, OSError) as e:
        logger.warning("Ollama connection check failed: %s", e)
        return False
    except Exception as e:
        logger.warning("Ollama connection check unexpected error: %s", e)
        return False


def check_model_available(model_name: str) -> bool:
    """
    Check if a specific model is available (pulled) in Ollama.

    Queries the /api/tags endpoint which returns all locally available
    models. Strips the ":latest" or any tag suffix before comparison
    so that "llama3.2" matches "llama3.2:latest".

    Args:
        model_name: The model identifier to look for, e.g. "llama3.2"
                    or "nomic-embed-text". Tags (":latest") are optional.

    Returns:
        True  if the model exists in the local Ollama model library.
        False if not found or if the check itself fails for any reason.
    """
    try:
        url = f"{OLLAMA_BASE_URL}/api/tags"
        req = urllib.request.urlopen(url, timeout=5)
        data = json.loads(req.read().decode("utf-8"))
        models = data.get("models", [])

        # Strip tag suffix (e.g. ":latest") for comparison on both sides
        available_names = [
            m.get("name", "").split(":")[0] for m in models
        ]
        target = model_name.split(":")[0]
        found = target in available_names

        if found:
            logger.debug("Model '%s' is available in Ollama", model_name)
        else:
            logger.warning(
                "Model '%s' not found in Ollama. "
                "Pull it with: ollama pull %s",
                model_name, model_name,
            )
        return found
    except Exception as e:
        logger.warning(
            "Model availability check failed for '%s': %s", model_name, e
        )
        return False
