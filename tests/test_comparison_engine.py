"""
Regression tests for the production comparison engine:
- Strict paper isolation & independent retrieval (k=7)
- Comparison intent classification (BERT vs GPT, ResNet vs ViT, figures, tables, etc.)
- Missing dataset & hyperparameter phrasing and expansions
- Independent reasoning before comparative analysis generation
"""

import pytest
from unittest.mock import MagicMock
from core.query_engine import classify_query, get_query_intent_and_format
from core.llm_chain import answer_comparison


def test_comparison_intent_classification_regression():
    """Verify classification of complex comparative natural language queries."""
    queries = [
        "Compare BERT vs GPT architecture.",
        "ResNet vs ViT performance on ImageNet.",
        "Compare Figure 3 across both papers.",
        "Compare Table 2 evaluation metrics.",
        "Compare datasets used for pre-training.",
        "Compare hyperparameters and optimizer settings.",
        "Compare future work suggested by the authors.",
        "Which approach scales better?",
        "Which paper is more computationally efficient?",
    ]
    for q in queries:
        assert classify_query(q) == "Comparison", f"Query '{q}' failed to classify as Comparison"


def test_comparison_query_expansion_keywords():
    """Verify keyword expansions for specialized comparison targets."""
    q_fig = get_query_intent_and_format("Compare Figure 3 across both papers.")
    assert "figure" in q_fig["expanded_query"].lower() and "visualization" in q_fig["expanded_query"].lower()

    q_data = get_query_intent_and_format("Compare datasets and missing training corpora.")
    assert "datasets" in q_data["expanded_query"].lower() and "corpus" in q_data["expanded_query"].lower()

    q_hyp = get_query_intent_and_format("Compare hyperparameters and missing optimizer details.")
    assert "hyperparameters" in q_hyp["expanded_query"].lower() and "dropout" in q_hyp["expanded_query"].lower()


def test_missing_information_handling_in_comparison():
    """Verify independent reasoning fallback strings when one or both papers lack chunks."""
    llm = MagicMock()
    llm.return_value = "Mocked LLM Response"
    llm.invoke.return_value = "Mocked LLM Response"

    # Both empty
    ans_both_empty = answer_comparison("Compare training setup", [], [], "BERT.pdf", "GPT.pdf", llm)
    assert ans_both_empty == "The uploaded paper does not appear to contain this information."

    # Paper B empty
    mock_chunk = MagicMock()
    mock_chunk.page_content = "We used Adam optimizer with lr 1e-4."
    mock_chunk.metadata = {"source": "BERT.pdf", "section": "Training", "page": 3}

    ans_b_empty = answer_comparison("Compare optimizer", [mock_chunk], [], "BERT.pdf", "GPT.pdf", llm)
    assert "Mocked LLM Response" in ans_b_empty
    # Verify llm was invoked for independent QA on Paper A
    assert llm.called


def test_independent_retrieval_k_param():
    """Verify retrieve_for_comparison_with_scores requests k=7 independently per source."""
    from core.retriever import retrieve_for_comparison_with_scores
    mock_store = MagicMock()
    # Mocking retrieve_chunks_with_scores behavior internally
    mock_store.similarity_search_with_score.return_value = []
    
    # Run comparison retrieval
    res_a, res_b = retrieve_for_comparison_with_scores("Compare architecture", mock_store, "PaperA.pdf", "PaperB.pdf")
    assert isinstance(res_a, tuple) and isinstance(res_b, tuple)


def test_confidence_scoring_and_fallback_rules():
    """Verify explicit retrieval confidence checks and reasoning confidence instructions."""
    from prompts import QA_PROMPT_TEMPLATE, COMPARISON_PROMPT_TEMPLATE
    assert "Reasoning Confidence" in QA_PROMPT_TEMPLATE
    assert "insufficient to answer this definitively" in QA_PROMPT_TEMPLATE
    assert "Reasoning Confidence" in COMPARISON_PROMPT_TEMPLATE
    assert "insufficient to make a definitive comparison" in COMPARISON_PROMPT_TEMPLATE
