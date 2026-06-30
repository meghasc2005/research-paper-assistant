"""
Tests for production polish requirements: intent classification, automatic query rewriting,
section prioritization targets, structured formatting instructions, and fallback phrases.
"""

import pytest
from core.query_engine import get_query_intent_and_format, classify_query, expand_query


def test_single_paper_intents_and_rewriting():
    """Verify intent detection and automatic rewriting for all required single-paper test cases."""
    cases = [
        ("Explain like I'm a beginner", "Explanation", "Explain the paper in simple language using Abstract + Introduction + Conclusion."),
        ("Give a 5-point summary", "Summary", "Summarize Abstract + Introduction + Conclusion into 5 bullets."),
        ("Give a table of contributions", "Contribution", "Extract author contributions and produce markdown table innovation novelty."),
        ("What section discusses training?", "Training", "training optimization optimizer learning schedule hyperparameters epochs batch size dropout setup"),
        ("What equation defines the learning rate?", "Equations", "Search equations + optimizer + learning rate schedule formula loss."),
        ("What are the hyperparameters?", "Training", "Search optimizer, epochs, learning rate, batch size, dropout training setup."),
        ("Explain the methodology.", "Methodology", "methodology approach algorithm setup details procedure framework implementation assumptions complexity"),
        ("Summarize the abstract.", "Summary", "Abstract Introduction Conclusion overview key findings background results summary takeaways"),
        ("What datasets were used?", "Dataset", "datasets corpus training data benchmark evaluation set preparation size"),
        ("What future work is suggested?", "Future work", "future work extensions open questions next steps directions future prospects conclusion"),
    ]

    for query, expected_cat, expected_expansion_sub in cases:
        info = get_query_intent_and_format(query)
        assert info["category"] == expected_cat, f"Query '{query}' failed category check: got {info['category']}"
        assert expected_expansion_sub.lower() in info["expanded_query"].lower(), f"Query '{query}' failed expansion check: got {info['expanded_query']}"


def test_comparison_intents():
    """Verify intent detection for comparison test cases."""
    comparison_queries = [
        "Compare methodologies.",
        "Compare architectures.",
        "Compare datasets.",
        "Compare evaluation metrics.",
        "Compare limitations.",
        "Compare future work.",
        "Which paper performs better?",
    ]
    for q in comparison_queries:
        assert classify_query(q) == "Comparison", f"Failed comparison classification for '{q}'"


def test_future_proof_intents():
    """Verify future-proof intent inference on natural language prompts."""
    assert classify_query("What inspired this work?") == "Motivation"
    assert classify_query("Why is this model better?") == "Evaluation"
    assert classify_query("Explain Figure 3") == "Figure/Table explanation"
    assert classify_query("What assumptions are made?") == "Methodology"
    assert classify_query("What problem is solved?") == "Motivation"
    assert classify_query("What are the authors claiming?") == "Contribution"
    assert classify_query("What are the takeaways?") == "Summary"
    assert classify_query("What is novel?") == "Contribution"
    assert classify_query("What should I remember?") == "Summary"
    assert classify_query("What equations are important?") == "Equations"
    assert classify_query("What parameters were tuned?") == "Training"
    assert classify_query("What experiments were performed?") == "Evaluation"
    assert classify_query("What baselines were compared?") == "Evaluation"
    assert classify_query("What ablation study was done?") == "Evaluation"
    assert classify_query("What is the computational complexity?") == "Methodology"
    assert classify_query("Explain Table 2") == "Figure/Table explanation"
    assert classify_query("Explain Figure 5") == "Figure/Table explanation"


def test_fallback_phrase_on_empty_chunks():
    """Verify that empty retrieval triggers the exact required fallback phrase."""
    from core.llm_chain import answer_question, answer_comparison
    from unittest.mock import MagicMock

    llm = MagicMock()
    ans_qa = answer_question("Any query", [], llm)
    assert ans_qa == "The uploaded paper does not appear to contain this information."

    ans_comp = answer_comparison("Any query", [], [], "a.pdf", "b.pdf", llm)
    assert ans_comp == "The uploaded paper does not appear to contain this information."
