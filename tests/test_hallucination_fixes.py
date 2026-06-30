"""
Regression tests verifying fixes for RAG retrieval misses, LLM hallucination,
inconsistent hedging behavior, and fabricated citation formatting.
"""

from config.settings import TOP_K_RESULTS
from core.pdf_processor import _detect_section_heading
from prompts import COMPARISON_PROMPT_TEMPLATE, QA_PROMPT_TEMPLATE


def test_top_k_results_default():
    """Verify TOP_K_RESULTS is set to 8 to capture complete surrounding context."""
    assert TOP_K_RESULTS >= 8


def test_appendix_section_detection():
    """Verify Appendix headings are correctly detected as major section boundaries."""
    assert _detect_section_heading("Appendix A: Additional Details") == "Appendix"
    assert _detect_section_heading("Appendices") == "Appendix"


def test_qa_prompt_anti_hallucination_and_hedging():
    """Verify QA prompt enforces strict grounding, anti-fabrication, and single-path commitment."""
    assert "do not invent them — say so explicitly" in QA_PROMPT_TEMPLATE
    assert "Commit to One Path" in QA_PROMPT_TEMPLATE
    assert "Never provide a partial answer alongside a disclaimer" in QA_PROMPT_TEMPLATE


def test_qa_and_comparison_prompt_citation_formatting():
    """Verify prompts forbid generating standalone citation bibliographies inside LLM output."""
    assert "Inline Citations Only" in QA_PROMPT_TEMPLATE
    assert "Do NOT create or append a separate" in QA_PROMPT_TEMPLATE
    assert "Inline Citations Only" in COMPARISON_PROMPT_TEMPLATE
    assert "Do NOT generate or append a separate" in COMPARISON_PROMPT_TEMPLATE
