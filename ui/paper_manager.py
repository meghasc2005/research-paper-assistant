"""
Streamlit UI for the Compare Papers tab.

Handles two-paper selection (ensuring paper A and paper B are
always different), comparison question input, and structured
comparative analysis display with separate citation sections
for each paper.

No business logic lives here — all comparison logic is delegated
to core.rag_pipeline.compare_papers().
"""

import logging

import streamlit as st

from core.rag_pipeline import compare_papers
from core.vector_store import list_papers
from utils.citation_formatter import get_confidence_emoji

logger = logging.getLogger(__name__)


def render_compare_tab(store, llm) -> None:
    """
    Render the paper comparison interface.

    Requires at least 2 papers to be indexed. Paper B's selectbox
    automatically excludes the paper selected for A, preventing
    invalid same-paper comparisons.

    After submission, displays:
        - Structured comparative analysis (4-section LLM response)
        - Side-by-side citation columns for Paper A and Paper B

    Gracefully handles the case where fewer than 2 papers are available
    by showing contextual guidance based on how many are uploaded.

    Args:
        store : Active Chroma vector store instance.
        llm   : Active OllamaLLM instance.
    """
    papers = list_papers(store)

    # ── Guard: need at least 2 papers ─────────────────────────────
    if len(papers) < 2:
        st.info("📊 **Compare Papers** requires at least 2 uploaded papers.")
        if len(papers) == 1:
            st.markdown(
                f"You have **1 paper** uploaded: `{papers[0]}`  \n"
                "Upload one more to enable comparison."
            )
        else:
            st.markdown(
                "Upload at least **2 research papers** using the sidebar to compare them."
            )
        return

    # ── Header ────────────────────────────────────────────────────
    st.subheader("📊 Compare Two Papers")
    st.caption(
        "Select two papers and ask a question. The assistant will "
        "analyse both and provide a structured comparison with "
        "citations from each paper."
    )

    # ── Paper selection ───────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Paper A**")
        paper_a = st.selectbox(
            "Select Paper A",
            papers,
            index=0,
            label_visibility="collapsed",
        )

    with col2:
        st.markdown("**Paper B**")
        # Exclude paper_a from paper_b options to prevent same-paper comparison
        remaining = [p for p in papers if p != paper_a]
        paper_b = st.selectbox(
            "Select Paper B",
            remaining,
            index=0,
            label_visibility="collapsed",
        )

    # ── Question input ────────────────────────────────────────────
    question = st.text_area(
        "What would you like to compare?",
        placeholder=(
            "e.g. How do both papers approach attention mechanisms?\n"
            "e.g. What datasets were used in each paper?\n"
            "e.g. Compare the experimental results of both papers."
        ),
        height=100,
    )

    # ── Compare button ────────────────────────────────────────────
    if st.button("🔍 Compare Papers", type="primary", use_container_width=True):
        if not question.strip():
            st.warning("⚠️ Please enter a comparison question.")
            return

        with st.spinner(
            "Comparing papers — this may take 30–60 seconds..."
        ):
            result = compare_papers(question, paper_a, paper_b, store, llm)

        if result["status"] == "success":
            # ── Comparative analysis ───────────────────────────────
            st.markdown("---")
            st.markdown("### 📝 Comparative Analysis")
            st.write(result["answer"])

            # ── Side-by-side sources ───────────────────────────────
            st.markdown("---")
            st.markdown("### 📎 Sources Used")
            src_col1, src_col2 = st.columns(2)

            with src_col1:
                st.markdown(f"**📄 {paper_a}**")
                if result["sources_a"]:
                    for src in result["sources_a"]:
                        snippet_preview = src["snippet"][:120]
                        if len(src["snippet"]) > 120:
                            snippet_preview += "..."
                        st.caption(
                            f"Page {src['page']}: {snippet_preview}"
                        )
                else:
                    st.caption("No relevant passages found.")

            with src_col2:
                st.markdown(f"**📄 {paper_b}**")
                if result["sources_b"]:
                    for src in result["sources_b"]:
                        snippet_preview = src["snippet"][:120]
                        if len(src["snippet"]) > 120:
                            snippet_preview += "..."
                        st.caption(
                            f"Page {src['page']}: {snippet_preview}"
                        )
                else:
                    st.caption("No relevant passages found.")

            logger.info(
                "Comparison complete: '%s' vs '%s' → %d + %d citations",
                paper_a,
                paper_b,
                len(result["sources_a"]),
                len(result["sources_b"]),
            )

        else:
            st.error(
                "❌ Comparison failed. Please check that Ollama is running "
                "and both papers are indexed, then try again."
            )
            logger.error(
                "Comparison pipeline failed: '%s' vs '%s'", paper_a, paper_b
            )
