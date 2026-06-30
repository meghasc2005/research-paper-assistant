"""
Streamlit chat UI components for the Q&A tab.

Manages chat history persistence in st.session_state,
question submission via st.chat_input, answer display
in chat bubbles, and citation rendering with confidence
indicators (🟢 High / 🟡 Medium / 🔴 Low).

No business logic lives here — all retrieval and generation
is delegated to core.rag_pipeline.query_papers().
"""

import logging
from typing import List, Optional

import streamlit as st

from core.rag_pipeline import query_papers
from core.vector_store import list_papers
from utils.citation_formatter import format_citation_display, get_confidence_emoji

logger = logging.getLogger(__name__)


def init_chat_history() -> None:
    """
    Initialise session state keys for chat history and UI mode.

    Safe to call on every rerun — only sets keys that are not
    already present in st.session_state. Must be called at the
    top of render_qa_tab() before any history is accessed.
    """
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "current_mode" not in st.session_state:
        st.session_state.current_mode = "All Papers"


def render_chat_history() -> None:
    """
    Render all previous Q&A exchanges stored in session history.

    Uses Streamlit's st.chat_message component for styled user /
    assistant bubbles. Citations from previous answers are also
    re-rendered so the full context is always visible.
    """
    for item in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(item["question"])
        with st.chat_message("assistant"):
            st.write(item["answer"])
            if item.get("sources"):
                render_citations(item["sources"])


def render_citations(sources: List[dict]) -> None:
    """
    Render citation cards below an answer in a collapsible expander.

    Each citation card shows:
        - Source filename and page number
        - Confidence badge (🟢 High / 🟡 Medium / 🔴 Low)
        - Numeric similarity score
        - Text snippet from the matched chunk

    Args:
        sources: List of 6-field citation dicts from format_citations().
                 Fields used: source, page, confidence, similarity_score, snippet.
    """
    if not sources:
        return

    with st.expander(f"📎 {len(sources)} source(s) referenced", expanded=False):
        for citation in sources:
            confidence = citation.get("confidence", "Medium")
            emoji      = get_confidence_emoji(confidence)
            score      = citation.get("similarity_score")
            score_text = f"{score:.2f}" if score is not None else "N/A"

            col1, col2 = st.columns([4, 1])
            col1.markdown(
                f"**📄 {citation['source']}** — Page {citation['page']}"
            )
            col2.markdown(
                f"{emoji} **{confidence}**  \n"
                f"<small>score: {score_text}</small>",
                unsafe_allow_html=True,
            )
            st.caption(citation["snippet"])
            st.divider()


def render_qa_tab(store, llm) -> None:
    """
    Render the complete Q&A interface tab.

    Features:
        - Mode selector: search all papers or restrict to one paper
        - Persistent chat history with scrollable message bubbles
        - st.chat_input() sticky input bar at the bottom
        - Per-answer citation expanders with confidence badges
        - Clear chat history button

    Displays onboarding instructions when no papers are uploaded.

    Args:
        store : Active Chroma vector store instance.
        llm   : Active OllamaLLM instance.
    """
    init_chat_history()

    papers = list_papers(store)

    # ── Onboarding state — no papers yet ──────────────────────────
    if not papers:
        st.info(
            "👈 **Get started:** Upload a research paper using "
            "the sidebar to begin asking questions."
        )
        st.markdown("""
**What you can do:**
- 📄 Upload any AI/ML research paper (PDF)
- 💬 Ask questions in plain English
- 📎 Get cited answers with page references and confidence scores
- 📊 Compare two papers side by side *(Compare tab)*
        """)
        return

    # ── Search mode selector ───────────────────────────────────────
    col1, col2 = st.columns([2, 3])

    with col1:
        mode = st.radio(
            "Search in:",
            ["📚 All Papers", "📄 Single Paper"],
            horizontal=False,
            label_visibility="collapsed",
        )

    filter_source: Optional[str] = None
    with col2:
        if "Single Paper" in mode:
            filter_source = st.selectbox(
                "Select paper:",
                papers,
                label_visibility="visible",
            )
        else:
            st.caption(f"Searching across **{len(papers)}** paper(s)")

    st.divider()

    # ── Render previous messages ───────────────────────────────────
    render_chat_history()

    # ── Question input (sticky bottom bar) ────────────────────────
    question = st.chat_input("Ask a question about the research papers...")

    if question:
        # Display user message immediately
        with st.chat_message("user"):
            st.write(question)

        # Generate and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("Retrieving relevant passages..."):
                result = query_papers(
                    question, store, llm, filter_source=filter_source
                )

            if result["status"] == "success":
                st.write(result["answer"])
                render_citations(result["sources"])
                st.caption(
                    f"Used **{result['chunks_used']}** passage(s) from the knowledge base."
                )
                # Persist to session history for re-rendering on rerun
                st.session_state.chat_history.append({
                    "question": question,
                    "answer":   result["answer"],
                    "sources":  result["sources"],
                })
                logger.info(
                    "Q&A complete: %d chunks used, %d citations",
                    result["chunks_used"],
                    len(result["sources"]),
                )

            elif result["status"] == "no_papers":
                st.warning(result["answer"])

            else:
                st.error(result["answer"])
                logger.error("Q&A pipeline error: %s", result["answer"])

    # ── Clear history button (only shown when history exists) ──────
    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat History", use_container_width=False):
            st.session_state.chat_history = []
            st.rerun()
