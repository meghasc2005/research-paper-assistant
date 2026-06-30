"""
Streamlit sidebar components.

Handles system status display (Ollama connection + model health),
indexed paper list management (view, chunk count, delete),
file upload with real-time progress, and version footer.

No business logic lives here — all AI operations are delegated
to core/ modules. This module only handles rendering and
session state for sidebar-specific interactions.
"""

import logging

import streamlit as st

from config.settings import (
    APP_ICON,
    APP_TITLE,
    EMBEDDING_MODEL,
    LLM_MODEL,
    MAX_FILE_SIZE_MB,
)
from config.version import VERSION
from core.embedder import check_model_available, check_ollama_connection
from core.pdf_processor import save_uploaded_file
from core.rag_pipeline import ingest_paper
from core.vector_store import delete_paper, get_paper_chunk_count, list_papers

logger = logging.getLogger(__name__)


def render_ollama_status() -> bool:
    """
    Display Ollama connection and model availability status in the sidebar.

    Shows green checkmarks when healthy. When a model is missing, shows
    a red error with the exact ``ollama pull`` command to fix it.
    When Ollama itself is not running, shows the ``ollama serve`` command.

    Returns:
        True  if Ollama is connected AND both LLM + embedding models are available.
        False if Ollama is unreachable or either model is missing.
    """
    st.sidebar.subheader("🔌 System Status")
    connected = check_ollama_connection()

    if connected:
        st.sidebar.success("✅ Ollama Connected")

        llm_ok = check_model_available(LLM_MODEL)
        emb_ok = check_model_available(EMBEDDING_MODEL)

        if llm_ok:
            st.sidebar.success(f"✅ {LLM_MODEL}")
        else:
            st.sidebar.error(f"❌ {LLM_MODEL} not pulled")
            st.sidebar.code(f"ollama pull {LLM_MODEL}")

        if emb_ok:
            st.sidebar.success(f"✅ {EMBEDDING_MODEL}")
        else:
            st.sidebar.error(f"❌ {EMBEDDING_MODEL} not pulled")
            st.sidebar.code(f"ollama pull {EMBEDDING_MODEL}")

        return llm_ok and emb_ok

    else:
        st.sidebar.error("❌ Ollama not running")
        st.sidebar.info("Start Ollama in a terminal:")
        st.sidebar.code("ollama serve")
        return False


def render_paper_list(store) -> None:
    """
    Display all indexed papers with their chunk counts and delete buttons.

    Each paper is shown with its display name (truncated at 28 chars),
    chunk count, and a trash icon button. Deleting a paper removes it
    from ChromaDB and triggers an immediate page rerun.

    Args:
        store: Active Chroma vector store instance.
    """
    papers = list_papers(store)
    st.sidebar.subheader(f"📚 Papers ({len(papers)})")

    if not papers:
        st.sidebar.info("No papers uploaded yet.")
        return

    for paper in papers:
        col1, col2 = st.sidebar.columns([3, 1])

        # Truncate long filenames for sidebar display
        display_name = paper if len(paper) <= 28 else paper[:25] + "..."
        col1.markdown(f"**📄 {display_name}**")

        count = get_paper_chunk_count(paper, store)
        col1.caption(f"{count} chunks indexed")

        if col2.button("🗑️", key=f"del_{paper}", help=f"Delete {paper}"):
            with st.spinner(f"Deleting {paper}..."):
                success = delete_paper(paper, store)
            if success:
                logger.info("User deleted paper: %s", paper)
                st.rerun()
            else:
                st.sidebar.error(f"Failed to delete {paper}")


def render_upload_section(store) -> None:
    """
    Render the PDF upload widget and handle the full ingestion flow.

    Validates file size before processing. Shows a step-by-step
    st.status progress panel during ingestion so the user can see
    what the system is doing. Triggers st.rerun() on success.

    Args:
        store: Active Chroma vector store instance.
    """
    st.sidebar.subheader("📤 Upload Paper")

    uploaded = st.sidebar.file_uploader(
        label="Choose a PDF",
        type=["pdf"],
        help=f"Maximum file size: {MAX_FILE_SIZE_MB} MB",
        label_visibility="collapsed",
    )

    if not uploaded:
        return

    # File size validation before any processing
    file_size_mb = len(uploaded.getvalue()) / (1024 * 1024)
    if file_size_mb > MAX_FILE_SIZE_MB:
        st.sidebar.error(
            f"File too large ({file_size_mb:.1f} MB). "
            f"Maximum allowed: {MAX_FILE_SIZE_MB} MB."
        )
        return

    st.sidebar.caption(f"📎 {uploaded.name} ({file_size_mb:.1f} MB)")

    if st.sidebar.button(
        "📥 Index Paper", type="primary", use_container_width=True
    ):
        with st.sidebar.status(
            "Processing paper...", expanded=True
        ) as status:
            st.write("💾 Saving file...")
            file_path = save_uploaded_file(uploaded, uploaded.name)

            st.write("📖 Extracting & cleaning text...")
            st.write("✂️ Chunking into passages...")
            st.write("🔢 Generating embeddings...")
            st.write("🗄️ Storing in ChromaDB...")

            result = ingest_paper(file_path, store)

            if result["status"] == "success":
                status.update(
                    label="✅ Indexing complete!", state="complete", expanded=False
                )
                st.sidebar.success(result["message"])
                logger.info(
                    "User uploaded paper: %s (%d chunks)",
                    result["filename"],
                    result["chunks_added"],
                )
                st.rerun()

            elif result["status"] == "already_exists":
                status.update(
                    label="ℹ️ Already indexed", state="complete", expanded=False
                )
                st.sidebar.info(result["message"])

            else:
                status.update(
                    label="❌ Indexing failed", state="error", expanded=True
                )
                st.sidebar.error(result["message"])
                logger.error(
                    "Upload failed for %s: %s",
                    uploaded.name,
                    result["message"],
                )


def render_sidebar_footer() -> None:
    """
    Render version info and privacy notice at the bottom of the sidebar.

    Displays the app version imported from config/version.py and a
    one-line reminder that all processing is local.
    """
    st.sidebar.divider()
    st.sidebar.caption(
        f"**{APP_ICON} {APP_TITLE}**  \n"
        f"Version {VERSION}  \n"
        f"Running locally — no data leaves your machine."
    )
