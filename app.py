"""
Research Paper Assistant — Main Streamlit Application Entry Point.

Initialises logging first (before any other import that may trigger
logging calls), configures the Streamlit page, loads cached resources
(vector store + LLM), and renders the sidebar and main tab interface.

Startup order:
    1. setup_logging()          ← must be first
    2. st.set_page_config()     ← must be first Streamlit call
    3. @st.cache_resource       ← initialised lazily on first render
    4. main()                   ← sidebar + tabs
"""

import logging

# ── Step 1: Configure logging BEFORE any import that could trigger log calls.
# ── This guarantees all subsequent module-level loggers are properly handled.
from utils.logger import setup_logging

setup_logging()

# ── All other imports after logging is configured ─────────────────
import streamlit as st

from config.settings import APP_ICON, APP_TITLE
from config.version import VERSION
from core.llm_chain import get_llm
from core.vector_store import get_vector_store
from ui.chat_interface import render_qa_tab
from ui.paper_manager import render_compare_tab
from ui.sidebar import (
    render_ollama_status,
    render_paper_list,
    render_sidebar_footer,
    render_upload_section,
)

logger = logging.getLogger(__name__)

# ── Step 2: Page configuration — must be the first Streamlit call ──
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": (
            f"**{APP_TITLE}** v{VERSION}\n\n"
            "A local RAG system for AI/ML research paper analysis.\n"
            "Powered by Ollama + ChromaDB + LangChain.\n"
            "All processing is local — no data leaves your machine."
        ),
    },
)


# ── Step 3: Cached resource loaders ───────────────────────────────

@st.cache_resource(show_spinner="Connecting to vector store...")
def load_vector_store():
    """
    Load the ChromaDB vector store — cached across all Streamlit reruns.

    Using @st.cache_resource ensures ChromaDB is initialised only once
    per session, avoiding repeated disk I/O on every rerun. The store
    instance is shared across all tab renders.

    Returns:
        Active Chroma vector store instance.
    """
    logger.info("Initialising vector store (cached resource)")
    return get_vector_store()


@st.cache_resource(show_spinner="Loading language model...")
def load_llm():
    """
    Load the Ollama LLM — cached across all Streamlit reruns.

    Using @st.cache_resource ensures the LLM connection is established
    only once per session. This avoids redundant connection overhead
    on every question submission.

    Returns:
        Active OllamaLLM instance.

    Note:
        This will only be called after system_ready is confirmed True,
        so the Ollama connection is guaranteed at this point.
    """
    logger.info("Initialising LLM (cached resource)")
    return get_llm()


# ── Step 4: Main application ──────────────────────────────────────

def main() -> None:
    """
    Main application entrypoint.

    Renders the sidebar (status, paper list, upload) and the main
    tab area (Q&A + Compare). If Ollama is not ready, shows
    actionable fix instructions and calls st.stop() to halt rendering.
    The LLM is only loaded after system readiness is confirmed.
    """
    logger.info("App render cycle started")

    # ── Sidebar ───────────────────────────────────────────────────
    st.sidebar.title(f"{APP_ICON} {APP_TITLE}")
    st.sidebar.divider()

    system_ready = render_ollama_status()
    st.sidebar.divider()

    store = load_vector_store()
    render_paper_list(store)
    st.sidebar.divider()
    render_upload_section(store)
    render_sidebar_footer()

    # ── Main area header ──────────────────────────────────────────
    st.title(f"{APP_ICON} {APP_TITLE}")
    st.caption(
        "Ask questions across AI/ML research papers — "
        "100% local, private, and free. No API keys required."
    )

    # ── System not ready guard ────────────────────────────────────
    if not system_ready:
        st.error(
            "⚠️ **Ollama is not running or required models are missing.**  \n"
            "Follow the steps below to get started."
        )
        st.markdown("""
**To fix this, run the following commands in your terminal:**

```bash
# Step 1: Start Ollama (keep this terminal open)
ollama serve

# Step 2: Pull required models (open a new terminal)
ollama pull llama3.2
ollama pull nomic-embed-text
```

Then **refresh this page** (F5 or ⌘R).
        """)
        st.info(
            "💡 **Tip:** Run `bash setup.sh` from the project root "
            "to handle all of the above automatically."
        )
        st.stop()

    # ── Load LLM only after Ollama is confirmed ready ─────────────
    llm = load_llm()

    # ── Main content tabs ─────────────────────────────────────────
    tab1, tab2 = st.tabs([
        "💬 Ask a Question",
        "📊 Compare Papers",
    ])

    with tab1:
        render_qa_tab(store, llm)

    with tab2:
        render_compare_tab(store, llm)


if __name__ == "__main__":
    main()
