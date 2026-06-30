# 🧠 Research Paper Assistant — Launch Guide

> **One-page reference for setup, launch, testing, and day-to-day operations.**

---

## Quick Start (Recommended)

```bash
# 1. Clone / enter the project directory
cd "research paper assistant"

# 2. One-command setup (creates venv, installs deps, pulls Ollama models)
bash setup.sh

# 3. Launch
source venv/bin/activate
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Manual Setup

### Prerequisites

| Requirement | Version | Check |
|---|---|---|
| Python | 3.11+ | `python3 --version` |
| Ollama | latest | `ollama --version` |

### Step-by-step

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate          # macOS / Linux
# venv\Scripts\activate           # Windows WSL2

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Pull AI models (first-time only, requires internet)
ollama pull llama3.2              # ~2 GB
ollama pull nomic-embed-text      # ~274 MB

# Copy configuration template
cp .env.example .env

# Create runtime directories
mkdir -p data/uploads data/chroma_db logs

# Start the app
streamlit run app.py
```

---

## Running the App

```bash
# Always activate venv first
source venv/bin/activate

# Start Ollama (in a separate terminal, keep it running)
ollama serve

# Launch Research Paper Assistant
streamlit run app.py

# Custom port
streamlit run app.py --server.port 8502
```

---

## Running Tests

```bash
# Install pytest (if not already installed)
pip install pytest

# Run all tests
pytest tests/ -v

# Run a specific test file
pytest tests/test_citation_formatter.py -v

# Run tests matching a keyword
pytest tests/ -v -k "confidence"

# Run with coverage report (optional)
pip install pytest-cov
pytest tests/ --cov=core --cov=utils --cov-report=term

# Run with short output (dots only)
pytest tests/ -q
```

**Test suite overview (45 tests, no Ollama or ChromaDB needed):**

| File | Tests | Covers |
|---|---|---|
| `test_pdf_processor.py` | 16 | `clean_text`, `clean_document_text`, `is_meaningful_text`, `chunk_documents` |
| `test_citation_formatter.py` | 19 | `_compute_confidence`, `get_confidence_emoji`, `format_citations`, `build_context_string` |
| `test_vector_store.py` | 6 | `list_papers`, `add_documents`, `delete_paper`, `get_paper_chunk_count` |
| `test_rag_pipeline.py` | 4 | `ingest_paper`, `query_papers`, `compare_papers` (error paths) |

---

## Log Files

```bash
# View live logs (stream as app runs)
tail -f logs/app.log

# View last 50 lines
tail -n 50 logs/app.log

# Search logs for errors
grep "ERROR" logs/app.log

# Search logs for a specific paper
grep "attention.pdf" logs/app.log
```

**Log rotation:** Logs rotate at 5 MB, keeping 3 backup files:
```
logs/app.log       ← current
logs/app.log.1     ← previous
logs/app.log.2     ← oldest retained
```

**Log level** can be changed in `.env`:
```bash
LOG_LEVEL=DEBUG    # verbose — shows all retrieval details
LOG_LEVEL=INFO     # default — shows key operations
LOG_LEVEL=WARNING  # quiet  — shows only problems
```

---

## Configuration

All settings live in `.env` (copy from `.env.example`):

| Key | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `LLM_MODEL` | `llama3.2` | Language model for answers |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model for search |
| `CHUNK_SIZE` | `800` | Characters per text chunk |
| `CHUNK_OVERLAP` | `100` | Overlap between chunks |
| `TOP_K_RESULTS` | `5` | Chunks retrieved per query |
| `SIMILARITY_THRESHOLD` | `0.3` | Minimum similarity score |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Connection refused` | Run `ollama serve` in a terminal |
| `model not found: llama3.2` | Run `ollama pull llama3.2` |
| `model not found: nomic-embed-text` | Run `ollama pull nomic-embed-text` |
| App slow to answer | Normal on CPU — llama3.2 needs ~8 GB RAM |
| Answers irrelevant | Lower `SIMILARITY_THRESHOLD` to `0.2` in `.env` |
| PDF shows no text | PDF is scanned/image-based — OCR required |
| Duplicate log entries | Harmless — handled by duplicate-handler guard |

---

## Data Management

```bash
# View uploaded papers
ls data/uploads/

# View ChromaDB size
du -sh data/chroma_db/

# Reset vector store (deletes all indexed papers)
rm -rf data/chroma_db/
mkdir -p data/chroma_db/

# Reset uploaded files
rm -rf data/uploads/
mkdir -p data/uploads/
```

---

## Project Structure (Quick Reference)

```
app.py              ← Entry point: streamlit run app.py
config/settings.py  ← All configuration constants
config/version.py   ← VERSION = "1.0.0"
prompts/            ← LLM prompt templates
core/               ← RAG logic (no Streamlit imports)
utils/              ← Logging, text cleaning, citations
ui/                 ← Streamlit components
tests/              ← pytest test suite (45 tests)
data/uploads/       ← User PDFs (gitignored)
data/chroma_db/     ← Vector store (gitignored)
logs/app.log        ← Rotating log file (gitignored)
```
