# Architecture — Research Paper Assistant

## Overview

Research Paper Assistant is a fully local Retrieval-Augmented Generation (RAG) system built for AI/ML engineers and students who need to query multiple research papers simultaneously. The system ingests PDF documents, extracts and chunks their content, embeds those chunks using a local embedding model, persists them in a local vector database, and at query time retrieves the most relevant chunks to provide grounded, cited answers — all without any external API calls or internet connectivity.

The architecture is deliberately layered: the `core/` package handles all AI/ML logic, `utils/` provides cross-cutting concerns (logging, text cleaning, citation formatting), `ui/` owns all Streamlit rendering, `config/` centralises every runtime constant, and `prompts/` decouples prompt engineering from chain construction. This separation ensures that each component can be tested, replaced, or extended independently without touching the others.

---

## Component Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                          app.py (Streamlit entry point)          │
│                   calls setup_logging() on startup               │
└──────────────────────────┬──────────────────────────────────────┘
                           │ imports
          ┌────────────────┼────────────────┐
          ▼                ▼                ▼
   ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
   │  ui/        │  │  core/      │  │  utils/     │
   │  sidebar.py │  │  rag_       │  │  logger.py  │
   │  chat_      │  │  pipeline.py│  │  text_      │
   │  interface  │  │             │  │  cleaner.py │
   │  paper_     │  │             │  │  citation_  │
   │  manager.py │  │             │  │  formatter  │
   └─────────────┘  └──────┬──────┘  └─────────────┘
                           │ orchestrates
          ┌────────────────┼─────────────────────┐
          ▼                ▼                      ▼
   ┌─────────────┐  ┌─────────────┐       ┌─────────────┐
   │  pdf_       │  │  retriever  │       │  llm_chain  │
   │  processor  │  │  .py        │       │  .py        │
   │  .py        │  │             │       │             │
   └──────┬──────┘  └──────┬──────┘       └──────┬──────┘
          │                │                      │
          ▼                ▼                      ▼
   ┌─────────────┐  ┌─────────────┐       ┌─────────────┐
   │  embedder   │  │  vector_    │       │  prompts/   │
   │  .py        │  │  store.py   │       │  qa_prompt  │
   │             │  │             │       │  comparison_│
   └──────┬──────┘  └──────┬──────┘       │  prompt     │
          │                │              └─────────────┘
          ▼                ▼
   ┌─────────────────────────────┐
   │  Ollama (localhost:11434)   │
   │  ┌──────────────────────┐  │
   │  │  nomic-embed-text    │  │  ← Embeddings
   │  └──────────────────────┘  │
   │  ┌──────────────────────┐  │
   │  │  llama3.2            │  │  ← Text generation
   │  └──────────────────────┘  │
   └─────────────────────────────┘
          │
          ▼
   ┌─────────────────────────────┐
   │  ChromaDB (local persist)   │
   │  data/chroma_db/            │
   │  Collection: research_papers│
   └─────────────────────────────┘
          │
          ▼
   ┌─────────────────────────────┐
   │  config/                    │
   │  settings.py  version.py    │  ← All constants
   └─────────────────────────────┘
```

---

## Ingestion Pipeline

The ingestion pipeline runs once per paper and populates ChromaDB with embedded, metadata-enriched chunks.

**Step 1 — PDF Upload** (`ui/paper_manager.py`)
- User selects a PDF via `st.file_uploader`
- File is saved to `data/uploads/` via `pdf_processor.save_uploaded_file()`

**Step 2 — Text Extraction** (`core/pdf_processor.py → load_pdf()`)
- PyMuPDF (`fitz`) opens the file page by page
- Raw text is extracted preserving page boundaries
- Each page becomes a `LangChain Document` with metadata:
  `{source, page, total_pages}`

**Step 3 — Text Cleaning** (`utils/text_cleaner.py`)
- Removes excessive whitespace, hyphenation artifacts, and non-printable characters
- Normalises Unicode to improve embedding quality

**Step 4 — Chunking** (`core/pdf_processor.py → chunk_documents()`)
- `RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)`
- Produces overlapping chunks to prevent context loss at boundaries
- Each chunk inherits parent page metadata + gains `chunk_index`

**Step 5 — Embedding** (`core/embedder.py → get_embedding_function()`)
- `OllamaEmbeddings(model="nomic-embed-text")` called per chunk
- 768-dimensional dense vectors produced locally — no internet required

**Step 6 — Vector Storage** (`core/vector_store.py → add_documents()`)
- Chunks + embeddings + metadata written to ChromaDB collection `research_papers`
- ChromaDB persists to `data/chroma_db/` on disk automatically
- Returns count of stored chunks

---

## Query Pipeline

The query pipeline executes on every user question and produces a grounded, cited answer.

**Step 1 — Question Input** (`ui/chat_interface.py`)
- User types question into `st.chat_input`
- Optionally selects a specific paper to filter (or queries all)

**Step 2 — Question Embedding** (`core/embedder.py → get_embedding_function()`)
- The question is embedded with the same `nomic-embed-text` model
- Ensures semantic alignment between query and document embeddings

**Step 3 — Similarity Search** (`core/retriever.py → retrieve_chunks()`)
- ChromaDB cosine similarity search returns top `k=5` chunks
- Optional `filter_source` parameter restricts search to one paper
- Raw similarity scores are preserved alongside each chunk

**Step 4 — Citation Building** (`utils/citation_formatter.py → format_citations()`)
- Each retrieved chunk is converted to a `Citation` object with 6 fields:
  `source`, `page`, `snippet`, `chunk_index`, `similarity_score`, `confidence`
- Confidence computed from similarity score thresholds (≥0.75=High, ≥0.5=Medium, else Low)

**Step 5 — Prompt Construction** (`core/llm_chain.py`)
- Retrieved chunk texts are concatenated into a `{context}` string
- `QA_PROMPT_TEMPLATE` from `prompts/qa_prompt.py` is filled via LangChain `PromptTemplate`

**Step 6 — LLM Generation** (`core/llm_chain.py → answer_question()`)
- `OllamaLLM(model="llama3.2")` generates the answer
- Model is constrained by prompt to use only provided context
- Returns answer string

**Step 7 — Display** (`ui/chat_interface.py`)
- Answer rendered in chat bubble
- Citations displayed with source, page, snippet, and confidence badge
  (🟢 High / 🟡 Medium / 🔴 Low)

---

## ChromaDB Storage Structure

### Collection
- **Name**: `research_papers` (configured in `CHROMA_COLLECTION_NAME`)
- **Location**: `data/chroma_db/` (configured in `CHROMA_PERSIST_DIR`)
- **Distance function**: Cosine similarity (ChromaDB default for OllamaEmbeddings)

### Per-Chunk Document Schema

```
Document ID    : auto-generated UUID by ChromaDB
Embedding      : float[768] — nomic-embed-text output
Page Content   : str        — the raw chunk text (≤800 chars)
Metadata:
  source       : str  — original PDF filename (e.g. "attention.pdf")
  page         : int  — 1-indexed page number within source PDF
  total_pages  : int  — total pages in source PDF
  chunk_index  : int  — sequential position of chunk within document
```

### Filtering
ChromaDB's `where` clause is used for paper-level filtering:
```python
{"source": {"$eq": "paper.pdf"}}
```
This allows `retrieve_chunks()` to search across all papers or restrict to one.

---

## Technology Decisions

### Why Ollama
Ollama provides a local HTTP server for running LLMs and embedding models with zero API keys, no usage costs, and complete data privacy. The OpenAI-compatible API makes it a drop-in for LangChain integrations. For a portfolio RAG project that must run offline, Ollama is the only viable choice that keeps the stack fully self-contained.

### Why ChromaDB
ChromaDB is the simplest persistent vector database for Python. It requires no separate server process, stores data as SQLite + Parquet files on disk, and integrates natively with LangChain's `Chroma` class. For local development it outperforms FAISS (which lacks persistence without manual serialisation) and Pinecone (which requires cloud).

### Why LangChain
LangChain's `PromptTemplate`, `OllamaEmbeddings`, `OllamaLLM`, and `Chroma` classes eliminate boilerplate when wiring together embeddings → retrieval → generation. Its abstractions also make it straightforward to swap components (e.g., change LLM model or vector store) with minimal code changes, which is valuable for a system designed for extension.

### Why PyMuPDF
PyMuPDF (`fitz`) is the fastest Python PDF text extraction library, benchmarked faster than `pdfplumber`, `pypdf`, and `pdfminer` for pure text extraction. It handles multi-column academic papers, preserves page boundaries natively, and provides reliable Unicode output — critical for LaTeX-heavy AI/ML papers.

### Why Streamlit
Streamlit turns Python scripts into interactive web applications with zero frontend code. For a RAG demo tool targeting engineers and students, Streamlit's `st.chat_input`, `st.file_uploader`, and `st.session_state` provide all required UI primitives in under 100 lines. It runs on any machine with `pip install streamlit`.

---

## Data Flow Diagram

```
INGESTION FLOW
──────────────
  [User] ──upload──▶ [paper_manager.py]
                           │
                    save_uploaded_file()
                           │
                           ▼
                    [pdf_processor.py]
                    load_pdf()  →  List[Document{page_content, metadata}]
                    chunk_documents()  →  List[Document{chunk, metadata}]
                           │
                           ▼
                    [embedder.py]
                    get_embedding_function()  →  OllamaEmbeddings
                           │  (768-dim vectors via nomic-embed-text)
                           ▼
                    [vector_store.py]
                    add_documents()  →  stored in ChromaDB
                           │
                           ▼
                    [data/chroma_db/]  ←  persisted on disk


QUERY FLOW
──────────
  [User] ──question──▶ [chat_interface.py]
                              │
                       [rag_pipeline.py]
                       query_papers()
                              │
                     ┌────────┴────────┐
                     ▼                 ▼
             [retriever.py]     [embedder.py]
             retrieve_chunks()  embed question
                     │
                     ▼
             [ChromaDB] cosine search → top-5 chunks
                     │
                     ▼
             [citation_formatter.py]
             format_citations() → List[Citation{6 fields}]
                     │
                     ▼
             [llm_chain.py]
             answer_question()
             PromptTemplate.format(context, question)
                     │
                     ▼
             [Ollama / llama3.2] → answer string
                     │
                     ▼
             [chat_interface.py] → render answer + citations
```
