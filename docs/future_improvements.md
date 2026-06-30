# Future Improvements — Research Paper Assistant

> This document tracks planned enhancements beyond the v1.0.0 release.
> Items are ordered roughly by implementation complexity.

---

## 1. Multi-Modal Support (Images in Papers)

### Description
AI/ML papers are dense with figures, architecture diagrams, tables rendered as images, and plots. Currently, PyMuPDF extracts only text; embedded images are silently skipped. Multi-modal support would extract images from PDFs, pass them through a vision model (e.g., LLaVA running locally via Ollama), and generate textual descriptions that get indexed alongside the original text chunks.

### Why It Matters
Many critical findings in research papers are communicated exclusively through graphs and diagrams (e.g., training curves, attention maps, benchmark tables). Without image understanding, the RAG system misses an entire dimension of the paper's content — leading to incomplete answers when users ask about results shown in figures.

### Implementation Approach
- Extract images per page using `fitz.Page.get_images()`
- Render images to PIL format and pass to `ollama.chat()` with LLaVA model
- Prepend generated caption to chunk metadata as `image_description`
- Index both original text chunks and image-derived text chunks

### Effort Estimate
**Medium (3–5 days)** — PyMuPDF image extraction is straightforward; the main complexity is LLaVA integration and deciding how to weight image-derived chunks in retrieval.

---

## 2. Reranking (Cohere / Cross-Encoder)

### Description
The current retrieval pipeline relies solely on cosine similarity between the question embedding and chunk embeddings (bi-encoder model). A reranker (cross-encoder) re-scores the top-k retrieved chunks by processing the query and each chunk *together*, dramatically improving relevance ranking. This can be done locally using `sentence-transformers` cross-encoder models or via Cohere's Rerank API.

### Why It Matters
Bi-encoder similarity is fast but imprecise — it measures rough semantic proximity. Cross-encoders attend to the interaction between query tokens and document tokens, catching nuances (e.g., negations, specific entity matches) that bi-encoders miss. Studies show reranking improves answer quality by 10–30% with no additional model changes.

### Implementation Approach
- After ChromaDB returns top-20 chunks, pass them to a local cross-encoder:
  `cross-encoder/ms-marco-MiniLM-L-6-v2` via `sentence-transformers`
- Re-rank by cross-encoder score and keep top-5
- Add reranker score as an additional metadata field on citations

### Effort Estimate
**Low-Medium (1–2 days)** — `sentence-transformers` integration is well-documented; the main work is wiring the two-stage retrieval pipeline.

---

## 3. Hybrid Search (BM25 + Vector)

### Description
Hybrid search combines dense vector search (semantic) with sparse BM25 keyword search (lexical). This is important for queries that contain specific technical terms, acronyms, or author names that may not have strong semantic embeddings (e.g., searching for "BLEU score" or "LoRA rank 8" returns poor results with pure cosine similarity).

### Why It Matters
Research papers have highly specialised vocabularies. BM25 handles exact keyword matches that embeddings can miss. Vector search handles paraphrase and conceptual similarity. Combining both with a Reciprocal Rank Fusion (RRF) merge gives the best of both worlds — precise keyword matching plus semantic understanding.

### Implementation Approach
- Index chunks in BM25 using `rank_bm25` Python library alongside ChromaDB
- At query time, run both searches in parallel
- Merge results with RRF: `score = Σ 1/(k + rank_i)` where k=60
- Replace `retriever.py` with a `HybridRetriever` class wrapping both

### Effort Estimate
**Medium (2–3 days)** — BM25 index must be rebuilt on each ingestion; state management adds complexity.

---

## 4. Authentication Layer

### Description
Add a lightweight authentication layer to control who can access the application, particularly important if deployed on a shared server or exposed via tunnelling (ngrok/cloudflared). Authentication would use a simple password gate or OAuth2 (GitHub/Google) via Streamlit's `streamlit-authenticator` library.

### Why It Matters
Without authentication, anyone with the server URL can access uploaded research papers and query history. For enterprise use cases (company internal research, unpublished papers), this is a hard requirement. Even for personal use, authentication prevents accidental exposure.

### Implementation Approach
- Integrate `streamlit-authenticator>=0.3.0`
- Store hashed credentials in `config/users.yaml`
- Wrap `app.py` main content in authentication check
- Add session logout button to sidebar
- For advanced use: OAuth2 via `authlib` + FastAPI middleware

### Effort Estimate
**Low-Medium (1–2 days)** — `streamlit-authenticator` handles most of the complexity; the main design decision is credential storage.

---

## 5. Export Functionality (PDF/Word)

### Description
Allow users to export their Q&A session as a formatted PDF or Word document, including the question, the LLM answer, all cited chunks with page references, and a bibliography section listing all referenced papers.

### Why It Matters
Engineers and students often want to save research summaries for offline review, share findings with teammates, or include AI-assisted literature review sections in their own papers. Copy-pasting from a chat interface is error-prone and loses formatting.

### Implementation Approach
- Use `reportlab` for PDF generation or `python-docx` for Word
- Build a `utils/exporter.py` module with `export_to_pdf()` and `export_to_docx()`
- Add "Export Session" button to sidebar
- Format: Title → Question → Answer → Citations table → Bibliography

### Effort Estimate
**Medium (2–3 days)** — Document generation is straightforward; the design work is in creating a clean, professional output template.

---

## 6. Citation Graph Visualisation

### Description
Build an interactive graph showing relationships between uploaded papers, where nodes are papers and edges represent shared concepts, citations between papers (detected via text matching), or high co-occurrence in retrieved chunks for the same questions.

### Why It Matters
Researchers often want to understand the "intellectual web" of a field — which papers build on each other, which share methodologies, and which are isolated contributions. A visual graph provides instant insight that linear Q&A cannot.

### Implementation Approach
- Use `pyvis` or `networkx` + `plotly` for graph rendering
- Detect paper citations by scanning for patterns like `[Author, Year]` or DOI references in extracted text
- Track chunk co-retrieval: papers that frequently appear together in top-k results are semantically related
- Render as an interactive `pyvis` HTML component embedded via `st.components.v1.html()`

### Effort Estimate
**High (4–7 days)** — Citation extraction from free text requires heuristics and edge case handling; graph layout and interactivity add UI complexity.

---

## 7. API Endpoint (FastAPI Wrapper)

### Description
Expose the RAG pipeline as a REST API using FastAPI, enabling programmatic access from other tools (VS Code extensions, CLI scripts, other applications). The API would support PDF ingestion, question answering, comparison queries, and paper management.

### Why It Matters
A REST API transforms the tool from a Streamlit-only app into a reusable service. This enables integration with IDEs (ask questions while writing code), CI pipelines (automatically summarise new papers), and mobile apps. It also demonstrates software engineering maturity beyond a single-user GUI.

### Implementation Approach
```
POST /ingest          — Upload and index a PDF
POST /query           — Ask a question, returns answer + citations
POST /compare         — Compare two papers
GET  /papers          — List indexed papers
DELETE /papers/{name} — Remove a paper
```
- FastAPI + `uvicorn` as ASGI server
- Pydantic models for request/response validation
- Run alongside Streamlit on a different port (e.g., 8000 vs 8501)
- Shared `core/` modules — no duplication

### Effort Estimate
**Medium (3–4 days)** — The core logic already exists; the work is API design, error handling, and response serialisation.

---

## 8. Docker Deployment

### Description
Package the entire application (Streamlit app + dependencies) in a Docker container, with a `docker-compose.yml` that orchestrates the app container alongside Ollama running in a sidecar container. This enables one-command deployment on any machine or cloud VM.

### Why It Matters
"Works on my machine" is not a deployment strategy. Docker containers ensure reproducible environments, simplify onboarding (no Python version conflicts, no manual dependency installation), and enable cloud deployment on GCP Cloud Run, AWS ECS, or a personal VPS with a single `docker compose up` command.

### Implementation Approach
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501"]
```
```yaml
# docker-compose.yml
services:
  app:
    build: .
    ports: ["8501:8501"]
    volumes: ["./data:/app/data", "./logs:/app/logs"]
    depends_on: [ollama]
  ollama:
    image: ollama/ollama
    ports: ["11434:11434"]
    volumes: ["ollama_models:/root/.ollama"]
```

### Effort Estimate
**Low-Medium (1–2 days)** — Dockerfile is straightforward; the main challenge is networking between app and Ollama containers, and handling GPU passthrough for accelerated inference.

---

## Priority Matrix

| Feature | Impact | Effort | Priority |
|---|---|---|---|
| Reranking | High | Low | 🔴 Next |
| Hybrid Search | High | Medium | 🔴 Next |
| Docker | Medium | Low | 🟡 Soon |
| FastAPI | Medium | Medium | 🟡 Soon |
| Export | Medium | Medium | 🟡 Soon |
| Multi-modal | High | High | 🟢 Later |
| Auth Layer | Medium | Low | 🟢 Later |
| Citation Graph | Low | High | 🟢 Later |
