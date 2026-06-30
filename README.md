<div align="center">

#  Research Paper Assistant

AI-Powered Research Paper Question Answering & Comparative Analysis using Retrieval-Augmented Generation (RAG)

Upload research papers, ask questions in natural language, compare multiple papers, and receive grounded answers with page-level citations — all running completely offline using Ollama.
---

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-red)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_DB-orange)
![BM25](https://img.shields.io/badge/BM25-Hybrid_Search-purple)
![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-black)
</div>

---

## Overview

Research Paper Assistant is an AI-powered document intelligence system built using Retrieval-Augmented Generation (RAG). It enables users to upload research papers, ask natural language questions, compare multiple papers, and receive citation-backed responses generated entirely on a local machine.

The system combines hybrid retrieval, intelligent query understanding, cross-encoder reranking, metadata-aware ranking, and local Large Language Models to produce accurate, explainable, and context-aware answers while maintaining complete data privacy.

Designed specifically for academic literature, the assistant supports semantic search, comparative analysis, grounded question answering, and confidence-based citations without relying on external APIs or cloud services.

---

## Key Features

### Research Paper Analysis

- Upload one or multiple research papers (PDF)
- Intelligent document indexing
- Natural language question answering
- Citation-backed responses
- Confidence scoring
- Multi-source evidence retrieval
- Automatic document chunking
- Page-level citations

---

### Comparative Paper Analysis

Compare two research papers based on:

- Objectives
- Architecture
- Methodology
- Training Strategy
- Datasets
- Experimental Results
- Performance
- Advantages
- Limitations
- Future Scope

---

### Intelligent Retrieval

- Hybrid Search (BM25 + Chroma Vector Search)
- Query Understanding & Intent Classification
- Automatic Query Expansion
- Cross-Encoder Re-ranking
- Metadata-Aware Section Boosting
- Context Compression
- Multi-Document Retrieval
- Two-Pass Retrieval Fallback

---

### Privacy First

- Runs completely offline
- No external APIs
- No OpenAI API key required
- Local inference using Ollama

---



# System Architecture

```text
                  User
                    │
                    ▼
          Streamlit User Interface
                    │
                    ▼
            Query Processing Layer
                    │
                    ▼
         Hybrid Retrieval Pipeline
        ┌────────────┴────────────┐
        ▼                         ▼
   BM25 Search          Chroma Vector Search
        └────────────┬────────────┘
                     ▼
         Cross Encoder Re-ranking
                     ▼
            Context Construction
                     ▼
              Ollama (Llama 3.2)
                     ▼
         Citation-backed Response
```

---

## Application Workflow

1. Upload one or more research papers.
2. Extract text from PDF documents.
3. Clean and split documents into semantic chunks.
4. Generate embeddings using Nomic Embed Text.
5. Store embeddings inside ChromaDB.
6. Build BM25 keyword index.
7. Analyze user intent and automatically expand the query.
8. Retrieve relevant context using Hybrid Search.
9. Re-rank retrieved chunks using a Cross-Encoder.
10. Apply metadata-aware ranking and context compression.
11. Generate grounded responses using Ollama (Llama 3.2).
12. Display citations with confidence scores.
13. If confidence is low, perform an automatic second retrieval pass.

---

#  Tech Stack

| Category           | Technology               |
| ------------------ | ------------------------ |
| Language           | Python 3.11              |
| User Interface     | Streamlit                |
| LLM                | Ollama (Llama 3.2)       |
| AI Framework       | LangChain                |
| Vector Database    | ChromaDB                 |
| Embedding Model    | Nomic Embed Text         |
| PDF Processing     | PyMuPDF                  |
| Keyword Retrieval  | BM25                     |
| Semantic Retrieval | Chroma Vector Search     |
| Re-ranking         | MixedBread Cross-Encoder |
| Testing            | PyTest                   |


# Project Structure

```text
ResearchPaperAssistant
│
├── app.py
├── config/
├── core/
│   ├── pdf_processor.py
│   ├── embedder.py
│   ├── vector_store.py
│   ├── bm25_store.py
│   ├── retriever.py
│   ├── query_engine.py
│   ├── llm_chain.py
│   └── rag_pipeline.py
│
├── prompts/
├── ui/
├── utils/
├── tests/
├── docs/
└── assets/
```

---

#  Application Screenshots

## Home Screen

![Home](docs/screenshots/01-home.png)

---

## Single Paper Question Answering

![Single Paper QA](docs/screenshots/02-single-paper-qa.png)

---

## Multi-Paper Comparison

![Paper Comparison](docs/screenshots/03-paper-comparison.png)

---

#  Installation

Clone the repository

```bash
git clone https://github.com/meghasc2005/research-paper-assistant.git
```

Move into the project directory

```bash
cd research-paper-assistant
```

Install dependencies

```bash
pip install -r requirements.txt
```

Install Ollama

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

Run the application

```bash
streamlit run app.py
```

---

#  Example Questions

- What problem does BERT solve?
- Explain the Transformer architecture.
- What dataset was used?
- Compare GPT and BERT architectures.
- What are the limitations of this paper?
- Summarize the proposed methodology.
- Explain the evaluation metrics.

---

#  Future Improvements

- OCR support for scanned PDFs
- Research paper recommendation engine
- Export answers to PDF
- BibTeX citation export
- Knowledge graph visualization
- Multi-modal document understanding
- Research note management
- Cloud deployment support

---

#  About the Developer

**Megha S C**

B.E. Artificial Intelligence & Machine Learning

Nitte Meenakshi Institute of Technology (NMIT 2023-2027)

**LinkedIn**

https://www.linkedin.com/in/megha-s-c-894426367/

---

# Support

If you found this project useful, consider giving it a ⭐.
Feedback, suggestions, and contributions are always welcome.