import pytest
from langchain_core.documents import Document
from core.pdf_processor import chunk_documents
from core.retriever import _apply_metadata_boosting, _merge_adjacent_table_chunks


def test_figure_chunking_metadata():
    docs = [
        Document(
            page_content="Some introductory text.\nFigure 3: Differences in pre-training model architectures. BERT uses a bidirectional Transformer.\nMore text follows.",
            metadata={"source": "test.pdf", "page": 13}
        )
    ]
    chunks = chunk_documents(docs)
    fig_chunks = [c for c in chunks if c.metadata.get("section") == "Figure"]
    assert len(fig_chunks) >= 1
    assert fig_chunks[0].metadata.get("figure_number") == "3"
    assert "Differences in pre-training model architectures" in fig_chunks[0].page_content


def test_table_chunking_integrity():
    table_text = "System\nMNLI\nQQP\nBERT\n84.6\n71.2\nTable 1: GLUE Test results.\nResults show significant gains."
    docs = [
        Document(page_content=table_text, metadata={"source": "test.pdf", "page": 6})
    ]
    chunks = chunk_documents(docs)
    table_chunks = [c for c in chunks if c.metadata.get("section") == "Table"]
    assert len(table_chunks) >= 1
    assert table_chunks[0].metadata.get("table_number") == "1"
    # Verify table wasn't split
    assert "System" in table_chunks[0].page_content and "Table 1" in table_chunks[0].page_content


def test_table_chunk_merging():
    d1 = Document(page_content="Row 1\nRow 2", metadata={"source": "doc1.pdf", "section": "Table", "table_number": "1", "chunk_index": 5})
    d2 = Document(page_content="Row 3\nRow 4", metadata={"source": "doc1.pdf", "section": "Table", "table_number": "1", "chunk_index": 6})
    merged_docs, merged_scores = _merge_adjacent_table_chunks([d1, d2], [0.85, 0.80])
    assert len(merged_docs) == 1
    assert "Row 1" in merged_docs[0].page_content and "Row 4" in merged_docs[0].page_content
    assert merged_scores[0] == 0.85


def test_metadata_boosting_figures():
    c1 = Document(page_content="General text", metadata={"section": "Experiments"})
    c2 = Document(page_content="Figure 3 description", metadata={"section": "Figure", "figure_number": "3"})
    boosted = _apply_metadata_boosting("General", [c1, c2], [0.70, 0.70], query="Explain Figure 3 in detail.")
    assert boosted[1] > boosted[0]
    assert boosted[1] == min(1.0, round(0.70 * 1.5, 4))
