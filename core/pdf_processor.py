"""
PDF loading, text extraction, and document chunking.
Uses PyMuPDF (fitz) for extraction and LangChain's
RecursiveCharacterTextSplitter for chunking.

Ingestion flow:
    load_pdf()          → List[Document]  (one per meaningful page)
    chunk_documents()   → List[Document]  (overlapping 800-char chunks)
    save_uploaded_file()→ str             (saved path)
    get_pdf_info()      → dict            (basic metadata)
"""

import os
import re
import logging
from typing import List

import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import CHUNK_SIZE, CHUNK_OVERLAP, UPLOAD_DIR
from utils.text_cleaner import clean_document_text, is_meaningful_text

logger = logging.getLogger(__name__)


def load_pdf(file_path: str) -> List[Document]:
    """
    Load a PDF file and extract text page by page using PyMuPDF.

    Each page that contains meaningful text becomes one LangChain
    Document. Pages that are blank, image-only, or contain no
    useful alphabetic content are silently skipped.

    Args:
        file_path: Absolute path to the PDF file on disk.

    Returns:
        List of Document objects, one per meaningful page.
        Each Document.metadata contains:
            source      (str) — basename of the PDF file
            page        (int) — 1-indexed page number
            total_pages (int) — total page count in the PDF
            file_path   (str) — absolute path passed in

    Raises:
        FileNotFoundError: If file_path does not exist on disk.
        ValueError: If the PDF yields zero extractable text pages
                    (e.g., entirely scanned / image-based PDF).
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"PDF file not found: {file_path}"
        )

    filename = os.path.basename(file_path)
    pdf_doc = fitz.open(file_path)
    total_pages = len(pdf_doc)
    documents: List[Document] = []

    for page_num, page in enumerate(pdf_doc, start=1):
        raw_text = page.get_text()
        cleaned = clean_document_text(raw_text)

        if not is_meaningful_text(cleaned):
            logger.debug(
                "Skipping page %d/%d of '%s' (no meaningful text)",
                page_num, total_pages, filename
            )
            continue

        doc = Document(
            page_content=cleaned,
            metadata={
                "source":      filename,
                "page":        page_num,
                "total_pages": total_pages,
                "file_path":   file_path,
            },
        )
        documents.append(doc)

    pdf_doc.close()

    if not documents:
        raise ValueError(
            f"No extractable text found in '{filename}'. "
            "The PDF may be scanned or entirely image-based. "
            "Consider pre-processing with an OCR tool."
        )

    logger.info(
        "Loaded %d/%d text pages from '%s'",
        len(documents), total_pages, filename,
    )
    return documents


def _detect_section_heading(line: str, current_section: str = "") -> str | None:
    """Detect if a line is a major academic section heading."""
    stripped = line.strip()
    if len(stripped) > 60 or len(stripped) < 3:
        return None
    if not (stripped[0].isupper() or stripped[0].isdigit()):
        return None
    if stripped.endswith((",", ";", ":")):
        return None
    if stripped.endswith(".") and len(stripped) > 15:
        return None
    if len(stripped.split()) > 6:
        return None
    if current_section == "References" and not stripped.startswith("Appendix"):
        return None

    pattern = r'^(?:[A-Z0-9]+[\.\s]+)?(Abstract|Introduction|Background|Related Work|Methodology|Method|Model Architecture|Architecture|Proposed Method|Experiments|Experimental Setup|Results|Evaluation|Discussion|Conclusion|Limitations|Future Work|References|Acknowledgements|Appendix|Appendices)\b'
    match = re.match(pattern, stripped)
    if match:
        heading = match.group(1).capitalize()
        if heading in ("Method", "Proposed method", "Model architecture"):
            return "Methodology"
        if heading in ("Experimental setup", "Evaluation"):
            return "Experiments"
        if heading in ("Background",):
            return "Introduction"
        if heading in ("Appendices",):
            return "Appendix"
        return heading
    return None


def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Split page-level Documents into semantic chunks preserving section boundaries,
    explicit Figure captions, and Table blocks with metadata.
    """
    if not documents:
        return []

    docs_by_source = {}
    for doc in documents:
        src = doc.metadata.get("source", "unknown")
        if src not in docs_by_source:
            docs_by_source[src] = []
        docs_by_source[src].append(doc)

    final_chunks: List[Document] = []
    fig_pat = re.compile(r"^(?:Figure|Fig\.?)\s*(\d+)[:\.]", re.IGNORECASE)
    tab_pat = re.compile(r"^Table\s*(\d+)[:\.]", re.IGNORECASE)

    for src, page_docs in docs_by_source.items():
        page_docs.sort(key=lambda d: d.metadata.get("page", 1))
        current_section = "Header"
        page_segments: List[Document] = []

        for pdoc in page_docs:
            lines = pdoc.page_content.split("\n")
            buffer = []

            # 1. Extract Figures explicitly as standalone indexed items
            for i, line in enumerate(lines):
                m_fig = fig_pat.match(line.strip())
                if m_fig:
                    cap_lines = []
                    for j in range(i, min(i + 8, len(lines))):
                        cap_lines.append(lines[j])
                        if lines[j].strip().endswith("."):
                            break
                    fig_text = "\n".join(cap_lines).strip()
                    if fig_text:
                        fig_meta = pdoc.metadata.copy()
                        fig_meta["section"] = "Figure"
                        fig_meta["figure_number"] = m_fig.group(1)
                        final_chunks.append(Document(page_content=fig_text, metadata=fig_meta))

            # 2. Segment page by headings and Table block boundaries
            i = 0
            while i < len(lines):
                line = lines[i]
                sec = _detect_section_heading(line, current_section)
                if sec and sec != current_section:
                    if buffer:
                        text = "\n".join(buffer).strip()
                        if text:
                            meta = pdoc.metadata.copy()
                            meta["section"] = current_section
                            page_segments.append(Document(page_content=text, metadata=meta))
                        buffer = []
                    current_section = sec
                    buffer.append(line)
                    i += 1
                elif tab_pat.match(line.strip()):
                    m_tab = tab_pat.match(line.strip())
                    buffer.append(line)
                    j = i + 1
                    while j < min(i + 5, len(lines)):
                        buffer.append(lines[j])
                        if lines[j].strip().endswith("."):
                            break
                        j += 1
                    text = "\n".join(buffer).strip()
                    if text:
                        meta = pdoc.metadata.copy()
                        meta["section"] = "Table"
                        meta["table_number"] = m_tab.group(1)
                        page_segments.append(Document(page_content=text, metadata=meta))
                    buffer = []
                    i = j
                else:
                    buffer.append(line)
                    i += 1

            if buffer:
                text = "\n".join(buffer).strip()
                if text:
                    meta = pdoc.metadata.copy()
                    meta["section"] = current_section
                    page_segments.append(Document(page_content=text, metadata=meta))

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
        for seg in page_segments:
            sec_name = seg.metadata.get("section")
            if sec_name in ("Abstract", "Introduction", "Conclusion", "Table", "Figure") and len(seg.page_content) <= 2500:
                final_chunks.append(seg)
            else:
                final_chunks.extend(splitter.split_documents([seg]))

    for i, chunk in enumerate(final_chunks):
        chunk.metadata["chunk_index"] = i

    logger.info("Created %d semantic chunks with strict page, section, figure, and table metadata", len(final_chunks))
    return final_chunks


def save_uploaded_file(uploaded_file, filename: str) -> str:
    """
    Save a Streamlit UploadedFile object to the UPLOAD_DIR.

    The filename is sanitized: any character that is not a word
    character (letter, digit, underscore) or hyphen is replaced
    with an underscore. The extension is preserved and lowercased.

    Args:
        uploaded_file: Streamlit UploadedFile object with a .read() method.
        filename:      Original filename string to sanitize and save as.

    Returns:
        Absolute path (str) where the file was saved.
    """
    name, ext = os.path.splitext(filename)
    # Replace non-word, non-hyphen characters with underscores
    name = re.sub(r'[^\w\-]', '_', name)
    safe_name = name + ext.lower()

    file_path = os.path.join(UPLOAD_DIR, safe_name)

    with open(file_path, 'wb') as f:
        f.write(uploaded_file.read())

    logger.info("Saved uploaded file to: %s", file_path)
    return file_path


def get_pdf_info(file_path: str) -> dict:
    """
    Return basic metadata about a PDF without full text processing.

    Opens the PDF only to read page count, then closes immediately.
    Useful for the UI to display file stats before or after ingestion.

    Args:
        file_path: Absolute path to the PDF file.

    Returns:
        Dict with keys:
            filename (str)  — basename of the PDF
            pages    (int)  — total page count
            size_mb  (float)— file size rounded to 2 decimal places
            file_path(str)  — the absolute path passed in
    """
    filename = os.path.basename(file_path)

    pdf_doc = fitz.open(file_path)
    pages = len(pdf_doc)
    pdf_doc.close()

    size_mb = round(os.path.getsize(file_path) / (1024 * 1024), 2)

    return {
        "filename":  filename,
        "pages":     pages,
        "size_mb":   size_mb,
        "file_path": file_path,
    }
