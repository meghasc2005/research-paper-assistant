"""
Text cleaning utilities for extracted PDF content.
Removes PDF artifacts, normalizes whitespace, and filters
out pages with no meaningful textual content.
"""

import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    """
    Normalize whitespace and remove non-printable characters.

    Handles null bytes, control characters (except tab/newline/CR),
    collapses repeated spaces and excessive newlines, and strips
    trailing whitespace from each line.

    Args:
        text: Raw string extracted from a PDF page.

    Returns:
        Cleaned string with normalized whitespace.
        Returns empty string if input is None or empty.
    """
    if not text:
        return ""

    # Remove null bytes
    text = text.replace('\x00', '')

    # Remove non-printable characters while keeping:
    #   \x09 (tab), \x0A (newline), \x0D (carriage return),
    #   \x20-\x7E (printable ASCII), \u00A0-\uFFFF (unicode letters)
    text = re.sub(r'[^\x09\x0A\x0D\x20-\x7E\u00A0-\uFFFF]', '', text)

    # Collapse multiple consecutive spaces to a single space
    text = re.sub(r' {2,}', ' ', text)

    # Collapse 3 or more consecutive newlines down to 2
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Strip trailing/leading whitespace from each individual line
    text = '\n'.join(line.strip() for line in text.split('\n'))

    return text.strip()


def clean_document_text(text: str) -> str:
    """
    Remove common PDF extraction artifacts from page text.

    Calls clean_text() first for whitespace normalisation, then
    filters out lines that are known PDF artifacts:

    Artifacts removed:
        - Standalone page numbers (lines containing only digits or Page X)
        - Download banners & journal watermarks
        - DOI / ISSN / ISBN metadata lines
        - Decorative separator lines
        - Publisher permission & copyright/legal notices
        - Author email blocks and institutional affiliations
        - Repetitive running headers/footers and conference banners

    Args:
        text: Raw page text from PyMuPDF extraction.

    Returns:
        Cleaned text with PDF artifacts removed.
    """
    text = clean_text(text)
    if not text:
        return ""

    original_len = len(text)
    lines = text.split('\n')
    filtered_lines = []

    for line in lines:
        stripped = line.strip()

        # Skip blank lines that came from stripping (preserve structure)
        if not stripped:
            filtered_lines.append('')
            continue

        # Rule 1: Standalone page number — line is only digits or "Page X" / "X of Y"
        if re.match(r'^\d+$', stripped) or re.match(r'^Page\s+\d+(\s+of\s+\d+)?$', stripped, re.IGNORECASE) or re.match(r'^\d+\s+of\s+\d+$', stripped, re.IGNORECASE):
            continue

        # Rule 2: Download artifact banner / watermarks
        if re.match(r'^(Downloaded from|Published by|Available online at)', stripped, re.IGNORECASE):
            continue

        # Rule 3: DOI / ISSN / ISBN metadata line
        if re.match(r'^(doi|DOI|ISSN|ISBN|arXiv)\s*[:.]', stripped, re.IGNORECASE):
            continue

        # Rule 4: Separator / decorative line — 3 or more non-alphanumeric chars
        if re.match(r'^[^a-zA-Z0-9]{3,}$', stripped):
            continue

        # Rule 5: Publisher permission & copyright / legal notices
        if re.search(r'(©|Copyright|grants permission|permission to reproduce|proper attribution|solely for use in|scholarly works\.?$|all rights reserved|licensed under|Creative Commons|CC BY)', stripped, re.IGNORECASE):
            continue

        # Rule 6: Repetitive headers/footers / conference / arXiv banners / footnotes
        if re.search(r'(arXiv:\d+|Conference on Neural|Proceedings of|International Conference on|IEEE Transactions|ACM Transactions|Equal contribution|Work performed while|Under review as a conference paper|Preprint\.? Under review)', stripped, re.IGNORECASE):
            continue

        # Rule 7: Author email blocks
        if '@' in stripped or re.search(r'\{[a-zA-Z0-9_,\s-]+\}@[a-zA-Z0-9.-]+', stripped):
            continue

        # Rule 8: Institutional affiliation blocks
        if re.search(r'^(Google Brain|Google Research|University of|Department of|School of|Institute of|Microsoft Research|Facebook|Meta AI|DeepMind|OpenAI|Laboratoire|Faculty of|College of)', stripped, re.IGNORECASE):
            continue

        filtered_lines.append(line)

    # Second pass: if Abstract heading is present, strip author metadata between Title and Abstract
    has_abstract = any(l.strip().lower() == 'abstract' for l in filtered_lines)
    if has_abstract:
        second_pass = []
        title_found = False
        abstract_found = False
        for line in filtered_lines:
            stripped = line.strip()
            if not stripped:
                second_pass.append(line)
                continue
            if stripped.lower() == 'abstract':
                abstract_found = True
            if not abstract_found:
                if not title_found:
                    title_found = True
                    second_pass.append(line)
                else:
                    # Skip author metadata lines between Title and Abstract
                    continue
            else:
                second_pass.append(line)
        filtered_lines = second_pass

    result = '\n'.join(filtered_lines).strip()
    # Re-collapse any triple newlines introduced by removed lines
    result = re.sub(r'\n{3,}', '\n\n', result)

    logger.debug("Cleaned text: %d → %d chars", original_len, len(result))
    return result


def is_meaningful_text(text: str, min_length: int = 50) -> bool:
    """
    Determine if a page contains enough useful text to index.

    Filters out pages that are purely figures, scanned images,
    tables of numbers, or other non-textual content by checking:
        1. Minimum character length threshold
        2. Minimum ratio of alphabetic characters (≥ 20%)

    Args:
        text:       Cleaned page text to evaluate.
        min_length: Minimum character count to qualify. Default: 50.

    Returns:
        True if page has meaningful, indexable textual content.
        False if the page is too short or predominantly non-alphabetic.
    """
    if text is None:
        return False

    stripped = text.strip()

    # Gate 1: Minimum length
    if len(stripped) < min_length:
        return False

    # Gate 2: Alphabetic character ratio must be at least 20%
    alpha_count = sum(1 for ch in stripped if ch.isalpha())
    if alpha_count / len(stripped) < 0.20:
        return False

    return True
