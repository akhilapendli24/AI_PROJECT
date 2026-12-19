
"""
=========================================================
PROJECT: ConceptBridge AI
FILE: pdf_processor.py

DESCRIPTION:
Handles PDF validation, text extraction, text cleaning,
page processing and text chunk generation.

LIBRARY:
pypdf
=========================================================
"""

import re
import logging
from pathlib import Path

from pypdf import PdfReader

from config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    MIN_CHUNK_SIZE,
    MAX_FILE_SIZE_BYTES,
    MAX_PAGES_PER_DOCUMENT,
    SKIP_EMPTY_PAGES
)


# =======================================================
# 1. LOGGING CONFIGURATION
# =======================================================

logger = logging.getLogger(__name__)


# =======================================================
# 2. PDF FILE VALIDATION
# =======================================================

def validate_pdf_file(uploaded_file):
    """
    Validate uploaded PDF files.

    Checks:
    - File availability
    - PDF extension
    - File size
    - PDF header
    """

    if uploaded_file is None:
        raise ValueError("No PDF file was provided.")

    filename = getattr(
        uploaded_file,
        "name",
        ""
    )

    if not filename:
        raise ValueError("Invalid PDF filename.")

    if Path(filename).suffix.lower() != ".pdf":
        raise ValueError(
            f"{filename} is not a PDF file."
        )

    file_size = getattr(
        uploaded_file,
        "size",
        None
    )

    if file_size is not None:

        if file_size <= 0:
            raise ValueError(
                f"{filename} is empty."
            )

        if file_size > MAX_FILE_SIZE_BYTES:
            raise ValueError(
                f"{filename} exceeds the maximum "
                "allowed file size."
            )

    try:
        uploaded_file.seek(0)

        header = uploaded_file.read(5)

        uploaded_file.seek(0)

        if header != b"%PDF-":
            raise ValueError(
                f"{filename} is not a valid PDF file."
            )

    except Exception as error:

        try:
            uploaded_file.seek(0)
        except Exception:
            pass

        if isinstance(error, ValueError):
            raise

        raise ValueError(
            f"Unable to validate {filename}: {error}"
        )


# =======================================================
# 3. TEXT CLEANING
# =======================================================

def clean_text(text):
    """
    Clean extracted PDF text.

    Removes unnecessary spaces, repeated blank lines
    and unwanted control characters.
    """

    if not text:
        return ""

    # Normalize line endings.
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove unwanted control characters.
    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
        " ",
        text
    )

    # Replace multiple spaces and tabs.
    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    # Remove unnecessary spaces around newlines.
    text = re.sub(
        r" *\n *",
        "\n",
        text
    )

    # Limit excessive blank lines.
    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    return text.strip()


# =======================================================
# 4. EXTRACT TEXT FROM PDF
# =======================================================

def extract_pdf_text(uploaded_file):
    """
    Extract text from each page of an uploaded PDF.

    Returns:
        List of dictionaries containing page number
        and extracted text.
    """

    validate_pdf_file(uploaded_file)

    pages = []

    filename = getattr(
        uploaded_file,
        "name",
        "unknown.pdf"
    )

    try:

        uploaded_file.seek(0)

        reader = PdfReader(uploaded_file)

        # Check encrypted PDF.
        if reader.is_encrypted:

            raise ValueError(
                f"{filename} is password protected."
            )

        total_pages = len(reader.pages)

        if total_pages == 0:

            raise ValueError(
                f"{filename} contains no pages."
            )

        if total_pages > MAX_PAGES_PER_DOCUMENT:

            raise ValueError(
                f"{filename} exceeds the maximum "
                f"page limit of {MAX_PAGES_PER_DOCUMENT}."
            )

        # Extract each page separately.
        for page_number, page in enumerate(
            reader.pages,
            start=1
        ):

            try:

                extracted_text = page.extract_text()

                extracted_text = clean_text(
                    extracted_text
                )

                if SKIP_EMPTY_PAGES and not extracted_text:
                    continue

                if extracted_text:

                    pages.append({
                        "page": page_number,
                        "text": extracted_text,
                        "filename": filename
                    })

            except Exception as error:

                logger.warning(
                    "Could not extract page %s "
                    "from %s: %s",
                    page_number,
                    filename,
                    error
                )

                continue

        if not pages:

            raise ValueError(
                f"No readable text found in {filename}. "
                "The PDF may contain scanned images. "
                "OCR support is required for such files."
            )

        return pages

    except ValueError:
        raise

    except Exception as error:

        raise ValueError(
            f"Failed to process {filename}: {error}"
        ) from error

    finally:

        try:
            uploaded_file.seek(0)
        except Exception:
            pass


# =======================================================
# 5. CREATE TEXT CHUNKS
# =======================================================

def create_chunks(pages, filename=None):
    """
    Divide extracted PDF text into smaller chunks.

    Each chunk maintains:
    - Original filename
    - Original page number
    - Text content
    - Chunk index

    Overlapping text helps preserve context between
    consecutive chunks.
    """

    if not isinstance(pages, list):
        raise TypeError(
            "Pages must be provided as a list."
        )

    if CHUNK_SIZE <= 0:
        raise ValueError(
            "CHUNK_SIZE must be greater than zero."
        )

    if CHUNK_OVERLAP < 0:
        raise ValueError(
            "CHUNK_OVERLAP cannot be negative."
        )

    if CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError(
            "CHUNK_OVERLAP must be smaller than CHUNK_SIZE."
        )

    chunks = []

    chunk_index = 0

    for page_data in pages:

        if not isinstance(page_data, dict):
            continue

        text = clean_text(
            page_data.get("text", "")
        )

        if not text:
            continue

        page_number = page_data.get(
            "page",
            0
        )

        current_filename = (
            page_data.get("filename")
            or filename
            or "unknown.pdf"
        )

        start = 0

        text_length = len(text)

        while start < text_length:

            end = min(
                start + CHUNK_SIZE,
                text_length
            )

            chunk_text = text[start:end].strip()

            if chunk_text and len(chunk_text) >= MIN_CHUNK_SIZE:

                chunks.append({

                    "chunk_id": chunk_index,

                    "filename": current_filename,

                    "page": page_number,

                    "text": chunk_text,

                    "start_position": start,

                    "end_position": end

                })

                chunk_index += 1

            if end >= text_length:
                break

            start = end - CHUNK_OVERLAP

    return chunks


# =======================================================
# 6. PROCESS SINGLE PDF
# =======================================================

def process_single_pdf(uploaded_file):
    """
    Process one uploaded PDF.

    Returns:
        Dictionary containing file information,
        extracted pages and text chunks.
    """

    pages = extract_pdf_text(uploaded_file)

    filename = uploaded_file.name

    chunks = create_chunks(
        pages,
        filename
    )

    total_characters = sum(
        len(page["text"])
        for page in pages
    )

    return {

        "filename": filename,

        "total_pages": len(pages),

        "total_chunks": len(chunks),

        "total_characters": total_characters,

        "pages": pages,

        "chunks": chunks

    }


# =======================================================
# 7. PROCESS MULTIPLE PDF FILES
# =======================================================

def process_uploaded_pdfs(uploaded_files):
    """
    Process multiple uploaded PDF documents.

    Returns:
        all_chunks:
            Combined text chunks from all PDFs.

        processed_files:
            Details of successfully processed PDFs.
    """

    if not uploaded_files:

        raise ValueError(
            "Please upload at least one PDF document."
        )

    all_chunks = []

    processed_files = []

    errors = []

    for uploaded_file in uploaded_files:

        try:

            result = process_single_pdf(
                uploaded_file
            )

            all_chunks.extend(
                result["chunks"]
            )

            processed_files.append({

                "filename": result["filename"],

                "pages": result["total_pages"],

                "chunks": result["total_chunks"],

                "characters": result["total_characters"]

            })

        except Exception as error:

            errors.append({

                "filename": getattr(
                    uploaded_file,
                    "name",
                    "Unknown file"
                ),

                "error": str(error)

            })

            logger.exception(
                "PDF processing failed."
            )

    if not all_chunks:

        error_messages = "\n".join(
            f"{item['filename']}: {item['error']}"
            for item in errors
        )

        raise ValueError(
            "No PDF documents could be processed.\n"
            + error_messages
        )

    return all_chunks, processed_files


# =======================================================
# 8. GET PDF STATISTICS
# =======================================================

def get_pdf_statistics(chunks):
    """
    Calculate statistics about processed PDF chunks.
    """

    if not chunks:
        return {
            "total_chunks": 0,
            "total_pages": 0,
            "total_files": 0,
            "total_characters": 0
        }

    filenames = set()

    pages = set()

    total_characters = 0

    for chunk in chunks:

        filenames.add(
            chunk.get("filename", "unknown.pdf")
        )

        pages.add((
            chunk.get("filename"),
            chunk.get("page")
        ))

        total_characters += len(
            chunk.get("text", "")
        )

    return {

        "total_chunks": len(chunks),

        "total_pages": len(pages),

        "total_files": len(filenames),

        "total_characters": total_characters

    }


# =======================================================
# 9. SEARCH TEXT INSIDE PDF CHUNKS
# =======================================================

def search_pdf_text(chunks, keyword):
    """
    Search for a keyword in extracted PDF content.

    Returns matching chunks.
    """

    if not keyword or not keyword.strip():
        return []

    keyword = keyword.strip().lower()

    results = []

    for chunk in chunks:

        text = chunk.get(
            "text",
            ""
        )

        if keyword in text.lower():

            results.append(chunk)

    return results


# =======================================================
# 10. COMBINE PAGE TEXT
# =======================================================

def combine_page_text(pages):
    """
    Combine extracted text from multiple pages.
    """

    if not pages:
        return ""

    combined_text = []

    for page in pages:

        combined_text.append(
            f"\n--- Page {page['page']} ---\n"
            f"{page['text']}"
        )

    return "\n".join(combined_text)


# =======================================================
# END OF PDF PROCESSOR
# =======================================================
