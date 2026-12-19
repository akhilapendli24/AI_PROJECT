
import streamlit as st
from html import escape
from datetime import datetime


def apply_custom_css():
    """Apply custom styling to the Streamlit application."""

    st.markdown(
        """
        <style>
        .main {
            padding-top: 1rem;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1200px;
        }

        .main-title {
            font-size: 2.2rem;
            font-weight: 700;
            color: #2563eb;
            margin-bottom: 0.3rem;
        }

        .main-subtitle {
            font-size: 1rem;
            color: #64748b;
            margin-bottom: 1.5rem;
        }

        .metric-card {
            background-color: #f1f5f9;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            min-height: 115px;
        }

        .metric-value {
            font-size: 1.8rem;
            font-weight: 700;
            color: #2563eb;
        }

        .metric-label {
            font-size: 0.9rem;
            color: #475569;
            margin-top: 5px;
        }

        .answer-card {
            background-color: #f8fafc;
            border-left: 4px solid #2563eb;
            border-radius: 8px;
            padding: 18px;
            margin-top: 12px;
            margin-bottom: 12px;
        }

        .section-heading {
            font-size: 1.35rem;
            font-weight: 650;
            margin-top: 1rem;
            margin-bottom: 0.8rem;
        }

        div[data-testid="stMetric"] {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            padding: 12px;
            border-radius: 10px;
        }

        div.stButton > button {
            border-radius: 8px;
            font-weight: 600;
        }

        </style>
        """,
        unsafe_allow_html=True
    )


def display_header(
    title="ConceptBridge AI",
    subtitle="Your AI-powered PDF learning assistant"
):
    """Display the application title and subtitle."""

    safe_title = escape(str(title))
    safe_subtitle = escape(str(subtitle))

    st.markdown(
        f"""
        <div class="main-title">{safe_title}</div>
        <div class="main-subtitle">{safe_subtitle}</div>
        """,
        unsafe_allow_html=True
    )


def display_metric_cards(total_files=0, total_pages=0, total_chunks=0):
    """Display document statistics using three metric cards."""

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-value">{int(total_files)}</div>
                <div class="metric-label">Uploaded PDFs</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-value">{int(total_pages)}</div>
                <div class="metric-label">Total Pages</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-value">{int(total_chunks)}</div>
                <div class="metric-label">Text Chunks</div>
            </div>
            """,
            unsafe_allow_html=True
        )


def display_answer(answer, title="AI Answer"):
    """Display an AI-generated answer in a styled section."""

    st.markdown(f"### {title}")

    if answer is None or not str(answer).strip():
        st.info("No answer was generated. Please try again.")
        return

    st.markdown(
        '<div class="answer-card">',
        unsafe_allow_html=True
    )

    st.markdown(str(answer))

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )


def display_error(message):
    """Display an error message."""

    st.error(str(message))


def display_success(message):
    """Display a success message."""

    st.success(str(message))


def display_info(message):
    """Display an informational message."""

    st.info(str(message))


def display_warning(message):
    """Display a warning message."""

    st.warning(str(message))


def format_file_size(size_in_bytes):
    """Convert file size from bytes into a readable format."""

    try:
        size = float(size_in_bytes)

        if size < 0:
            return "Unknown size"

        if size < 1024:
            return f"{size:.0f} B"

        if size < 1024 ** 2:
            return f"{size / 1024:.2f} KB"

        if size < 1024 ** 3:
            return f"{size / (1024 ** 2):.2f} MB"

        return f"{size / (1024 ** 3):.2f} GB"

    except (TypeError, ValueError):
        return "Unknown size"


def format_datetime(value):
    """Format a database datetime value for display."""

    if not value:
        return "Not available"

    try:
        if isinstance(value, datetime):
            parsed_datetime = value
        else:
            parsed_datetime = datetime.fromisoformat(
                str(value).replace("Z", "+00:00")
            )

        return parsed_datetime.strftime("%d-%m-%Y %I:%M %p")

    except (ValueError, TypeError):
        return str(value)


def truncate_text(text, max_length=200):
    """Shorten long text without cutting off the display."""

    if text is None:
        return ""

    text = str(text).strip()

    if len(text) <= max_length:
        return text

    return text[:max_length].rstrip() + "..."


def display_sources(sources):
    """Display source references returned by the AI engine."""

    if not sources:
        st.caption("No document source references available.")
        return

    with st.expander("View PDF Sources", expanded=False):

        for index, source in enumerate(sources, start=1):

            if isinstance(source, dict):
                filename = source.get("filename", "Unknown PDF")
                page = source.get("page", "Unknown")
                score = source.get("score")

                st.markdown(
                    f"**{index}. {filename}** — Page {page}"
                )

                if score is not None:
                    st.caption(f"Relevance score: {float(score):.3f}")

            else:
                st.write(f"{index}. {source}")


def display_document_details(processed_files):
    """Display details of successfully processed PDF files."""

    if not processed_files:
        st.info("No processed PDF documents available.")
        return

    st.markdown("### Processed PDF Documents")

    for document in processed_files:

        filename = document.get("filename", "Unknown PDF")
        pages = document.get("pages", 0)
        chunks = document.get("chunks", 0)
        characters = document.get("characters", 0)

        with st.expander(f"📄 {filename}"):

            col1, col2, col3 = st.columns(3)

            col1.metric("Pages", pages)
            col2.metric("Chunks", chunks)
            col3.metric("Characters", f"{characters:,}")


def display_empty_state(
    title="No documents uploaded",
    message="Upload a PDF document to get started."
):
    """Display a simple empty-state message."""

    st.info(f"**{title}**\n\n{message}")


def safe_filename(filename):
    """Remove unsafe characters from a filename."""

    if not filename:
        return "document.pdf"

    filename = str(filename).replace("\\", "/").split("/")[-1]

    allowed_characters = (
        "abcdefghijklmnopqrstuvwxyz"
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "0123456789"
        "._- "
    )

    cleaned = "".join(
        character
        for character in filename
        if character in allowed_characters
    )

    cleaned = cleaned.strip(" .")

    return cleaned or "document.pdf"
