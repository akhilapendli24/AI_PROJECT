
"""
=========================================================
PROJECT: ConceptBridge AI
FILE: ai_engine.py

DESCRIPTION:
AI engine for PDF-based intelligent learning.

FEATURES:
1. Gemini API integration
2. PDF content retrieval
3. Question answering
4. PDF summarization
5. Concept explanation
6. MCQ generation
7. Important question generation
8. Chat-based interaction

TECHNOLOGIES:
- Google Gemini API
- Scikit-learn
- Python
=========================================================
"""

import logging
import re

from google import genai
from google.genai import types

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GEMINI_TEMPERATURE,
    GEMINI_MAX_OUTPUT_TOKENS,
    TOP_K_RESULTS,
    AI_SYSTEM_INSTRUCTION,
    DEFAULT_MCQ_COUNT,
    MIN_MCQ_COUNT,
    MAX_MCQ_COUNT,
    SUMMARY_MAX_CHUNKS
)


# =======================================================
# 1. LOGGING CONFIGURATION
# =======================================================

logger = logging.getLogger(__name__)


# =======================================================
# 2. GEMINI CLIENT
# =======================================================

def get_client(api_key=None):
    """
    Create and return Google Gemini API client.

    Args:
        api_key: Optional Gemini API key.

    Returns:
        Gemini client.
    """

    key = api_key or GEMINI_API_KEY

    if not key or not key.strip():

        raise ValueError(
            "Gemini API key is missing. "
            "Please configure GEMINI_API_KEY in your .env file."
        )

    try:

        client = genai.Client(
            api_key=key.strip()
        )

        return client

    except Exception as error:

        logger.exception(
            "Failed to initialize Gemini client."
        )

        raise RuntimeError(
            f"Gemini client initialization failed: {error}"
        ) from error


# =======================================================
# 3. GENERATE AI RESPONSE
# =======================================================

def generate_text(
    prompt,
    api_key=None,
    temperature=None,
    max_output_tokens=None
):
    """
    Generate AI text using Google Gemini.

    Args:
        prompt: Text prompt.
        api_key: Optional API key.
        temperature: AI response creativity.
        max_output_tokens: Maximum output tokens.

    Returns:
        Generated text.
    """

    if not prompt or not prompt.strip():

        raise ValueError(
            "Prompt cannot be empty."
        )

    client = get_client(api_key)

    temperature = (
        GEMINI_TEMPERATURE
        if temperature is None
        else temperature
    )

    max_output_tokens = (
        GEMINI_MAX_OUTPUT_TOKENS
        if max_output_tokens is None
        else max_output_tokens
    )

    try:

        response = client.models.generate_content(

            model=GEMINI_MODEL,

            contents=prompt,

            config=types.GenerateContentConfig(

                system_instruction=AI_SYSTEM_INSTRUCTION,

                temperature=temperature,

                max_output_tokens=max_output_tokens

            )

        )

        result = response.text

        if not result:

            raise RuntimeError(
                "Gemini returned an empty response. "
                "Try again with a different prompt."
            )

        return result.strip()

    except Exception as error:

        logger.exception(
            "Gemini text generation failed."
        )

        raise RuntimeError(
            f"AI generation failed: {error}"
        ) from error


# =======================================================
# 4. VALIDATE PDF CHUNKS
# =======================================================

def validate_chunks(chunks):
    """
    Check whether PDF chunks are available.
    """

    if not isinstance(chunks, list):

        raise TypeError(
            "PDF chunks must be provided as a list."
        )

    valid_chunks = []

    for chunk in chunks:

        if not isinstance(chunk, dict):
            continue

        text = chunk.get("text", "")

        if isinstance(text, str) and text.strip():

            valid_chunks.append(chunk)

    return valid_chunks


# =======================================================
# 5. RETRIEVE RELEVANT PDF CONTENT
# =======================================================

def retrieve_relevant_chunks(
    question,
    chunks,
    top_k=None
):
    """
    Retrieve relevant PDF chunks using TF-IDF
    and cosine similarity.

    Args:
        question: User question.
        chunks: Extracted PDF chunks.
        top_k: Number of relevant chunks.

    Returns:
        Ranked relevant chunks.
    """

    if not question or not question.strip():
        return []

    chunks = validate_chunks(chunks)

    if not chunks:
        return []

    if top_k is None:
        top_k = TOP_K_RESULTS

    if top_k <= 0:
        return []

    documents = [
        chunk["text"]
        for chunk in chunks
    ]

    try:

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=20000,
            sublinear_tf=True
        )

        matrix = vectorizer.fit_transform(
            documents + [question.strip()]
        )

        similarities = cosine_similarity(
            matrix[-1],
            matrix[:-1]
        ).flatten()

        ranked_indices = similarities.argsort()[::-1]

        results = []

        for index in ranked_indices[:top_k]:

            score = float(
                similarities[index]
            )

            if score <= 0:
                continue

            item = chunks[index].copy()

            item["score"] = score

            results.append(item)

        return results

    except ValueError as error:

        logger.warning(
            "TF-IDF retrieval failed: %s",
            error
        )

        return []


# =======================================================
# 6. BUILD PDF CONTEXT
# =======================================================

def build_context(relevant_chunks):
    """
    Convert relevant PDF chunks into AI-readable context.
    """

    if not relevant_chunks:
        return ""

    context_parts = []

    for index, chunk in enumerate(
        relevant_chunks,
        start=1
    ):

        filename = chunk.get(
            "filename",
            "Unknown PDF"
        )

        page = chunk.get(
            "page",
            "Unknown"
        )

        text = chunk.get(
            "text",
            ""
        )

        context_parts.append(
            f"""
SOURCE {index}

PDF FILE: {filename}

PAGE NUMBER: {page}

CONTENT:
{text}
"""
        )

    return "\n\n".join(context_parts)


# =======================================================
# 7. FORMAT SOURCE REFERENCES
# =======================================================

def format_sources(relevant_chunks):
    """
    Format PDF source information.
    """

    if not relevant_chunks:
        return "No PDF sources found."

    sources = []

    seen = set()

    for chunk in relevant_chunks:

        filename = chunk.get(
            "filename",
            "Unknown PDF"
        )

        page = chunk.get(
            "page",
            "Unknown"
        )

        source = f"{filename} - Page {page}"

        if source not in seen:

            sources.append(source)

            seen.add(source)

    return "\n".join(
        f"- {source}"
        for source in sources
    )


# =======================================================
# 8. ANSWER QUESTIONS FROM PDF
# =======================================================

def answer_question(
    question,
    chunks,
    api_key=None
):
    """
    Answer user questions using uploaded PDF content.

    Includes relevant PDF references.
    """

    if not question or not question.strip():

        raise ValueError(
            "Please enter a question."
        )

    relevant_chunks = retrieve_relevant_chunks(
        question,
        chunks
    )

    if not relevant_chunks:

        return (
            "I could not find relevant information "
            "in the uploaded PDF documents.\n\n"
            "Please try another question using "
            "keywords from your study material."
        )

    context = build_context(
        relevant_chunks
    )

    prompt = f"""
You are ConceptBridge AI, an educational PDF assistant.

Answer the student's question using the supplied PDF content.

IMPORTANT RULES:

1. Use the supplied PDF content as the primary source.
2. Give accurate and easy-to-understand answers.
3. Use simple English suitable for college students.
4. Organize answers with headings and bullet points.
5. Explain technical terms when necessary.
6. Never invent information from the PDF.
7. If the answer is unavailable in the context,
   clearly mention that.
8. Give practical examples when useful.
9. Do not claim that an unsupported answer came from the PDF.

UPLOADED PDF CONTEXT:

{context}

STUDENT QUESTION:

{question}

Provide a clear and structured answer.
"""

    answer = generate_text(
        prompt,
        api_key
    )

    sources = format_sources(
        relevant_chunks
    )

    return (
        f"{answer}\n\n"
        f"### PDF References\n"
        f"{sources}"
    )


# =======================================================
# 9. SUMMARIZE PDF DOCUMENT
# =======================================================

def summarize_pdf(
    chunks,
    api_key=None
):
    """
    Generate an educational summary of uploaded PDFs.
    """

    chunks = validate_chunks(chunks)

    if not chunks:

        return (
            "Please upload and process a PDF "
            "before generating a summary."
        )

    selected_chunks = chunks[:SUMMARY_MAX_CHUNKS]

    context = build_context(
        selected_chunks
    )

    prompt = f"""
You are an educational assistant.

Prepare a structured summary using the supplied PDF content.

SUMMARY REQUIREMENTS:

1. Introduction
2. Main topics
3. Important definitions
4. Key concepts
5. Important points
6. Examples from the content
7. Conclusion

Use simple English.

Make the summary useful for college students
preparing for examinations.

Do not invent facts or claim to summarize
content that is not supplied.

PDF CONTENT:

{context}

Generate the summary.
"""

    return generate_text(
        prompt,
        api_key
    )


# =======================================================
# 10. EXPLAIN A CONCEPT
# =======================================================

def explain_concept(
    concept,
    chunks,
    api_key=None
):
    """
    Explain a selected concept using uploaded PDFs.
    """

    if not concept or not concept.strip():

        raise ValueError(
            "Please enter a concept."
        )

    relevant_chunks = retrieve_relevant_chunks(
        concept,
        chunks
    )

    if not relevant_chunks:

        return (
            "No relevant information was found "
            "for this concept in your uploaded PDFs."
        )

    context = build_context(
        relevant_chunks
    )

    prompt = f"""
You are ConceptBridge AI.

Explain the following academic concept
using the supplied PDF content.

CONCEPT:

{concept}

PDF CONTENT:

{context}

PROVIDE THE FOLLOWING:

1. Simple definition.
2. Detailed explanation.
3. Important characteristics.
4. Two practical examples.
5. Important examination points.
6. Short conclusion.

Use easy English and clear headings.

Do not invent facts outside the supplied content.
"""

    answer = generate_text(
        prompt,
        api_key
    )

    return (
        f"{answer}\n\n"
        f"### PDF References\n"
        f"{format_sources(relevant_chunks)}"
    )


# =======================================================
# 11. GENERATE MCQ QUESTIONS
# =======================================================

def generate_mcqs(
    topic,
    chunks,
    api_key=None,
    count=DEFAULT_MCQ_COUNT
):
    """
    Generate multiple-choice questions using PDF content.
    """

    if not topic or not topic.strip():

        raise ValueError(
            "Please enter a topic."
        )

    if not isinstance(count, int):

        raise TypeError(
            "MCQ count must be an integer."
        )

    if not MIN_MCQ_COUNT <= count <= MAX_MCQ_COUNT:

        raise ValueError(
            f"MCQ count must be between "
            f"{MIN_MCQ_COUNT} and {MAX_MCQ_COUNT}."
        )

    relevant_chunks = retrieve_relevant_chunks(
        topic,
        chunks,
        top_k=TOP_K_RESULTS
    )

    if not relevant_chunks:

        return (
            "No relevant PDF information was found "
            "for this topic."
        )

    context = build_context(
        relevant_chunks
    )

    prompt = f"""
You are an educational MCQ question generator.

Generate exactly {count} multiple-choice questions.

TOPIC:

{topic}

PDF CONTENT:

{context}

FOR EACH QUESTION PROVIDE:

1. Question number.
2. Question.
3. Option A.
4. Option B.
5. Option C.
6. Option D.
7. Correct answer.
8. Short explanation.

REQUIREMENTS:

- Use only the supplied PDF content.
- Avoid repeated questions.
- Provide four meaningful options.
- Ensure only one correct answer.
- Use college-level academic questions.
- Include a mixture of easy and moderate questions.
- Do not invent unsupported facts.

Use clear formatting.
"""

    answer = generate_text(
        prompt,
        api_key
    )

    return (
        f"{answer}\n\n"
        f"### PDF References\n"
        f"{format_sources(relevant_chunks)}"
    )


# =======================================================
# 12. GENERATE IMPORTANT EXAM QUESTIONS
# =======================================================

def generate_important_questions(
    topic,
    chunks,
    api_key=None
):
    """
    Generate important academic questions
    from uploaded PDF content.
    """

    if not topic or not topic.strip():

        raise ValueError(
            "Please enter a topic."
        )

    relevant_chunks = retrieve_relevant_chunks(
        topic,
        chunks,
        top_k=TOP_K_RESULTS
    )

    if not relevant_chunks:

        return (
            "No relevant PDF content was found "
            "for the given topic."
        )

    context = build_context(
        relevant_chunks
    )

    prompt = f"""
You are an academic examination preparation assistant.

Generate useful examination practice questions
from the supplied PDF content.

TOPIC:

{topic}

PDF CONTENT:

{context}

GENERATE:

SECTION A:
Five short-answer questions.

SECTION B:
Five long-answer questions.

SECTION C:
Three application-based questions.

REQUIREMENTS:

1. Use the supplied PDF content.
2. Avoid repeated questions.
3. Use clear academic language.
4. Cover different concepts.
5. Do not guarantee that questions will appear
   in actual examinations.
6. Do not invent unsupported topics.

Provide well-organized questions.
"""

    answer = generate_text(
        prompt,
        api_key
    )

    return (
        f"{answer}\n\n"
        f"### PDF References\n"
        f"{format_sources(relevant_chunks)}"
    )


# =======================================================
# 13. GENERAL CONCEPT QUESTION ANSWERING
# =======================================================

def general_ai_response(
    question,
    api_key=None
):
    """
    Answer general educational questions
    without requiring uploaded PDFs.
    """

    if not question or not question.strip():

        raise ValueError(
            "Please enter your question."
        )

    prompt = f"""
You are ConceptBridge AI, an educational assistant.

Answer the following student question.

QUESTION:

{question}

REQUIREMENTS:

1. Use simple English.
2. Explain difficult terms.
3. Provide two examples when appropriate.
4. Organize the answer with headings.
5. Be accurate and clear.
6. Mention uncertainty when necessary.

Provide a helpful educational answer.
"""

    return generate_text(
        prompt,
        api_key
    )


# =======================================================
# 14. CONVERSATION-BASED PDF QUESTION ANSWERING
# =======================================================

def chat_with_pdf(
    question,
    chunks,
    chat_history=None,
    api_key=None
):
    """
    Answer a PDF-related question with previous
    conversation context.
    """

    if not question or not question.strip():

        raise ValueError(
            "Please enter a question."
        )

    relevant_chunks = retrieve_relevant_chunks(
        question,
        chunks
    )

    if not relevant_chunks:

        return (
            "I could not find relevant information "
            "in your uploaded PDFs."
        )

    context = build_context(
        relevant_chunks
    )

    history_text = ""

    if chat_history:

        recent_messages = chat_history[-10:]

        history_parts = []

        for message in recent_messages:

            if not isinstance(message, dict):
                continue

            role = message.get(
                "role",
                "user"
            )

            content = message.get(
                "content",
                ""
            )

            if role in ("user", "assistant") and content:

                history_parts.append(
                    f"{role.upper()}: {content}"
                )

        history_text = "\n".join(
            history_parts
        )

    prompt = f"""
You are ConceptBridge AI.

Answer the student's current question
using the supplied PDF context.

PREVIOUS CONVERSATION:

{history_text}

PDF CONTEXT:

{context}

CURRENT QUESTION:

{question}

RULES:

- Use the PDF as your primary source.
- Maintain conversation continuity.
- Use simple English.
- Do not invent information.
- Explain concepts clearly.
- Mention relevant page numbers.
"""

    answer = generate_text(
        prompt,
        api_key
    )

    return (
        f"{answer}\n\n"
        f"### PDF References\n"
        f"{format_sources(relevant_chunks)}"
    )


# =======================================================
# 15. END OF AI ENGINE
# =======================================================
