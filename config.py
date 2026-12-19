
"""
=========================================================
PROJECT: ConceptBridge AI
FILE: config.py
DESCRIPTION:
Central configuration file for the application.
Manages API settings, PDF processing, database,
AI model settings and application configuration.
=========================================================
"""

import os
from pathlib import Path
from dotenv import load_dotenv


# =======================================================
# 1. PROJECT DIRECTORY
# =======================================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")


# =======================================================
# 2. APPLICATION CONFIGURATION
# =======================================================

APP_NAME = "ConceptBridge AI"

APP_VERSION = "1.0.0"

APP_DESCRIPTION = (
    "An AI-powered PDF learning assistant "
    "that helps students understand study materials."
)

APP_ICON = "📚"

APP_LAYOUT = "wide"

APP_INITIAL_SIDEBAR_STATE = "expanded"


# =======================================================
# 3. GOOGLE GEMINI API CONFIGURATION
# =======================================================

GEMINI_API_KEY = os.getenv(
    "GEMINI_API_KEY",
    ""
).strip()

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
).strip()

GEMINI_TEMPERATURE = 0.3

GEMINI_MAX_OUTPUT_TOKENS = 4096

GEMINI_TIMEOUT_SECONDS = 60


# =======================================================
# 4. PDF UPLOAD CONFIGURATION
# =======================================================

ALLOWED_FILE_TYPES = ["pdf"]

MAX_FILE_SIZE_MB = 20

MAX_FILE_SIZE_BYTES = (
    MAX_FILE_SIZE_MB * 1024 * 1024
)

MAX_UPLOAD_FILES = 10

ALLOW_MULTIPLE_FILES = True


# =======================================================
# 5. PDF TEXT EXTRACTION CONFIGURATION
# =======================================================

PDF_TEXT_ENCODING = "utf-8"

SKIP_EMPTY_PAGES = True

MAX_PAGES_PER_DOCUMENT = 500


# =======================================================
# 6. TEXT CHUNKING CONFIGURATION
# =======================================================

CHUNK_SIZE = 1000

CHUNK_OVERLAP = 150

MIN_CHUNK_SIZE = 50

# Ensure chunk overlap is smaller than chunk size.
if CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError(
        "CHUNK_OVERLAP must be smaller than CHUNK_SIZE."
    )

if CHUNK_SIZE <= 0:
    raise ValueError(
        "CHUNK_SIZE must be greater than zero."
    )


# =======================================================
# 7. AI RETRIEVAL CONFIGURATION
# =======================================================

TOP_K_RESULTS = 5

SIMILARITY_THRESHOLD = 0.0

USE_TFIDF_RETRIEVAL = True

STOP_WORDS_LANGUAGE = "english"


# =======================================================
# 8. DATABASE CONFIGURATION
# =======================================================

DATABASE_NAME = "conceptbridge.db"

DATABASE_PATH = BASE_DIR / DATABASE_NAME

DATABASE_TIMEOUT = 30

DATABASE_TABLE_CHAT = "chat_history"

DATABASE_TABLE_DOCUMENTS = "uploaded_documents"


# =======================================================
# 9. CHAT CONFIGURATION
# =======================================================

MAX_CHAT_HISTORY = 50

ENABLE_CHAT_HISTORY = True

SAVE_CHAT_HISTORY = True


# =======================================================
# 10. AI RESPONSE CONFIGURATION
# =======================================================

AI_SYSTEM_INSTRUCTION = """
You are ConceptBridge AI, an intelligent educational
assistant designed to help college students.

Your responsibilities:

1. Answer questions clearly and accurately.
2. Explain difficult concepts in simple English.
3. Use uploaded PDF information when available.
4. Provide examples when explaining concepts.
5. Generate educational summaries.
6. Generate multiple-choice questions.
7. Generate important examination questions.
8. Avoid inventing facts or unsupported information.
9. Mention when information is unavailable in the
   supplied PDF.
10. Organize answers using suitable headings and points.

Your goal is to make learning easier and more effective.
"""


# =======================================================
# 11. SUMMARY CONFIGURATION
# =======================================================

SUMMARY_TEMPERATURE = 0.3

SUMMARY_MAX_CHUNKS = 20

SUMMARY_FORMAT = [
    "Introduction",
    "Main Topics",
    "Important Definitions",
    "Key Points",
    "Conclusion"
]


# =======================================================
# 12. MCQ GENERATOR CONFIGURATION
# =======================================================

DEFAULT_MCQ_COUNT = 5

MIN_MCQ_COUNT = 3

MAX_MCQ_COUNT = 15

MCQ_OPTIONS_COUNT = 4


# =======================================================
# 13. IMPORTANT QUESTIONS CONFIGURATION
# =======================================================

SHORT_QUESTION_COUNT = 5

LONG_QUESTION_COUNT = 5

APPLICATION_QUESTION_COUNT = 3


# =======================================================
# 14. FILE AND FOLDER CONFIGURATION
# =======================================================

UPLOAD_FOLDER = BASE_DIR / "uploads"

LOG_FOLDER = BASE_DIR / "logs"

# Create required folders when the application starts.
UPLOAD_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

LOG_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)


# =======================================================
# 15. ENVIRONMENT VALIDATION
# =======================================================

def validate_api_key():
    """
    Check whether the Gemini API key is configured.
    """

    if not GEMINI_API_KEY:
        return False

    if GEMINI_API_KEY == "YOUR_GEMINI_API_KEY_HERE":
        return False

    return True


def get_application_settings():
    """
    Return important application settings.
    """

    return {
        "app_name": APP_NAME,
        "app_version": APP_VERSION,
        "model": GEMINI_MODEL,
        "max_file_size_mb": MAX_FILE_SIZE_MB,
        "max_upload_files": MAX_UPLOAD_FILES,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "top_k_results": TOP_K_RESULTS,
        "database_path": str(DATABASE_PATH),
        "api_key_configured": validate_api_key()
    }


# =======================================================
# 16. CONFIGURATION STATUS
# =======================================================

def get_configuration_status():
    """
    Return configuration status without exposing
    the actual API key.
    """

    return {
        "application": APP_NAME,
        "version": APP_VERSION,
        "gemini_model": GEMINI_MODEL,
        "api_key_status": (
            "Configured"
            if validate_api_key()
            else "Not Configured"
        ),
        "database_status": "Ready",
        "upload_folder_exists": UPLOAD_FOLDER.exists(),
        "log_folder_exists": LOG_FOLDER.exists()
    }


# =======================================================
# END OF CONFIGURATION FILE
# =======================================================
