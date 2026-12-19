
"""
=========================================================
PROJECT: ConceptBridge AI
FILE: database.py

DESCRIPTION:
SQLite database management system.

FEATURES:
1. Database connection
2. Chat history management
3. PDF document management
4. Save questions and answers
5. Retrieve conversations
6. Delete chat records
7. Clear chat history
8. Database initialization

DATABASE: SQLite
=========================================================
"""

import sqlite3
import logging

from datetime import datetime
from contextlib import contextmanager

from config import (
    DATABASE_PATH,
    DATABASE_TIMEOUT,
    DATABASE_TABLE_CHAT,
    DATABASE_TABLE_DOCUMENTS
)


# =======================================================
# 1. LOGGING CONFIGURATION
# =======================================================

logger = logging.getLogger(__name__)


# =======================================================
# 2. DATABASE CONNECTION
# =======================================================

@contextmanager
def get_connection():
    """
    Create and manage SQLite database connection.

    Automatically commits successful operations
    and rolls back failed operations.
    """

    connection = None

    try:

        connection = sqlite3.connect(
            str(DATABASE_PATH),
            timeout=DATABASE_TIMEOUT
        )

        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        yield connection

        connection.commit()

    except sqlite3.Error:

        if connection:
            connection.rollback()

        logger.exception(
            "Database operation failed."
        )

        raise

    except Exception:

        if connection:
            connection.rollback()

        raise

    finally:

        if connection:
            connection.close()


# =======================================================
# 3. INITIALIZE DATABASE
# =======================================================

def initialize_database():
    """
    Create all required database tables.

    Tables:
    1. chat_history
    2. uploaded_documents
    """

    with get_connection() as connection:

        cursor = connection.cursor()

        # -----------------------------------------------
        # CHAT HISTORY TABLE
        # -----------------------------------------------

        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS
            {DATABASE_TABLE_CHAT} (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                question TEXT NOT NULL,

                answer TEXT NOT NULL,

                created_at TEXT NOT NULL

            )
        """)

        # -----------------------------------------------
        # UPLOADED DOCUMENTS TABLE
        # -----------------------------------------------

        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS
            {DATABASE_TABLE_DOCUMENTS} (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                filename TEXT NOT NULL,

                total_pages INTEGER DEFAULT 0,

                total_chunks INTEGER DEFAULT 0,

                total_characters INTEGER DEFAULT 0,

                uploaded_at TEXT NOT NULL

            )
        """)

        # -----------------------------------------------
        # CREATE INDEX
        # -----------------------------------------------

        cursor.execute(f"""
            CREATE INDEX IF NOT EXISTS
            idx_chat_created_at

            ON {DATABASE_TABLE_CHAT}(created_at)
        """)

        cursor.execute(f"""
            CREATE INDEX IF NOT EXISTS
            idx_document_filename

            ON {DATABASE_TABLE_DOCUMENTS}(filename)
        """)


# =======================================================
# 4. SAVE CHAT HISTORY
# =======================================================

def save_chat(question, answer):
    """
    Save user question and AI answer.

    Args:
        question: User question.
        answer: Generated AI answer.

    Returns:
        ID of inserted chat record.
    """

    if not isinstance(question, str) or not question.strip():

        raise ValueError(
            "Question cannot be empty."
        )

    if not isinstance(answer, str) or not answer.strip():

        raise ValueError(
            "Answer cannot be empty."
        )

    created_at = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    with get_connection() as connection:

        cursor = connection.cursor()

        cursor.execute(
            f"""
            INSERT INTO {DATABASE_TABLE_CHAT}
            (
                question,
                answer,
                created_at
            )
            VALUES (?, ?, ?)
            """,
            (
                question.strip(),
                answer.strip(),
                created_at
            )
        )

        return cursor.lastrowid


# =======================================================
# 5. GET ALL CHAT HISTORY
# =======================================================

def get_chat_history(limit=None):
    """
    Retrieve previous conversations.

    Args:
        limit: Maximum number of records.
               None returns all records.

    Returns:
        List of tuples in the format expected
        by the Streamlit application.
    """

    with get_connection() as connection:

        cursor = connection.cursor()

        if limit is not None:

            if not isinstance(limit, int) or limit <= 0:

                raise ValueError(
                    "Limit must be a positive integer."
                )

            cursor.execute(
                f"""
                SELECT
                    id,
                    question,
                    answer,
                    created_at

                FROM {DATABASE_TABLE_CHAT}

                ORDER BY id DESC

                LIMIT ?
                """,
                (limit,)
            )

        else:

            cursor.execute(
                f"""
                SELECT
                    id,
                    question,
                    answer,
                    created_at

                FROM {DATABASE_TABLE_CHAT}

                ORDER BY id DESC
                """
            )

        records = cursor.fetchall()

        return [
            (
                record["id"],
                record["question"],
                record["answer"],
                record["created_at"]
            )
            for record in records
        ]


# =======================================================
# 6. GET CHAT BY ID
# =======================================================

def get_chat_by_id(chat_id):
    """
    Retrieve one conversation using its ID.
    """

    with get_connection() as connection:

        cursor = connection.cursor()

        cursor.execute(
            f"""
            SELECT
                id,
                question,
                answer,
                created_at

            FROM {DATABASE_TABLE_CHAT}

            WHERE id = ?
            """,
            (chat_id,)
        )

        record = cursor.fetchone()

        if record is None:
            return None

        return dict(record)


# =======================================================
# 7. DELETE INDIVIDUAL CHAT
# =======================================================

def delete_chat(chat_id):
    """
    Delete one conversation using its ID.

    Returns:
        True if a record was deleted.
        False if no record was found.
    """

    with get_connection() as connection:

        cursor = connection.cursor()

        cursor.execute(
            f"""
            DELETE FROM {DATABASE_TABLE_CHAT}

            WHERE id = ?
            """,
            (chat_id,)
        )

        return cursor.rowcount > 0


# =======================================================
# 8. CLEAR ALL CHAT HISTORY
# =======================================================

def clear_chat_history():
    """
    Delete all previous chat records.
    """

    with get_connection() as connection:

        cursor = connection.cursor()

        cursor.execute(
            f"""
            DELETE FROM {DATABASE_TABLE_CHAT}
            """
        )

        return cursor.rowcount


# =======================================================
# 9. COUNT CHAT RECORDS
# =======================================================

def get_chat_count():
    """
    Return total number of saved conversations.
    """

    with get_connection() as connection:

        cursor = connection.cursor()

        cursor.execute(
            f"""
            SELECT COUNT(*)

            FROM {DATABASE_TABLE_CHAT}
            """
        )

        result = cursor.fetchone()

        return result[0]


# =======================================================
# 10. SEARCH CHAT HISTORY
# =======================================================

def search_chat_history(keyword):
    """
    Search previous conversations by question
    or answer content.
    """

    if not keyword or not keyword.strip():
        return []

    search_value = f"%{keyword.strip()}%"

    with get_connection() as connection:

        cursor = connection.cursor()

        cursor.execute(
            f"""
            SELECT
                id,
                question,
                answer,
                created_at

            FROM {DATABASE_TABLE_CHAT}

            WHERE question LIKE ?
            OR answer LIKE ?

            ORDER BY id DESC
            """,
            (
                search_value,
                search_value
            )
        )

        records = cursor.fetchall()

        return [
            (
                record["id"],
                record["question"],
                record["answer"],
                record["created_at"]
            )
            for record in records
        ]


# =======================================================
# 11. SAVE UPLOADED PDF DETAILS
# =======================================================

def save_uploaded_document(
    filename,
    total_pages=0,
    total_chunks=0,
    total_characters=0
):
    """
    Store uploaded PDF information in database.
    """

    if not filename or not filename.strip():

        raise ValueError(
            "PDF filename cannot be empty."
        )

    values = (
        filename.strip(),
        int(total_pages),
        int(total_chunks),
        int(total_characters),
        datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    )

    if any(value < 0 for value in values[1:4]):

        raise ValueError(
            "PDF statistics cannot be negative."
        )

    with get_connection() as connection:

        cursor = connection.cursor()

        cursor.execute(
            f"""
            INSERT INTO {DATABASE_TABLE_DOCUMENTS}
            (
                filename,
                total_pages,
                total_chunks,
                total_characters,
                uploaded_at
            )

            VALUES (?, ?, ?, ?, ?)
            """,
            values
        )

        return cursor.lastrowid


# =======================================================
# 12. GET UPLOADED PDF DOCUMENTS
# =======================================================

def get_uploaded_documents():
    """
    Retrieve uploaded PDF document information.
    """

    with get_connection() as connection:

        cursor = connection.cursor()

        cursor.execute(
            f"""
            SELECT
                id,
                filename,
                total_pages,
                total_chunks,
                total_characters,
                uploaded_at

            FROM {DATABASE_TABLE_DOCUMENTS}

            ORDER BY id DESC
            """
        )

        records = cursor.fetchall()

        return [
            dict(record)
            for record in records
        ]


# =======================================================
# 13. DELETE UPLOADED PDF RECORD
# =======================================================

def delete_uploaded_document(document_id):
    """
    Delete PDF metadata using document ID.

    This removes the database record only.
    It does not delete any physical PDF file.
    """

    with get_connection() as connection:

        cursor = connection.cursor()

        cursor.execute(
            f"""
            DELETE FROM {DATABASE_TABLE_DOCUMENTS}

            WHERE id = ?
            """,
            (document_id,)
        )

        return cursor.rowcount > 0


# =======================================================
# 14. COUNT UPLOADED DOCUMENTS
# =======================================================

def get_document_count():
    """
    Return total number of uploaded PDF records.
    """

    with get_connection() as connection:

        cursor = connection.cursor()

        cursor.execute(
            f"""
            SELECT COUNT(*)

            FROM {DATABASE_TABLE_DOCUMENTS}
            """
        )

        return cursor.fetchone()[0]


# =======================================================
# 15. GET DATABASE STATISTICS
# =======================================================

def get_database_statistics():
    """
    Return overall database statistics.
    """

    return {

        "total_chats": get_chat_count(),

        "total_documents": get_document_count(),

        "database_name": str(DATABASE_PATH.name),

        "database_exists": DATABASE_PATH.exists()

    }


# =======================================================
# 16. END OF DATABASE FILE
# =======================================================
