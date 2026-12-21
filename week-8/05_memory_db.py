import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chat_memory.db"


# ----------------------------------
# Database Connection
# ----------------------------------

def get_connection():
    return sqlite3.connect(DB_PATH)


# ----------------------------------
# Create Table
# ----------------------------------

def initialize_db():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()

    print("Memory database initialized!")


# ----------------------------------
# Save Conversation
# ----------------------------------

def save_message(session_id, question, answer):

    with get_connection() as conn:

        conn.execute(
            """
            INSERT INTO conversations
            (session_id, question, answer)
            VALUES (?, ?, ?)
            """,
            (session_id, question, answer)
        )

        conn.commit()


# ----------------------------------
# Retrieve Conversation History
# ----------------------------------

def get_history(session_id, limit=5):

    with get_connection() as conn:

        rows = conn.execute(
            """
            SELECT question, answer
            FROM conversations
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, limit)
        ).fetchall()

    # Restore chronological order
    rows.reverse()

    return [
        {
            "question": row[0],
            "answer": row[1]
        }
        for row in rows
    ]


# ----------------------------------
# Delete Session Memory
# ----------------------------------

def delete_history(session_id):

    with get_connection() as conn:

        conn.execute(
            """
            DELETE FROM conversations
            WHERE session_id = ?
            """,
            (session_id,)
        )

        conn.commit()


# ----------------------------------
# Test Database
# ----------------------------------

if __name__ == "__main__":

    initialize_db()

    save_message(
        "test_session",
        "Who is Rama's father?",
        "King Dasharatha."
    )

    history = get_history("test_session")

    print("\nConversation History:")

    for turn in history:
        print("User:", turn["question"])
        print("Assistant:", turn["answer"])