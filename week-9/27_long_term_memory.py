import sqlite3
from pathlib import Path
from datetime import datetime
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "agent_memory.db"
def initialize_memory():
    with sqlite3.connect(DB_PATH)as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                route TEXT,
                timestamp TEXT
            )
        """
        )
        conn.commit()
def save_memory(question,answer,router):
    initialize_memory()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO memories
            (question, answer, route, timestamp)
            VALUES (?, ?, ?, ?)
        """, 
        (
            question,
            answer,
            router,
            datetime.now().isoformat()
        )
        )
        conn.commit()
def get_memories(limit=5):
    initialize_memory()
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute("""
            SELECT question, answer, route, timestamp
            FROM memories
            ORDER BY id DESC
            LIMIT ?
        """, (limit,))

        return cursor.fetchall()

def display_memories():
    memories = get_memories()
    for question, answer, route, timestamp in memories:
        print(f"\nTime: {timestamp}")
        print(f"Question: {question}")
        print(f"Answer: {answer}")
        print(f"Route: {route}")
if __name__ == "__main__":
    initialize_memory()
while True:
    question = input("\nEnter question: ")
    if question.lower() == "exit":
        break
    if question.lower() == "history":
        display_memories()
        continue
    answer = input("Enter answer: ")
    route = input("Enter route: ")
    save_memory(question, answer, route)
    print("Memory saved successfully.")