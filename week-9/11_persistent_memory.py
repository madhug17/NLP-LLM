import os
import sqlite3
from google import genai
from pathlib import Path
client = genai.Client(
    api_key = os.environ["GEMINI_API_KEY"]
)
MODEL_NAME = "gemini-3.5-flash-lite"
DB_PATH = Path(__file__).parent / "agent_memory.db"
max_history = 5
def initialize_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                answer TEXT NOT NULL
            )
        """
        )
def add_memory(question,answer):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
INSERT INTO conversations (question, answer)
            VALUES (?, ?)
""",(question,answer)
        )
# Retrieve latest conversations
def get_memory():
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("""
            SELECT question, answer
            FROM conversations
            ORDER BY id DESC
            LIMIT ?
        """, (max_history,)).fetchall()

    if not rows:
        return "No previous conversation."
    memory = ""

    for question, answer in reversed(rows):

        memory += f"User: {question}\n"
        memory += f"Agent: {answer}\n"

    return memory
def generate_answer(question):
    memory = get_memory()
    prompt = f"""
    You are a helpful AI assistant.

    Use the conversation history when relevant
    to understand the user's current question.

    Conversation History:
    {memory}

    Current Question:
    {question}

    Answer:
    """

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    answer = response.text

    add_memory(question, answer)

    return answer


# Start agent
initialize_db()

print("Persistent Memory Agent Started!")

while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        break

    answer = generate_answer(question)

    print("\nAgent:", answer)