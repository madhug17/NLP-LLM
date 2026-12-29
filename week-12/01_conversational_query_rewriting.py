"""
User Question
      ↓
Conversation History
      ↓
Gemini Query Rewriter
      ↓
Standalone Question
      ↓
Sentence Transformer
      ↓
ChromaDB Retrieval
      ↓
Gemini Answer Generation
      ↓
Store Question + Answer
"""

from pathlib import Path
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer
import chromadb
import os

# ---------------- CONFIGURATION ----------------

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR.parent / "week-11" / "chroma_db"

COLLECTION_NAME = "multi_document_chunks"

MODEL_NAME = "gemini-3.5-flash-lite"

TOP_K = 5

MAX_HISTORY = 5

chat_history = []

# ---------------- LOAD CHROMADB ----------------

print("Loading ChromaDB...")

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client.get_collection(
    name=COLLECTION_NAME
)

print("Total chunks:", collection.count())

# ---------------- GEMINI CLIENT ----------------

client_gm = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

# ---------------- EMBEDDING MODEL ----------------

print("Loading embedding model...")

embedding = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)

# ---------------- QUERY REWRITING ----------------

def rewrite_question(question, chat_history):

    # First question has no previous conversation
    if not chat_history:
        return question

    prompt = f"""
    You are a query rewriting assistant.

    Rewrite the current question into a standalone
    question using the conversation history.

    Rules:
    1. Resolve pronouns like he, she, his, her and it.
    2. Preserve the original meaning.
    3. Do not answer the question.
    4. Do not invent missing information.
    5. If the question is already standalone,
       return it unchanged.
    6. If the reference is ambiguous, do not guess.
    7. Return only the rewritten question.

    Conversation History:
    {chat_history}

    Current Question:
    {question}
    """

    response = client_gm.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0
        )
    )

    return response.text.strip()


# ---------------- RETRIEVAL ----------------

def retrieval(question):

    question_embedding = embedding.encode(
        question
    ).tolist()

    response = collection.query(
        query_embeddings=[question_embedding],
        n_results=TOP_K,
        include=[
            "documents",
            "distances",
            "metadatas"
        ]
    )

    return response


# ---------------- ANSWER GENERATION ----------------

def generate_gemini(question, context):

    prompt = f"""
    Answer the question using only the provided context.

    If the context does not contain the answer,
    say that you do not have enough information.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = client_gm.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0
        )
    )

    return response.text.strip()


# ---------------- MAIN PROGRAM ----------------

if __name__ == "__main__":

    print("\nConversational RAG Started")

    while True:

        question = input("\nEnter question: ").strip()

        if question.lower() in ["exit", "stop"]:
            break

        if not question:
            continue
        try:
            standalone_question = rewrite_question(question, chat_history)
            print("\n--- Rewritten Question ---")
            print(rewrite_question)
            results = retrieval(standalone_question)
            documents = results["documents"][0]
            context ="\n\n".join(documents)
            answer = generate_gemini(
                standalone_question,
                context
            )
            print(answer)
            chat_history.append({
                "question": question,
                "rewritten_question": standalone_question,
                "answer": answer
            })
            if len(chat_history)>MAX_HISTORY:
                chat_history.pop(0)
        except Exception as e:
            print("Error:",e)       