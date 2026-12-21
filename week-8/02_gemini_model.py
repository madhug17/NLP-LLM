import os
from pathlib import Path

import chromadb

from google import genai
from sentence_transformers import SentenceTransformer


# ----------------------------------
# Configuration
# ----------------------------------

BASE_DIR = Path(__file__).resolve().parent

CHROMA_PATH = BASE_DIR.parent / "week-5" / "chroma_db"

COLLECTION_NAME = "ramayana_chunks"

MODEL_NAME = "gemini-3.5-flash-lite"

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

TOP_K = 5


# ----------------------------------
# Gemini Client
# ----------------------------------

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)


# ----------------------------------
# Load Embedding Model
# ----------------------------------

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)


# ----------------------------------
# Load ChromaDB
# ----------------------------------

print("Loading ChromaDB...")

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

collection = chroma_client.get_collection(
    name=COLLECTION_NAME
)

print("ChromaDB loaded successfully!")

print("Total chunks:", collection.count())


# ----------------------------------
# 1. Rewrite Question Using Memory
# ----------------------------------

def rewrite_question(question, history=None):

    if not history:
        return question

    print("Rewriting question using memory...")

    conversation = ""

    for turn in history[-5:]:

        conversation += (
            f"User: {turn['question']}\n"
            f"Assistant: {turn['answer']}\n"
        )

    prompt = f"""
You are a question rewriting assistant.

Rewrite the latest user question into a
standalone question using the conversation history.

Rules:
- Resolve pronouns such as he, she, his, her, it.
- Preserve the original meaning.
- Do not answer the question.
- If the question is already standalone,
  return it unchanged.
- Return only the rewritten question.

Conversation History:
{conversation}

Latest Question:
{question}

Standalone Question:
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    rewritten_question = response.text.strip()

    print("Rewritten question:", rewritten_question)

    return rewritten_question


# ----------------------------------
# 2. Generate HyDE
# ----------------------------------

def generate_hyde(question):

    print("Generating hypothetical document...")

    prompt = f"""
You are an expert in the Ramayana.

Write a short hypothetical passage that could
contain the answer to the following question.

Use factual and descriptive language.

Question:
{question}

Hypothetical Passage:
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    hypothetical_document = response.text.strip()

    return hypothetical_document


# ----------------------------------
# 3. Retrieve Documents
# ----------------------------------

def retrieve_documents(question):

    print("Retrieving documents...")

    # Generate hypothetical document
    hyde_document = generate_hyde(question)

    # Convert hypothetical document into embedding
    query_embedding = embedding_model.encode(
        hyde_document
    ).tolist()

    # Search ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K
    )

    documents = results["documents"][0]

    return documents


# ----------------------------------
# 4. Generate Final Answer
# ----------------------------------

def generate_answer(question, history=None):

    # Step 1: Rewrite question
    standalone_question = rewrite_question(
        question,
        history
    )

    # Step 2: Retrieve relevant documents
    documents = retrieve_documents(
        standalone_question
    )

    # Step 3: Combine documents
    context = "\n\n".join(documents)

    # Step 4: Create final prompt
    prompt = f"""
You are an intelligent AI assistant
specialized in the Ramayana.

Answer the question using only the
provided context.

Rules:
- Give a clear and accurate answer.
- Do not invent information.
- If the answer is not in the context,
  say "I don't know based on the provided context."

Context:
{context}

Question:
{standalone_question}

Answer:
"""

    print("Generating final answer...")

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text.strip()


# ----------------------------------
# Standalone Testing
# ----------------------------------

if __name__ == "__main__":

    history = []

    print("\nGemini Conversational RAG Started!")
    print("Type 'exit' to stop.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        answer = generate_answer(
            question,
            history
        )

        print("\nGemini:", answer)

        # Store conversation
        history.append({
            "question": question,
            "answer": answer
        })

        # Keep only last 5 conversations
        history = history[-5:]

        print("Memory turns:", len(history))
        print()