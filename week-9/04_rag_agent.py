import os
from pathlib import Path
import chromadb
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer
client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)
MODEL_NAME = "gemini-3.5-flash-lite"
print("Loading embedding model...")
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)
db_path = (
    Path(__file__).resolve().parent.parent
    / "week-5"
    / "chroma_db"
)
if not db_path.exists():
    raise FileNotFoundError(f"Database not found: {db_path}")
chroma_client = chromadb.PersistentClient(
    path=str(db_path)
)
collection = chroma_client.get_collection(
    name="ramayana_chunks"
)
print("Total chunks:", collection.count())
# 4. Define RAG Tool
def search_ramayana(question: str) -> str:
    """Search the Ramayana knowledge base for relevant
    passages to answer a question about Ramayana.
    """
    print("\nTool called: search_ramayana")
    print("Search query:", question)
    query_embedding = embedding_model.encode(
        question,
    ).tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )
    documents = results["documents"][0]
    context = "\n\n".join(documents)
    print("Documents retrieved:", len(documents))
    return context
tools = [search_ramayana]
chat = client.chats.create(
    model=MODEL_NAME,
    config=types.GenerateContentConfig(
        tools=tools,
        system_instruction="""
        You are a Ramayana AI assistant.
        For questions about Ramayana, use the
        search_ramayana tool before answering.
        Answer using the retrieved documents.
        If the documents do not contain the answer,
        clearly say that the information was not found.
        For general questions, answer directly.
        """
    )
)
print("\nRamayana AI Agent Started!")
print("Type 'exit' to stop.")
while True:
    question = input("\nYou: ")
    if question.lower() == "exit":
        break
    try:
        response = chat.send_message(question)
        print("\nAgent:", response.text)

    except Exception as e:
        print("Error:", e)