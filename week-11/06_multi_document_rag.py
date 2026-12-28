"""
Now we can connect Gemini to generate the final answer
using these five reranked chunks.

User Question
      ↓
Sentence Transformer
      ↓
ChromaDB (Top 20)
      ↓
Cross-Encoder (Top 5)
      ↓
Gemini LLM
      ↓
Final Answer + Source Citation
"""

from pathlib import Path
import os
import chromadb

from google import genai
from google.genai import types, errors
from sentence_transformers import SentenceTransformer, CrossEncoder


# ==================================================
# 1. Configuration
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "multi_document_chunks"
MODEL_NAME = "gemini-3.5-flash-lite"
TOP_K = 20
RERANK_TOP_K = 5


# ==================================================
# 2. Initialize Gemini
# ==================================================

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)


# ==================================================
# 3. Connect to ChromaDB
# ==================================================

chroma_db = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = chroma_db.get_collection(
    name=COLLECTION_NAME
)

print("Total chunks:", collection.count())


# ==================================================
# 4. Load Sentence Transformer
# ==================================================

print("Loading embedding model...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)


# ==================================================
# 5. Load Cross-Encoder
# ==================================================

print("Loading cross-encoder...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device="cpu"
)


# ==================================================
# 6. Retrieve Top 20 Chunks
# ==================================================

def retrieve(question):

    question_embedding = model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=TOP_K,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    chunks = []

    for i in range(len(results["documents"][0])):

        chunk = {
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "similarity": 1 - results["distances"][0][i],
            "original_rank": i + 1
        }

        chunks.append(chunk)

    return chunks


# ==================================================
# 7. Cross-Encoder Reranking
# ==================================================

def reranking(question, chunks):

    pairs = [
        [question, chunk["text"]]
        for chunk in chunks
    ]

    scores = reranker.predict(
        pairs,
        show_progress_bar=False
    )

    for i, score in enumerate(scores):

        chunks[i]["rerank_score"] = float(score)

    # Sort chunks by reranking score

    chunks.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    # Select the best five chunks

    return chunks[:RERANK_TOP_K]


# ==================================================
# 8. Build Context
# ==================================================

def build_context(chunks):

    context = ""

    for i, chunk in enumerate(chunks, start=1):

        metadata = chunk["metadata"]

        context += f"""
Source {i}

Document: {metadata.get("source", "Unknown")}
Page: {metadata.get("page", "Unknown")}

Content:
{chunk["text"]}

----------------------------------------
"""

    return context


# ==================================================
# 9. Generate Answer Using Gemini
# ==================================================

def gemini_answer(question, context):

    prompt = f"""
You are a multi-document question answering assistant.

Answer the user's question using ONLY the provided context.

Rules:

1. Do not use external knowledge.
2. Do not invent information.
3. If the context is insufficient, clearly say so.
4. Include document names and page numbers as citations.
5. Cite only sources that support the answer.
6. Do not confuse information from different documents.

Context:
{context}

Question:
{question}

Answer:
"""

    try:

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                top_p=0.95
            )
        )

        return response.text

    except errors.APIError as e:

        return f"Gemini API Error: {e}"


# ==================================================
# 10. Final Multi-Document RAG Pipeline
# ==================================================

def multi_document_rag(question):

    print("\nRetrieving top 20 chunks...")

    chunks = retrieve(question)

    print("Reranking chunks...")

    best_chunks = reranking(
        question,
        chunks
    )

    print("\n--- Top 5 Reranked Chunks ---")

    for i, chunk in enumerate(best_chunks, start=1):

        print(f"\nRank: {i}")

        print("Original Rank:", chunk["original_rank"])

        print("Similarity:", round(chunk["similarity"], 4))

        print("Rerank Score:", round(chunk["rerank_score"], 4))

        print("Metadata:", chunk["metadata"])

    # Build context from the best five chunks

    context = build_context(best_chunks)

    # Generate the final answer

    print("\nGenerating answer using Gemini...")

    answer = gemini_answer(
        question,
        context
    )

    return answer
def build_context(chunks):
    context = ""
    for i,chunk in enumerate(chunks,start=1):
        metadata = chunk["metadata"]
        context+=f"""
Source {i}
Document: {metadata.get("filename", "Unknown")}
Page: {metadata.get("page_number", "Unknown")}

Content:
{chunk["text"]}
"""
        return context



# ==================================================
# 11. Interactive Question Loop
# ==================================================

if __name__ == "__main__":

    while True:

        question = input("\nEnter question: ")

        if question.lower() in ("exit","stop"):
            break

        answer = multi_document_rag(question)

        print("\n--- Generated Answer ---")

        print(answer)