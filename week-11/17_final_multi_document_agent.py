"""
                User Question
                      ↓
             Question Classification
                      ↓
               Document Routing
                      ↓
             Query Decomposition
                (if required)
                      ↓
              Hybrid Retrieval
              ┌───────┴───────┐
              ↓               ↓
         Vector Search     BM25 Search
              └───────┬───────┘
                      ↓
                 RRF Fusion
                      ↓
              Cross-Encoder
                 Reranking
                      ↓
             Gemini Generation
                      ↓
             Hallucination Check
                      ↓
            Answer + Source + Page


User / Client
      ↓
FastAPI Endpoint
      ↓
Multi-Document Intelligence Agent
      ↓
Classification + Routing
      ↓
Hybrid Retrieval (BM25 + Vector)
      ↓
Cross-Encoder Reranking
      ↓
Gemini Answer Generation
      ↓
Hallucination Verification
      ↓
JSON Response + Source Citations

"""
"""
Final Multi-Document Intelligence Agent

1. Question classification
2. Document routing
3. Query decomposition
4. Vector retrieval
5. BM25 retrieval
6. Reciprocal Rank Fusion
7. Cross-Encoder reranking
8. Cross-document reasoning
9. Answer generation
10. Hallucination verification
11. Source citations
12. Response latency
"""

import os
import json
import time
import re
import chromadb

from pathlib import Path
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from google import genai


# -----------------------------------
# Configuration
# -----------------------------------

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "chroma_db"

COLLECTION_NAME = "multi_document_chunks"

MODEL_NAME = "gemini-3.5-flash-lite"

TOP_K = 20

RERANK_TOP_K = 5

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing")


# -----------------------------------
# Initialize Gemini
# -----------------------------------

client = genai.Client(api_key=API_KEY)


# -----------------------------------
# Load Embedding Model
# -----------------------------------

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)


# -----------------------------------
# Load Cross Encoder
# -----------------------------------

print("Loading cross encoder...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device="cpu"
)


# -----------------------------------
# Load ChromaDB
# -----------------------------------

print("Loading ChromaDB...")

db_client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = db_client.get_collection(
    name=COLLECTION_NAME
)

print("Total chunks:", collection.count())


# -----------------------------------
# Load Document Metadata
# -----------------------------------

all_data = collection.get(
    include=["documents", "metadatas"]
)

all_ids = all_data["ids"]

all_documents = all_data["documents"]

all_metadatas = all_data["metadatas"]

available_documents = sorted({
    metadata["filename"]
    for metadata in all_metadatas
})

print("\nAvailable documents:")

for filename in available_documents:
    print("-", filename)


# -----------------------------------
# Initialize BM25
# -----------------------------------

def tokenize(text):
    return re.findall(r"\w+", text.lower())


print("\nBuilding BM25 index...")

tokenized_documents = [
    tokenize(document)
    for document in all_documents
]

bm25 = BM25Okapi(tokenized_documents)

print("BM25 ready.")


# -----------------------------------
# Gemini JSON Helper
# -----------------------------------

def call_gemini(prompt):

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config={
            "response_mime_type": "application/json"
        }
    )

    return json.loads(response.text)


# -----------------------------------
# Question Classification
# -----------------------------------

def classify_question(question):

    prompt = f"""
Classify the user's question.

Choose one category:
- question_answering
- comparison
- summarization
- extraction
- reasoning

Return JSON:
{{
    "category": "category_name"
}}

Question:
{question}
"""

    result = call_gemini(prompt)

    return result["category"]


# -----------------------------------
# Document Routing
# -----------------------------------

def route_documents(question):

    prompt = f"""
Select the documents that may contain
information needed to answer the question.

Available documents:
{json.dumps(available_documents)}

Return exact filenames.

Return JSON:
{{
    "documents": ["filename.pdf"]
}}

If uncertain, select all documents.

Question:
{question}
"""

    result = call_gemini(prompt)

    selected = [
        filename
        for filename in result.get("documents", [])
        if filename in available_documents
    ]

    return selected or available_documents


# -----------------------------------
# Query Decomposition
# -----------------------------------

def decompose_question(question, category):

    if category not in ["comparison", "reasoning"]:
        return [question]

    prompt = f"""
Break the question into independent
search questions for document retrieval.

Return JSON:
{{
    "subquestions": ["question 1", "question 2"]
}}

Original question:
{question}
"""

    result = call_gemini(prompt)

    return result.get("subquestions") or [question]


# -----------------------------------
# Vector Retrieval
# -----------------------------------

def vector_retrieval(question, filenames):

    query_embedding = embedding_model.encode(
        question
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K,
        where={
            "filename": {"$in": filenames}
        },
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    chunks = []

    for chunk_id, document, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):

        chunks.append({
            "id": chunk_id,
            "text": document,
            "metadata": metadata,
            "distance": distance
        })

    return chunks


# -----------------------------------
# BM25 Retrieval
# -----------------------------------

def bm25_retrieval(question, filenames):

    scores = bm25.get_scores(
        tokenize(question)
    )

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    chunks = []

    for i in ranked_indices:

        if all_metadatas[i]["filename"] not in filenames:
            continue

        if scores[i] <= 0:
            continue

        chunks.append({
            "id": all_ids[i],
            "text": all_documents[i],
            "metadata": all_metadatas[i],
            "bm25_score": float(scores[i])
        })

        if len(chunks) >= TOP_K:
            break

    return chunks


# -----------------------------------
# Reciprocal Rank Fusion
# -----------------------------------

def reciprocal_rank_fusion(
    vector_chunks,
    bm25_chunks,
    k=60
):

    scores = {}

    chunk_map = {}

    for results in [vector_chunks, bm25_chunks]:

        for rank, chunk in enumerate(results, start=1):

            chunk_id = chunk["id"]

            if chunk_id not in scores:
                scores[chunk_id] = 0

            scores[chunk_id] += 1 / (k + rank)

            chunk_map[chunk_id] = chunk

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return [
        chunk_map[chunk_id]
        for chunk_id in ranked_ids[:TOP_K]
    ]


# -----------------------------------
# Hybrid Retrieval
# -----------------------------------

def hybrid_retrieval(question, filenames):

    vector_chunks = vector_retrieval(
        question,
        filenames
    )

    bm25_chunks = bm25_retrieval(
        question,
        filenames
    )

    return reciprocal_rank_fusion(
        vector_chunks,
        bm25_chunks
    )


# -----------------------------------
# Cross Encoder Reranking
# -----------------------------------

def rerank_chunks(question, chunks):

    if not chunks:
        return []

    pairs = [
        (question, chunk["text"])
        for chunk in chunks
    ]

    scores = reranker.predict(pairs)

    ranked_chunks = sorted(
        zip(chunks, scores),
        key=lambda item: item[1],
        reverse=True
    )

    return [
        chunk
        for chunk, score in ranked_chunks[:RERANK_TOP_K]
    ]


# -----------------------------------
# Build Context
# -----------------------------------

def build_context(chunks):

    context = ""

    for i, chunk in enumerate(chunks, start=1):

        metadata = chunk["metadata"]

        context += f"""
Source {i}
Document: {metadata.get("filename")}
Page: {metadata.get("page_number")}
Content: {chunk["text"]}

"""

    return context


# -----------------------------------
# Generate Final Answer
# -----------------------------------

def generate_answer(question, category, chunks):

    context = build_context(chunks)

    prompt = f"""
You are a multi-document RAG assistant.

Answer using ONLY the provided context.

Task type: {category}

Instructions:
- Give a clear and direct answer.
- Compare documents when requested.
- Summarize when requested.
- Extract information when requested.
- Do not invent facts.
- Cite supporting source numbers.
- If evidence is insufficient, say so.

Return JSON:
{{
    "answer": "final answer",
    "answerable": true,
    "sources": [1, 2]
}}

Context:
{context}

Question:
{question}
"""

    return call_gemini(prompt)


# -----------------------------------
# Hallucination Verification
# -----------------------------------

def verify_answer(question, answer, chunks):

    context = build_context(chunks)

    prompt = f"""
Verify whether the answer is fully
supported by the provided context.

Do not use outside knowledge.

Return JSON:
{{
    "supported": true,
    "reason": "short explanation"
}}

Question:
{question}

Answer:
{answer}

Context:
{context}
"""

    return call_gemini(prompt)


# -----------------------------------
# Final Agent
# -----------------------------------

def run_agent(question):

    start_time = time.perf_counter()

    # Step 1: Classification
    category = classify_question(question)

    print("\nQuestion type:", category)

    # Step 2: Document routing
    filenames = route_documents(question)

    print("Selected documents:", filenames)

    # Step 3: Query decomposition
    subquestions = decompose_question(
        question,
        category
    )

    print("Subquestions:", subquestions)

    # Step 4: Hybrid retrieval
    all_chunks = {}

    for subquestion in subquestions:

        print("\nRetrieving:", subquestion)

        chunks = hybrid_retrieval(
            subquestion,
            filenames
        )

        chunks = rerank_chunks(
            subquestion,
            chunks
        )

        # Remove duplicate chunks
        for chunk in chunks:
            all_chunks[chunk["id"]] = chunk

    final_chunks = list(all_chunks.values())

    if not final_chunks:
        print("No relevant chunks found.")
        return

    # Step 5: Generate answer
    result = generate_answer(
        question,
        category,
        final_chunks
    )

    answer = result.get("answer", "")

    answerable = result.get("answerable", False)

    # Step 6: Verify answer
    if answerable:

        verification = verify_answer(
            question,
            answer,
            final_chunks
        )

        supported = verification.get(
            "supported",
            False
        )

    else:

        supported = False

    # Step 7: Display final answer
    print("\n" + "=" * 60)
    print("FINAL AGENT RESPONSE")
    print("=" * 60)

    if not answerable:
        print("Insufficient evidence to answer.")

    elif not supported:
        print("Answer could not be verified.")
        print("Reason:", verification.get("reason"))

    else:

        print("\nAnswer:")
        print(answer)

        print("\nSources:")

        for source in result.get("sources", []):

            if type(source) is int and 1 <= source <= len(final_chunks):

                metadata = final_chunks[source - 1]["metadata"]

                print(
                    f"- {metadata.get('filename')} "
                    f"| Page {metadata.get('page_number')}"
                )

    print("\nVerified:", supported)

    latency = time.perf_counter() - start_time

    print(f"Response time: {latency:.2f}s")


# -----------------------------------
# Main Chat Interface
# -----------------------------------

def main():

    print("\nMulti-Document Intelligence Agent")
    print("Type 'exit' to stop.")

    while True:

        question = input("\nEnter question: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:
            run_agent(question)

        except Exception as error:
            print("Agent error:", error)


# -----------------------------------
# Run Program
# -----------------------------------

if __name__ == "__main__":
    main()