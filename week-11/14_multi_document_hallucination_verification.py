"""
User question
      ↓
Retrieve relevant chunks
      ↓
Gemini generates an answer
      ↓
Gemini verifies the answer
      ↓
Supported? ── Yes → Return answer
      │
      No
      ↓
Flag as unverified

User Question
      ↓
Sentence Transformer
      ↓
ChromaDB (Top 5 chunks)
      ↓
Gemini — Answer Generation
      ↓
Gemini — Hallucination Verification
      ↓
  Is it supported?
      │
  ┌───┴────┐
 YES       NO
  ↓         ↓
Return    Flag as
Answer    Unverified
"""


import os
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import errors, types
import chromadb

BASE_DIR = Path(__file__).resolve().parent

MODEL_NAME = "gemini-3.5-flash-lite"
DB_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "multi_document_chunks"
TOP_K = 5


# Initialize Gemini client
client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)


# Initialize ChromaDB
client_db = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client_db.get_collection(
    name=COLLECTION_NAME
)


# Load embedding model
embedding = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)


# Retrieve relevant chunks
def retrieve_answer(question):

    question_embedding = embedding.encode(
        question,
        normalize_embeddings=True
    )

    response = collection.query(
        n_results=TOP_K,
        query_embeddings=[
            question_embedding.tolist()
        ],
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    evidence = []

    for i in range(len(response["ids"][0])):

        evidence.append({
            "document": response["documents"][0][i],
            "metadata": response["metadatas"][0][i],
            "distance": response["distances"][0][i]
        })

    return evidence


# Build context from retrieved chunks
def build_context(evidence):

    context = []

    for i, item in enumerate(evidence, start=1):

        metadata = item["metadata"]

        context.append(
            f"""
Evidence {i}
Document: {metadata.get("filename")}
Page: {metadata.get("page_number")}

Text:
{item["document"]}
"""
        )

    return "\n".join(context)


# Generate an answer using Gemini
def gemini_generate(question, context):

    prompt = f"""
You are a document question-answering assistant.

Answer the question using ONLY the provided evidence.

Rules:
1. Do not invent information.
2. Include the exact document filename and page number.
3. If evidence is insufficient, clearly say so.
4. Return only JSON.

Output format:
{{
    "answer": "Your answer",
    "source": "Document filename",
    "page": 1
}}

Use null for source and page if evidence is insufficient.

Question:
{question}

Evidence:
{context}
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json"
        )
    )

    return json.loads(response.text)


# Verify the generated answer
def check_answer(question, answer, context):

    prompt = f"""
You are a hallucination verification assistant.

Check whether the generated answer is supported
by the retrieved evidence.

Question:
{question}

Generated answer:
{json.dumps(answer, ensure_ascii=False)}

Evidence:
{context}

Verification rules:
1. Use ONLY the provided evidence.
2. Check whether the answer addresses the question.
3. Check whether the factual claims are supported.
4. Check whether the cited document and page are correct.
5. Do not use outside knowledge.
6. If the evidence is insufficient, mark it unverified.

Return JSON:
{{
    "verified": true,
    "reason": "Explanation of the verification result"
}}

Use false if any factual claim or citation is unsupported.
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json"
        )
    )

    return json.loads(response.text)


# Display retrieved sources
def display_sources(evidence):

    print("\n--- Retrieved Evidence ---")

    for i, item in enumerate(evidence, start=1):

        metadata = item["metadata"]

        print(
            f"{i}. "
            f"{metadata.get('filename')} | "
            f"Page: {metadata.get('page_number')}"
        )


# Display final verified answer
def display(answer, verification):

    print("\n--- Verification Result ---")

    print("Verified:", verification.get("verified"))
    print("Reason:", verification.get("reason"))

    if verification.get("verified") is True:

        print("\n--- Verified Answer ---")
        print(json.dumps(answer, indent=4, ensure_ascii=False))

    else:

        print("\n--- Unverified Answer ---")
        print("The retrieved evidence does not support this answer.")


# Main execution
if __name__ == "__main__":

    while True:

        question = input("\nEnter the question: ").strip()

        if question.lower() in ["exit", "stop", "quit"]:
            break

        if not question:
            continue

        try:
            # Step 1: Retrieve relevant chunks
            print("\nRetrieving relevant chunks...")

            evidence = retrieve_answer(question)

            if not evidence:
                print("No evidence found.")
                continue

            print("Retrieved chunks:", len(evidence))

            # Step 2: Build context
            context = build_context(evidence)

            # Step 3: Generate answer
            print("\nGenerating answer using Gemini...")

            answer = gemini_generate(
                question,
                context
            )

            print("\n--- Generated Answer ---")
            print(json.dumps(answer, indent=4, ensure_ascii=False))

            # Step 4: Verify generated answer
            print("\nVerifying answer...")

            verification = check_answer(
                question,
                answer,
                context
            )

            # Step 5: Display final result
            display(
                answer,
                verification
            )

            # Step 6: Display source references
            display_sources(evidence)

        except (errors.APIError, json.JSONDecodeError) as e:

            print("\nGeneration or verification failed:", e)