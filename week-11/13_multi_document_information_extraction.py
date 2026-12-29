"""
User question
      ↓
Retrieve relevant chunks
      ↓
Local Mini-GPT attempts extraction
      ↓
Validate JSON and extracted facts
      ↓
Valid? ── Yes → Return local result
      │
      No
      ↓
Gemini fallback
"""
"""
User question
      ↓
Retrieve relevant chunks
      ↓
Local Mini-GPT attempts extraction
      ↓
Validate JSON and extracted facts
      ↓
Valid? ── Yes → Return local result
      │
      No
      ↓
Gemini fallback
"""

import os
import json
import sys
from pathlib import Path
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types
import chromadb

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "chroma_db"

MODEL_NAME = "gemini-3.5-flash-lite"

TOP_K = 5


# Load existing local Mini-GPT from Week 8
WEEK_8_PATH = BASE_DIR.parent / "week-8"

sys.path.insert(0, str(WEEK_8_PATH))

from importlib import import_module

print("Loading local Mini-GPT...")

local_model = import_module("01_local_ramayana")

generate_text = local_model.generate_text

print("Local Mini-GPT loaded successfully.")


# Initialize Gemini client
client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)


# Initialize ChromaDB
client_db = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client_db.get_collection(
    name="multi_document_chunks"
)


# Load embedding model
model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)


# Retrieve relevant chunks
def retrieve_model(question):

    result = model.encode(
        question,
        convert_to_numpy=True
    )

    response = collection.query(
        query_embeddings=[result.tolist()],
        n_results=TOP_K,
        include=[
            "documents",
            "distances",
            "metadatas"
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


# Build evidence context
def build_context(evidence):

    context = []

    for i, item in enumerate(evidence, start=1):

        metadata = item["metadata"]

        context.append(
            f"""
Evidence {i}
Document: {metadata.get("filename")}
Page: {metadata.get("page_number")}
Chunk: {metadata.get("chunk_index")}

Text:
{item["document"]}
"""
        )

    return "\n".join(context)


# Local Mini-GPT information extraction
def local_answer(question, evidence):

    if not evidence:
        return None

    # Mini-GPT has a very small context window.
    # Start with a short piece of retrieved evidence.
    first_chunk = evidence[0]["document"]

    words = first_chunk.split()

    # Limit the input for the small local model
    short_context = " ".join(words[:10])

    prompt = f"{short_context} {question}"

    print("\nAttempting local extraction...")

    try:

        response = generate_text(
            prompt,
            max_new_tokens=30,
            repetition_penalty=1.7
        )

        return response

    except Exception as e:

        print("Local model error:", e)

        return None


# Validate JSON structure and evidence
def validate_local_answer(answer, evidence):

    if not answer:
        return None

    try:

        data = json.loads(answer)

    except (json.JSONDecodeError, TypeError):

        print("Local output is not valid JSON.")

        return None

    # Expected JSON format:
    # {
    #     "answer": "...",
    #     "source": "...",
    #     "page": 1
    # }

    if not isinstance(data, dict):
        return None

    required_fields = [
        "answer",
        "source",
        "page"
    ]

    for field in required_fields:

        if field not in data:
            return None

    if not isinstance(data["answer"], str):
        return None

    if not data["answer"].strip():
        return None

    # Check whether the claimed source exists
    # and the extracted text appears in that source.
    for item in evidence:

        metadata = item["metadata"]

        same_document = (
            data["source"] == metadata.get("filename")
        )

        same_page = (
            str(data["page"]) ==
            str(metadata.get("page_number"))
        )

        answer_in_chunk = (
            data["answer"].strip().lower()
            in item["document"].lower()
        )

        if same_document and same_page and answer_in_chunk:

            return data

    print("Local answer could not be verified.")

    return None


# Gemini fallback for structured extraction
def gemini_answer(question, evidence):

    context = build_context(evidence)

    prompt = f"""
You are a structured information extraction assistant.

Extract the requested information using ONLY
the provided evidence.

Return a JSON object with these fields:

{{
    "answer": "Extracted information",
    "source": "Exact document filename",
    "page": 1
}}

Rules:
1. Do not invent information.
2. Use the correct filename and page number.
3. If evidence is insufficient, say so in answer.
4. Use null for source and page if unavailable.
5. Return only JSON.

Question:
{question}

Evidence:
{context}
"""

    print("\nUsing Gemini fallback...")

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json"
        )
    )

    try:

        return json.loads(response.text)

    except (json.JSONDecodeError, TypeError):

        return {
            "answer": "Gemini returned invalid JSON.",
            "source": None,
            "page": None
        }


# Display retrieved evidence
def display_sources(evidence):

    print("\n--- Retrieved Evidence ---")

    for i, item in enumerate(evidence, start=1):

        metadata = item["metadata"]

        print(
            f"{i}. "
            f"{metadata.get('filename')} | "
            f"Page: {metadata.get('page_number')}"
        )


# Display final answer
def display(answer, model_used):

    print("\n--- Final Extracted Information ---")

    print("Model used:", model_used)

    print(
        json.dumps(
            answer,
            indent=4,
            ensure_ascii=False
        )
    )


# Main execution
if __name__ == "__main__":

    while True:

        question = input("\nEnter the question: ")

        if question.lower() in ["exit", "stop", "quit"]:
            break

        # Step 1: Retrieve relevant chunks
        print("\nRetrieving relevant chunks...")

        evidence = retrieve_model(question)

        if not evidence:

            print("No evidence found.")

            continue

        print("Retrieved chunks:", len(evidence))

        # Step 2: Attempt local extraction
        local_output = local_answer(
            question,
            evidence
        )

        print("\n--- Local Model Output ---")

        print(local_output)

        # Step 3: Validate local output
        validated_answer = validate_local_answer(
            local_output,
            evidence
        )

        # Step 4: Local success or Gemini fallback
        if validated_answer is not None:

            final_answer = validated_answer

            model_used = "Local Mini-GPT"

        else:

            final_answer = gemini_answer( # this will send the information into the gemini for the json format
                question,
                evidence
            )

            model_used = "Gemini Fallback"

        # Step 5: Display final result
        display(
            final_answer,
            model_used
        )

        # Step 6: Display sources
        display_sources(evidence)