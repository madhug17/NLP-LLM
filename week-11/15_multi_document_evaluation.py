"""
Evaluation Test Questions
          ↓
Multi-Document Retrieval
          ↓
Gemini Answer Generation
          ↓
Hallucination Verification
          ↓
Compare Expected vs Actual
          ↓
Calculate Evaluation Metrics
          ↓
Final Evaluation Report

What we'll evaluate
Metric	            Purpose
Retrieval accuracy	Did we retrieve the correct document?
Answer accuracy	    Is the generated answer correct?
Citation accuracy	Is the source citation correct?
Hallucination rate	Did the LLM generate unsupported information?
Response latency	How long did the system take?
Abstention rate  	How often did it refuse to answer?

Test Dataset (Questions + Expected Answers)
                  ↓
          ChromaDB Retrieval
                  ↓
          Gemini Answer Generation
                  ↓
          Gemini Verification
                  ↓
          Python Evaluation
                  ↓
          Final Evaluation Report

"""

import os
import time
import json
import chromadb
from pathlib import Path
from sentence_transformers import SentenceTransformer
from google import genai

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "multi_document_chunks"
MODEL_NAME = "gemini-3.5-flash-lite"
TOP_K = 5

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing")

client = genai.Client(api_key=API_KEY)

print("Loading embedding model...")
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)

print("Loading ChromaDB...")
db_client = chromadb.PersistentClient(
    path=str(DB_PATH)
)
collection = db_client.get_collection(
    name=COLLECTION_NAME
)
print("Total chunks:", collection.count())

# -----------------------------------
# Ground Truth Dataset
# -----------------------------------

test_cases = [
    {
        "question": "Who was Rama's father?",
        "expected_answers": ["Dasharatha", "Dasaratha"],
        "expected_document": "ramayana.pdf"
    },
    {
        "question": "Who was Rama's wife?",
        "expected_answers": ["Sita", "Sītā"],
        "expected_document": "ramayana.pdf"
    },
    {
        "question": "Who was Karna's mother?",
        "expected_answers": ["Kunti", "Kuntī"],
        "expected_document": "MahabharataOfVyasa-EnglishTranslationByKMGanguli.pdf"
    },
    {
        "question": "Who delivered the Bhagavad Gita to Arjuna?",
        "expected_answers": ["Krishna", "Krsna"],
        "expected_document": "Bhagavad-Gita-English.pdf"
    },
    {
        "question": "Who was Rama's younger brother?",
        "expected_answers": ["Lakshmana", "Lakṣmaṇa"],
        "expected_document": "ramayana.pdf"
    }
]


def retrieve_chunks(question):
    query_embedding = embedding_model.encode(
        question
    ).tolist()
    results = collection.query(
        n_results=TOP_K,
        query_embeddings=[query_embedding],
        include=["documents", "distances", "metadatas"]
    )
    chunks = []
    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        chunks.append({
            "text": document,
            "metadata": metadata,
            "distance": distance
        })
    return chunks


def generate_answer(question, chunks):
    context = ""
    for i, chunk in enumerate(chunks, start=1):
        metadata = chunk["metadata"]
        context += f"""
Source {i}
Document: {metadata.get("filename", "unknown")}
Page: {metadata.get("page_number", "unknown")}
Content: {chunk["text"]}

"""
    prompt = f"""
Answer the question using ONLY the provided context.

Return a JSON object with:
- answer: the answer as a string
- source: the filename of the supporting document
- page: the supporting page number
- answerable: true or false

If the context does not contain the answer,
set answerable to false.

Context:
{context}

Question:
{question}
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config={
            "response_mime_type": "application/json"
        }
    )
    return json.loads(response.text)


def verify_answer(question, answer, chunks):
    context = "\n\n".join(
        chunk["text"] for chunk in chunks
    )
    prompt = f"""
Check whether the answer is fully supported
by the provided context.

Do not use outside knowledge.

Return JSON:
{{"supported": true or false}}

Question: {question}

Answer: {answer}

Context:
{context}
"""
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config={
            "response_mime_type": "application/json"
        }
    )
    return json.loads(response.text)["supported"]


def check_answer(generated_answer, expected_answers):
    answer = generated_answer.lower()
    for expected in expected_answers:
        if expected.lower() in answer:
            return True
    return False


def check_retrieval(chunks, expected_document):
    for chunk in chunks:
        filename = chunk["metadata"].get("filename", "")
        if filename.lower() == expected_document.lower():
            return True
    return False


def evaluate():
    correct_retrieval = 0
    correct_answers = 0
    correct_citations = 0
    hallucinations = 0
    abstentions = 0
    total_latency = 0
    total_questions = len(test_cases)

    for i, test in enumerate(test_cases, start=1):
        print("\n" + "=" * 60)
        print(f"Test Case {i}/{total_questions}")
        question = test["question"]
        print("Question:", question)

        start_time = time.perf_counter()
        chunks = retrieve_chunks(question)
        result = generate_answer(question, chunks)
        answer = result.get("answer", "")
        source = result.get("source", "")
        answerable = result.get("answerable", False)
        supported = verify_answer(
            question,
            answer,
            chunks
        ) if answerable else None

        latency = time.perf_counter() - start_time
        total_latency += latency

        retrieval_ok = check_retrieval(
            chunks,
            test["expected_document"]
        )
        if retrieval_ok:
            correct_retrieval += 1

        answer_ok = answerable and check_answer(
            answer,
            test["expected_answers"]
        )
        if answer_ok:
            correct_answers += 1

        citation_ok = (
            answerable
            and source.lower() == test["expected_document"].lower()
        )
        if citation_ok:
            correct_citations += 1

        if supported is False:
            hallucinations += 1

        if not answerable:
            abstentions += 1

        print("Expected:", test["expected_answers"])
        print("Generated:", answer)
        print("Source:", source)
        print("Page:", result.get("page"))
        print("Retrieval:", retrieval_ok)
        print("Answer Correct:", answer_ok)
        print("Citation Correct:", citation_ok)
        print("Supported:", supported)
        print(f"Latency: {latency:.2f}s")

    print("\n" + "=" * 60)
    print("FINAL EVALUATION REPORT")
    print("=" * 60)
    print("Total Questions:", total_questions)
    print(f"Retrieval Hit@{TOP_K}: {correct_retrieval / total_questions * 100:.2f}%")
    print(f"Answer Accuracy: {correct_answers / total_questions * 100:.2f}%")
    print(f"Citation Accuracy: {correct_citations / total_questions * 100:.2f}%")
    print(f"Hallucination Rate: {hallucinations / total_questions * 100:.2f}%")
    print(f"Abstention Rate: {abstentions / total_questions * 100:.2f}%")
    print(f"Average Latency: {total_latency / total_questions:.2f}s")


if __name__ == "__main__":
    evaluate()
