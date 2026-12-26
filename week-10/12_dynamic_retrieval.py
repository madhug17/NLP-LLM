"""
========================================
       DYNAMIC RETRIEVAL FLOW
========================================

           User Question
                |
                v
        ChromaDB Retrieval
         CANDIDATE_K = 50
                |
                v
      Calculate Cosine Similarity
                |
                v
       Check Similarity Score
                |
        Score >= 0.80?
           /       \\
         YES        NO
          |          |
          v          v
     Keep Chunk   Reject Chunk
          |
          v
   Sort by Highest Similarity
          |
          v
    Select Maximum 10 Chunks
        MAX_CHUNKS = 10
          |
          v
    Are Any Chunks Selected?
         /          \\
       YES           NO
        |             |
        v             v
  Send to Gemini   Insufficient
        |          Evidence
        v
  Generate Answer
        |
        v
  Hallucination Verification
        |
   SUPPORTED?
      /    \\
    YES     NO
     |       |
     v       v
  Return   Retry or
  Answer   Abstain

========================================
NOTE:
Script 12 currently implements retrieval
and filtering only. Gemini generation and
verification are future integration steps.
========================================
How we're reducing hallucination in our project
We use multiple techniques:
- Top K: Retrieve more evidence.
- Reranking: Prioritize relevant chunks.
- Dynamic retrieval: Filter irrelevant chunks.
- Citation validation: Check whether cited sources exist.
- Hallucination detection: Verify the generated answer against evidence.
- Hallucination reduction: Retry retrieval when verification fails.
"""
from pathlib import Path
import importlib.util
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent

# Configuration
CANDIDATE_K = 50
SIMILARITY_THRESHOLD = 0.60
MAX_CHUNKS = 10

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# Load existing retrieval module
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(
        name, path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


retrieval = load_module(
    "retrieval",
    BASE_DIR / "07_metadata_retrieval.py"
)


def dynamic_retrieve(question):

    results = retrieval.retrieve(
        question,
        top_k=CANDIDATE_K
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    if not documents:
        print("No candidate chunks found.")
        return []

    question_embedding = model.encode(
        question,
        normalize_embeddings=True
    )

    chunk_embeddings = model.encode(
        documents,
        normalize_embeddings=True
    )

    scores = chunk_embeddings @ question_embedding

    # Debug: Display all similarity scores
    print("\n--- Raw Similarity Scores ---")

    for i, score in enumerate(scores, 1):
        print(f"Chunk {i}: {score:.4f}")

    print(f"\nHighest similarity: {max(scores):.4f}")
    print(f"Lowest similarity: {min(scores):.4f}")
    print(f"Average similarity: {scores.mean():.4f}")

    selected_chunks = []

    # Filter chunks
    for document, metadata, score in zip(
        documents, metadatas, scores
    ):

        if score >= SIMILARITY_THRESHOLD:

            selected_chunks.append({
                "document": document,
                "metadata": metadata,
                "similarity": float(score)
            })

    # Sort by highest similarity
    selected_chunks.sort(
        key=lambda x: x["similarity"],
        reverse=True
    )

    print(f"\nPassed threshold: {len(selected_chunks)}")

    return selected_chunks[:MAX_CHUNKS]


if __name__ == "__main__":

    while True:

        question = input("\nEnter question: ")

        if question.lower() == "exit":
            break

        chunks = dynamic_retrieve(question)

        print(f"\nSelected chunks: {len(chunks)}")

        for i, chunk in enumerate(chunks, 1):

            print(f"\n--- Chunk {i} ---")

            print(f"Similarity: {chunk['similarity']:.4f}")

            print("Metadata:", chunk["metadata"])

            print("Text:", chunk["document"][:300])