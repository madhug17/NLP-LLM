import chromadb
from pathlib import Path
from sentence_transformers import SentenceTransformer, CrossEncoder

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "multi_document_chunks"
TOP_K = 20
RERANK_TOP_K = 5

print("Loading embedding model...")
model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)
print("Embedding model loaded successfully.")

print("Loading Cross-Encoder model...")
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
    device="cpu"
)
print("Cross-Encoder loaded successfully.")

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)
collection = client.get_collection(
    name=COLLECTION_NAME
)
print("Total chunks:", collection.count())


def retrieve_chunks(question):
    question_embedding = model.encode(
        question,
        convert_to_numpy=True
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
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]
    retrieved_chunks = []
    for i in range(len(documents)):
        similarity = 1 - distances[i]
        retrieved_chunks.append({
            "text": documents[i],
            "metadata": metadatas[i],
            "similarity": similarity,
            "original_rank": i + 1
        })
    return retrieved_chunks


def rerank_chunks(question, retrieved_chunks):
    if not retrieved_chunks:
        return []
    pairs = []
    for chunk in retrieved_chunks:
        pairs.append([
            question, # question and answer like chunks 
            chunk["text"]
        ])
    scores = reranker.predict(
        pairs,
        show_progress_bar=True
    )
    for i in range(len(retrieved_chunks)):
        retrieved_chunks[i]["rerank_score"] = float(scores[i])
    ranked_chunks = sorted(
        retrieved_chunks,
        key=lambda chunk: chunk["rerank_score"],
        reverse=True
    )
    return ranked_chunks[:RERANK_TOP_K]


def display_initial_results(retrieved_chunks):
    print("\n========== Initial Retrieval ==========")
    for chunk in retrieved_chunks:
        print(
            "Rank:",
            chunk["original_rank"],
            "| Similarity:",
            round(chunk["similarity"], 4),
            "| Document:",
            chunk["metadata"]["filename"],
            "| Page:",
            chunk["metadata"]["page_number"]
        )


def display_results(ranked_chunks):
    if not ranked_chunks:
        print("No chunks retrieved.")
        return
    print("\n========== Reranked Results ==========")
    print("Total reranked chunks:", len(ranked_chunks))
    for i, chunk in enumerate(ranked_chunks):
        print("\n" + "=" * 60)
        print("New Rank:", i + 1)
        print("Original Rank:", chunk["original_rank"])
        print(
            "Similarity:",
            round(chunk["similarity"], 4)
        )
        print(
            "Rerank Score:",
            round(chunk["rerank_score"], 4)
        )
        print("Metadata:", chunk["metadata"])
        print("\nContent:")
        print(chunk["text"])


def main():
    while True:
        question = input(
            "\nEnter the question: "
        ).strip()
        if question.lower() in ("exit", "stop"):
            break
        if not question:
            continue
        retrieved_chunks = retrieve_chunks(question)
        print(
            "\nTotal retrieved chunks:",
            len(retrieved_chunks)
        )
        display_initial_results(retrieved_chunks)
        ranked_chunks = rerank_chunks(
            question,
            retrieved_chunks
        )
        display_results(ranked_chunks)


if __name__ == "__main__":
    main()
