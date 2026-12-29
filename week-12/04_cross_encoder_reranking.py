"""
User Question
      ↓
ChromaDB (Top 20 chunks)
      ↓
Cross-Encoder
      ↓
Rerank all 20 chunks
      ↓
Select Top 5
      ↓
Extract Sentences
      ↓
Rerank Sentences
      ↓
Display Best Sentences
in this we used two re-ranking one is for the best 20 chunk and second is for best 5 chunks
"""
"""
Week 12 - Cross-Encoder Sentence Reranking

1. Retrieve top 20 chunks
2. Rerank chunks using Week 11
3. Select top 5 chunks
4. Extract sentences
5. Rerank individual sentences
6. Display best sentences
"""
from pathlib import Path
import importlib.util
import re
BASE_DIR = Path(__file__).resolve().parent
WEEK11_DIR = BASE_DIR.parent / "week-11"
spec = importlib.util.spec_from_file_location(
    "week11_reranker",
    WEEK11_DIR / "05_cross_encoder_reranking.py"
)
week11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(week11)
# Reuse existing Cross-Encoder
reranker = week11.reranker
def extract_sentences(chunks):
    sentences = []
    for chunk in chunks:
        parts = re.split(
            r'(?<=[.!?])\s+',
            chunk["text"]
        )
        for part in parts:
            sentence = " ".join(part.split())
            if len(sentence.split()) < 4:
                continue
            sentences.append({
                "text": sentence,
                "metadata": chunk["metadata"]
            })

    return sentences
def rerank_sentences(question,sentences):
    if not sentences:
        return []
    pairs = []
    for sentence in sentences:
        pairs.append([
            question,
            sentence["text"]
        ])
    scores = reranker.predict(
        pairs,
        show_progress_bar=False
    )
    for i in range(len(sentences)):
        sentences[i]["rerank_score"] = float(scores[i])
    ranked = sorted(
        sentences,
        key=lambda x: x["rerank_score"],
        reverse=True
    )
    return ranked[:5]
def main():
    while True:
        question = input(
            "\nEnter question: "
        ).strip()
        if question.lower() in ("exit", "stop"):
            break
        if not question:
            continue
        chunks = week11.retrieve_chunks(question)
        print("\nRetrieved chunks:", len(chunks))
        ranked_chunks = week11.rerank_chunks(
            question,
            chunks
        )
        print("\n--- Top 5 Reranked Chunks ---")
        for i, chunk in enumerate(ranked_chunks):
            print(
                f"Rank: {i+1} | "
                f"Original Rank: {chunk['original_rank']} | "
                f"Score: {chunk['rerank_score']:.4f}"
            )
            sentences = extract_sentences(ranked_chunks)
            print("\nExtracted sentences:", len(sentences))
            # Step 4: Rerank sentences

            best_sentences = rerank_sentences(
            question,
            sentences
        )
            print("\n--- Top 5 Reranked Sentences ---")
        for i, sentence in enumerate(best_sentences):
            print("\nRank:", i + 1)
            print(
                "Score:",
                round(sentence["rerank_score"], 4)
            )

            print("Metadata:", sentence["metadata"])

            print("Sentence:", sentence["text"])

        # Step 5: Best sentence

        if best_sentences:

            print("\n--- Best Sentence ---")

            print(best_sentences[0]["text"])

if __name__ == "__main__":
    main()