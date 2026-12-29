"""
so basically we are giving only that information question ask about like wht is rama's father name ? the local model answers Dasharatha 
not  unwanted chunks 

"""
"""
Week 12 - Context Compression

1. Retrieve relevant chunks from ChromaDB
2. Split chunks into sentences
3. Rank sentences using embeddings
4. Compress context to fit Mini-GPT
5. Generate answer using local Mini-GPT
"""

from pathlib import Path
import sys
import os
import re
import importlib.util

import chromadb
from sentence_transformers import SentenceTransformer, util

BASE_DIR = Path(__file__).resolve().parent
WEEK8_DIR = BASE_DIR.parent / "week-8"
DB_PATH = BASE_DIR.parent / "week-11" / "chroma_db"
COLLECTION_NAME = "multi_document_chunks"
TOP_K = 5
MAX_CONTEXT = 16

# Load existing Mini-GPT
sys.path.insert(0, str(WEEK8_DIR))

spec = importlib.util.spec_from_file_location(
    "local_gpt",
    WEEK8_DIR / "01_local_ramayana.py"
)
local_gpt = importlib.util.module_from_spec(spec)

# Existing script uses relative paths
previous_dir = Path.cwd()

try:
    os.chdir(WEEK8_DIR)
    spec.loader.exec_module(local_gpt)
finally:
    os.chdir(previous_dir)

# Load embedding model
print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device="cpu"
)
# Connect to ChromaDB
client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client.get_collection(
    name=COLLECTION_NAME
)


def retrieve_chunks(question):
    question_embedding = embedding_model.encode(
        question
    ).tolist()
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=TOP_K
    )
    return results["documents"][0]


def extract_sentences(chunks):
    sentences = []
    for chunk in chunks:
        parts = re.split(
            r'(?<=[.!?])\s+',
            chunk
        )
        for sentence in parts:
            sentence = sentence.strip()
            if sentence:
                sentences.append(sentence)
    return list(dict.fromkeys(sentences))


def rank_sentences(question, sentences):

    if not sentences:
        return []

    question_embedding = embedding_model.encode(
        question,
        convert_to_tensor=True
    )

    sentence_embeddings = embedding_model.encode(
        sentences,
        convert_to_tensor=True
    )

    scores = util.cos_sim(
        question_embedding,
        sentence_embeddings
    )[0]

    ranked = sorted(
        zip(sentences, scores.tolist()),
        key=lambda x: x[1],
        reverse=True
    )

    return ranked


def compress_context(question, ranked_sentences):

    question_tokens = len(
        local_gpt.encode(question)
    )

    available_tokens = MAX_CONTEXT - question_tokens

    if available_tokens <= 0:
        return ""

    selected = []
    used_tokens = 0

    for sentence, score in ranked_sentences:

        token_count = len(
            local_gpt.encode(sentence)
        )

        if token_count == 0:
            continue

        if used_tokens + token_count <= available_tokens:

            selected.append(sentence)
            used_tokens += token_count

    return " ".join(selected)


def main():

    while True:

        question = input("\nEnter question: ")

        if question.lower() == "exit":
            break

        chunks = retrieve_chunks(question)

        original_context = " ".join(chunks)

        sentences = extract_sentences(chunks)

        ranked = rank_sentences(
            question,
            sentences
        )

        compressed = compress_context(
            question,
            ranked
        )

        original_tokens = len(
            local_gpt.encode(original_context)
        )

        compressed_tokens = len(
            local_gpt.encode(compressed)
        )

        print("\n--- Top Ranked Sentences ---")

        for sentence, score in ranked[:5]:

            print(f"Score: {score:.4f}")
            print(sentence)

        print("\n--- Compressed Context ---")
        print(compressed)

        print("\n--- Token Comparison ---")
        print("Original tokens:", original_tokens)
        print("Compressed tokens:", compressed_tokens)

        if original_tokens > 0:

            reduction = (
                1 - compressed_tokens / original_tokens
            ) * 100

            print(f"Compression: {reduction:.2f}%")

        if not compressed:

            print("No context fits within the token budget.")
            continue

        prompt = f"{compressed} {question}"

        print("\n--- Local Mini-GPT Output ---")

        answer = local_gpt.generate_text(
            prompt,
            max_new_tokens=15,
            repetition_penalty=1.7
        )

        print(answer)


if __name__ == "__main__":
    main()