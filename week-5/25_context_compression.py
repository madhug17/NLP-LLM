
import json
import re
import torch
import chromadb

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ==========================================
# 1. LOAD EVALUATION QUESTIONS
# ==========================================

with open("ramayana_evaluation.json", "r", encoding="utf-8") as file:
    evaluation_data = json.load(file)

print("Evaluation questions loaded:", len(evaluation_data))


# ==========================================
# 2. LOAD EMBEDDING MODEL
# ==========================================

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded!")


# ==========================================
# 3. CONNECT TO CHROMADB
# ==========================================

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(
    name="ramayana_chunks"
)

print("ChromaDB connected!")
print("Total stored chunks:", collection.count())


# ==========================================
# 4. LOAD FLAN-T5
# ==========================================

model_name = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(model_name)

llm = AutoModelForSeq2SeqLM.from_pretrained(model_name)

llm.eval()

print("Flan-T5 loaded!")


# ==========================================
# 5. SENTENCE SPLITTING FUNCTION
# ==========================================

def split_into_sentences(text):

    # Split at sentence-ending punctuation.
    sentences = re.split(r"(?<=[.!?])\s+", text)

    # Remove empty or very short fragments.
    sentences = [
        sentence.strip()
        for sentence in sentences
        if len(sentence.strip()) >= 20
    ]

    return sentences


# ==========================================
# 6. CONTEXT COMPRESSION FUNCTION
# ==========================================

def compress_context(question, retrieved_chunks, top_n=3):

    # Convert retrieved chunks into individual sentences.
    all_sentences = []

    for chunk in retrieved_chunks:

        sentences = split_into_sentences(chunk)

        all_sentences.extend(sentences)

    # Remove duplicate sentences while preserving order.
    all_sentences = list(dict.fromkeys(all_sentences))

    if not all_sentences:
        return []

    # Create embedding for the question.
    question_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True
    )

    # Create embeddings for all sentences.
    sentence_embeddings = embedding_model.encode(
        all_sentences,
        normalize_embeddings=True,
        convert_to_tensor=True
    )

    # Calculate cosine similarity.
    # Because embeddings are normalized,
    # dot product = cosine similarity.
    question_tensor = torch.tensor(
        question_embedding,
        dtype=torch.float32
    )

    similarities = torch.matmul(
        sentence_embeddings,
        question_tensor
    )

    # Get indices of the top relevant sentences.
    top_indices = torch.argsort(
        similarities,
        descending=True
    )[:top_n]

    compressed_sentences = []

    for index in top_indices:

        sentence = all_sentences[index.item()]
        score = similarities[index].item()

        compressed_sentences.append({
            "sentence": sentence,
            "score": score
        })

    return compressed_sentences


# ==========================================
# 7. PROCESS ALL EVALUATION QUESTIONS
# ==========================================

ragas_results = []

for sample in evaluation_data:

    question = sample["question"]
    reference = sample["reference"]

    print("\n" + "=" * 60)
    print("QUESTION:", question)
    print("=" * 60)

    # --------------------------------------
    # Retrieve top 5 chunks from ChromaDB
    # --------------------------------------

    query_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=5,
        include=["documents", "metadatas", "distances"]
    )

    retrieved_chunks = results["documents"][0]

    print("\nRetrieved chunks:", len(retrieved_chunks))

    # --------------------------------------
    # Compress retrieved context
    # --------------------------------------

    compressed_context = compress_context(
        question,
        retrieved_chunks,
        top_n=3
    )

    context = "\n".join(
        item["sentence"]
        for item in compressed_context
    )

    print("\nCOMPRESSED CONTEXT:")

    for item in compressed_context:
        print(
            f"\nSimilarity: {item['score']:.4f}"
        )
        print(item["sentence"])

    # --------------------------------------
    # Build prompt
    # --------------------------------------

    prompt = f"""
Answer the question using only the context.
Give a short and direct answer.
If the answer is not available in the context, say "I don't know".

Question:
{question}

Context:
{context}

Answer:
"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )

    # --------------------------------------
    # Generate answer
    # --------------------------------------

    with torch.inference_mode():

        output = llm.generate(
            **inputs,
            max_new_tokens=40,
            num_beams=4,
            do_sample=False
        )

    answer = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

    print("\nGENERATED ANSWER:")
    print(answer)

    print("\nREFERENCE ANSWER:")
    print(reference)

    # --------------------------------------
    # Save evaluation output
    # --------------------------------------

    ragas_results.append({
        "user_input": question,
        "retrieved_contexts": [
            item["sentence"]
            for item in compressed_context
        ],
        "response": answer,
        "reference": reference
    })


# ==========================================
# 8. SAVE RESULTS
# ==========================================

with open(
    "ramayana_ragas_compressed.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        ragas_results,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\n" + "=" * 60)
print("CONTEXT COMPRESSION COMPLETED!")
print("Results saved to ramayana_ragas_compressed.json")
print("=" * 60)
