import json
import torch
import chromadb

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

with open("ramayana_evaluation.json", "r", encoding="utf-8") as file:
    evaluation_data = json.load(file)

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(
    name="ramayana_chunks"
)

print("Connected to ChromaDB!")
print("Total stored chunks:", collection.count())

model_name = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
llm = AutoModelForSeq2SeqLM.from_pretrained(model_name)

llm.eval()

ragas_data = []

for item in evaluation_data:

    question = item["question"]
    reference = item["reference"]

    print("\n" + "=" * 50)
    print("QUESTION:", question)

    query_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=5,# changed too 5 
        include=["documents", "metadatas", "distances"]
    )
    print("\nRETRIEVAL DEBUG")
    for i, document in enumerate(results["documents"][0],start=1):
        distance = results["distances"][0][i-1]
        print(f"\nChunk {i}")
        print("Cosine distance:", round(distance, 4))
        print("Text:", document[:700])

    retrieved_contexts = results["documents"][0]

    context = "\n".join(retrieved_contexts)

    prompt = f"""
    Answer the question using only the given context.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=1024,
        truncation=True # example of this Everyday words: Shortening a long word like examination to exam or photograph to photo.
    )
    print("Input tokens:", inputs["input_ids"].shape[1])
    actual = tokenizer.decode(
        inputs["input_ids"][0],
        skip_special_tokens = True # it helps to hide the special cases like  / <s>: Marks the start of a sentence.
    )
    print("\nACTUAL PROMPT SENT TO FLAN-T5:")
    print(actual)


    with torch.inference_mode():
        output = llm.generate(
            **inputs,
            max_new_tokens=100,
            num_beams = 4,
            do_sample=False
        )

    answer = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

    print("GENERATED ANSWER:", answer)
    print("REFERENCE ANSWER:", reference)

    ragas_data.append({
        "user_input": question,
        "retrieved_contexts": retrieved_contexts,
        "response": answer,
        "reference": reference
    })

with open(
    "ramayana_ragas_dataset.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        ragas_data,
        file,
        indent=4,
        ensure_ascii=False
    )

print("\n================================")
print("RAGAS evaluation data prepared!")
print("Total questions:", len(ragas_data))
print("================================")
