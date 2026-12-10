from sentence_transformers import SentenceTransformer,util
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)
print("Embedding model loaded!")
documents = [
    "Rama was the prince of Ayodhya.",
    "Hanuman was a devoted follower of Rama.",
    "Machine learning helps computers learn patterns."
]
document_embeddings = model.encode(
    documents,
    convert_to_tensor=True,
    normalize_embeddings=True
)
print("\nDocument embeddings shape:")
print(document_embeddings.shape)
input = "Who was the prince of Ayodhya?"
query_embedding = model.encode(
    input,
    convert_to_tensor= True,
    normalize_embeddings=True
)
similarity_scores = util.cos_sim(
    query_embedding,document_embeddings
)
print("\nSimilarity scores:")

for i, score in enumerate(similarity_scores[0]):
    print(
         f"Document {i + 1}: {score.item():.4f}"
    )
best_match_index = similarity_scores.argmax().item()
print("\nMost relevant document:")
print(documents[best_match_index])
print(
    "Similarity score:",
    similarity_scores[0][best_match_index].item()
)