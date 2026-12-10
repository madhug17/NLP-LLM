"""
Semantic Similarity
Purpose: Measures how closely the meaning of two sentences matches.
Unlike exact string matching, semantic similarity can recognize sentences that use different words but express the same meaning.
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)
sentence_1 = "Rama was the son of Dasharatha."
sentence_2 = "Dasharatha was Rama's father."
embedding_1 = model.encode([sentence_1])
embedding_2 = model.encode([sentence_2])
print("Embedding 1 shape:", embedding_1.shape)
print("Embedding 2 shape:", embedding_2.shape)
similarity = cosine_similarity(
    embedding_1,
    embedding_2
)[0][0]
print("\nSentence 1:", sentence_1)
print("Sentence 2:", sentence_2)
print("\nSemantic Similarity:", round(float(similarity), 4))