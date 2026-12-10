#Relevancy is the evaluation metric
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)
question = "Who was the prince of Ayodhya?"
generated_question = "Who is the king of ayodhya"
question_embedding = model.encode([question])
generated_question_embedding = model.encode([generated_question])
similarity = cosine_similarity(
    question_embedding,
    generated_question_embedding
)[0][0]
print("Original question:", question)
print("Generated question:", generated_question)
print("Answer Relevancy:", round(float(similarity), 4))