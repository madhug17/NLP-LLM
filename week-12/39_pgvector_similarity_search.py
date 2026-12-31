import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

conn = psycopg.connect(
    host="127.0.0.1",
    port=54068,
    dbname="postgres",
    user="postgres",
    password="postgres"
)

register_vector(conn)

model = SentenceTransformer("all-MiniLM-L6-v2")

question = input("Enter your question: ")

query_embedding = model.encode(question)

results = conn.execute(
    """
    SELECT content,
           1 - (embedding <=> %s) AS similarity
    FROM ramayana_chunks
    ORDER BY embedding <=> %s
    LIMIT 3
    """,
    (query_embedding, query_embedding)
).fetchall()

print("\n--- Search Results ---")

for content, similarity in results:
    print(f"Content: {content}")
    print(f"Similarity: {similarity:.4f}\n")

conn.close()