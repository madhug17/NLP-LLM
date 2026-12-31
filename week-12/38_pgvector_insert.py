import psycopg
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer
conn = psycopg.connect( # connecting the python with postgres SQL 
    host="127.0.0.1",
    port=54068,
    dbname="postgres",
    user="postgres",
    password="postgres"
)
register_vector(conn) #Enables Python vector support
model = SentenceTransformer("all-MiniLM-L6-v2")
documents = [
    "Rama's father was King Dasharatha.",
    "Rama's wife was Sita.",
    "Rama's younger brother was Lakshmana."
]
embeddings = model.encode(documents)
for text,embedding in zip(documents,embeddings):
    conn.execute(
        """
        INSERT INTO ramayana_chunks
        (content, source, page, embedding)
        VALUES (%s, %s, %s, %s)
        """,
        (text, "ramayana.pdf", 1, embedding)
    )
conn.commit()
conn.close()

print("Embeddings inserted successfully!")