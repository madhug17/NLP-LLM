import psycopg

conn = psycopg.connect(
    host="127.0.0.1",
    port=54068,
    dbname="postgres",
    user="postgres",
    password="postgres"
)

conn.execute(
    """
    CREATE INDEX IF NOT EXISTS ramayana_hnsw_idx
    ON ramayana_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
    """
)

conn.commit()
conn.close()

print("HNSW index created successfully!")