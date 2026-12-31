import psycopg

conn = psycopg.connect(
    host="127.0.0.1",
    port=54068,
    dbname="postgres",
    user="postgres",
    password="postgres"
)

results = conn.execute(
    """
    SELECT indexname, indexdef
    FROM pg_indexes
    WHERE tablename = 'ramayana_chunks';
    """
).fetchall()

for name, definition in results:
    print("Index Name:", name)
    print("Definition:", definition)
    print()

conn.close()