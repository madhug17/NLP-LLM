from qdrant_client import models,QdrantClient
client = QdrantClient(path="qdrant_db")
collecction_name = "filter_demo"
client.create_payload_index(
    collection_name=collecction_name,
    field_name="source",
    field_schema=models.PayloadSchemaType.KEYWORD
)
client.create_payload_index(
    collection_name=collecction_name,
    field_name="page",
    field_schema=models.PayloadSchemaType.INTEGER
)
print("Payload indexing completed!")

client.close()