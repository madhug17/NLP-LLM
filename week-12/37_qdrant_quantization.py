from qdrant_client import QdrantClient, models
client = QdrantClient(path="qdrant_db")
collection_name = "filter_demo"
client.update_collection(
    collection_name=collection_name,
    quantization_config=models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(
            type=models.ScalarType.INT8,
            quantile=0.99,
            always_ram=True)
    )
)
client.close()