import json
with open("ramayana_ragas_dataset.json","r",encoding="utf-8") as file:
    data = json.load(file)
print("Total evaluation samples:", len(data))
for index,item in enumerate(data,start=1):
    print("\nQuestion:", item["user_input"])
    print("Retrieved chunks:", len(item["retrieved_contexts"]))
    print("Generated answer:", item["response"])
    print("Reference answer:", item["reference"])