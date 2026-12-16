import json
from datasets import Dataset
preference_data = [
    {
        "prompt": "What is Python?",
        "chosen": "Python is a high-level programming language.",
        "rejected": "Python is just a random computer thing."
    },
    {
        "prompt": "What is RAG?",
        "chosen": "RAG retrieves relevant external information to generate grounded answers.",
        "rejected": "RAG is a programming language."
    },
    {
        "prompt": "What is machine learning?",
        "chosen": "Machine learning allows systems to learn patterns from data.",
        "rejected": "Machine learning means computers are physically learning."
    },
    {
        "prompt": "What is an LLM?",
        "chosen": "An LLM is a large language model trained to understand and generate text.",
        "rejected": "An LLM is a type of database."
    },
    {
        "prompt": "What is Docker?",
        "chosen": "Docker packages applications and their dependencies into containers.",
        "rejected": "Docker is a programming language used to build websites."
    },
    {
        "prompt": "What is an embedding?",
        "chosen": "An embedding represents data as a numerical vector.",
        "rejected": "An embedding is a database table."
    },
    {
        "prompt": "What is fine-tuning?",
        "chosen": "Fine-tuning adapts a pretrained model using additional training data.",
        "rejected": "Fine-tuning means deleting the pretrained model."
    },
    {
        "prompt": "What is attention in Transformers?",
        "chosen": "Attention helps a model weigh the importance of different tokens.",
        "rejected": "Attention is a technique for compressing images."
    }
]
required_feids = {"prompt", "chosen", "rejected"}
for i,item in enumerate(preference_data):
    missing = required_feids - set(item.keys())
    if missing:
        raise ValueError(f"Example {i} is missing: {missing}")
    if not all(item[field].strip() for field in required_feids):
        raise ValueError(f"Example {i} contains an empty field.")
dataset = Dataset.from_list(preference_data)
with open("dpo_preference_data.json", "w", encoding="utf-8") as f:
    json.dump(preference_data, f, indent=4, ensure_ascii=False)
dataset.save_to_disk("./dpo_dataset")
print("DPO dataset prepared successfully!")
print("Number of examples:", len(dataset))
print("Columns:", dataset.column_names)
print("\nFirst example:")
print(dataset[0])