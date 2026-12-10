import json
evaluation_data = [
    {
        "question": "Who was the father of Rama?",
        "reference": "Dasharatha was the father of Rama."
    },
    {
        "question": "Who was Rama's younger brother?",
        "reference": "Lakshmana was Rama's younger brother."
    },
    {
        "question": "Who was Rama's wife?",
        "reference": "Sita was Rama's wife."
    },
    {
        "question": "Which kingdom did Rama belong to?",
        "reference": "Rama belonged to the kingdom of Ayodhya."
    },
    {
        "question": "Who was Hanuman devoted to?",
        "reference": "Hanuman was devoted to Lord Rama."
    }
]
with open("ramayana_evaluation.json", "w", encoding="utf-8") as file:
    json.dump(evaluation_data, file, indent=4, ensure_ascii=False)
print("Evaluation dataset created successfully!")
print("Total questions:", len(evaluation_data))
for index,item in enumerate(evaluation_data,start=1):
    print(f"\nQuestion {index}: {item['question']}")
    print(f"Reference: {item['reference']}")
