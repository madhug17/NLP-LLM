import json
dataset = [
    {
        "instruction": "Who was the father of Rama?",
        "response": "Dasharatha was the father of Rama."
    },
    {
        "instruction": "Who was the wife of Rama?",
        "response": "Sita was the wife of Rama."
    },
    {
        "instruction": "Who was the younger brother of Rama?",
        "response": "Lakshmana was the younger brother of Rama."
    },
    {
        "instruction": "Which kingdom did Rama rule?",
        "response": "Rama ruled the kingdom of Ayodhya."
    }
]
with open("instruction_dataset.json","w",encoding="utf-8") as file:
    json.dump(dataset,file,indent=4,ensure_ascii=False) # so this indent will make it follow the structure 
print("Dataset created successfully!")
print("Total examples:", len(dataset))