import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "./reward_model"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()

test_data = [
    {
        "prompt": "What is Python?",
        "chosen": "Python is a high-level programming language.",
        "rejected": "Python is just a random computer thing."
    },
    {
        "prompt": "What is RAG?",
        "chosen": "RAG retrieves external information to generate grounded answers.",
        "rejected": "RAG is a programming language."
    },
    {
        "prompt": "What is Docker?",
        "chosen": "Docker packages applications into containers.",
        "rejected": "Docker is a programming language."
    }
]

def get_reward(prompt, response):
    text = (
        "Prompt: " + prompt +
        "\nResponse: " + response
    )
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }
    with torch.no_grad():
        output = model(**inputs)
    return output.logits.item()

for item in test_data:
    chosen_score = get_reward(
        item["prompt"],
        item["chosen"]
    )
    rejected_score = get_reward(
        item["prompt"],
        item["rejected"]
    )
    print("\nQuestion:", item["prompt"])
    print("Chosen reward:", round(chosen_score, 4))
    print("Rejected reward:", round(rejected_score, 4))
    if chosen_score > rejected_score:
        print("Result: Correct ranking!")
    else:
        print("Result: Incorrect ranking!")
