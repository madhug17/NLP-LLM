import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

MODEL_NAME = "distilbert/distilgpt2"

BATCH_SIZE = 2
EPOCHS = 3
LEARNING_RATE = 2e-5
MAX_LENGTH = 128

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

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

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

tokenizer.pad_token = tokenizer.eos_token

class PreferenceDataset(Dataset):

    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]

        chosen_text = (
            "Prompt: " + item["prompt"] +
            "\nResponse: " + item["chosen"]
        )

        rejected_text = (
            "Prompt: " + item["prompt"] +
            "\nResponse: " + item["rejected"]
        )

        return chosen_text, rejected_text

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=1,
    pad_token_id=tokenizer.pad_token_id
)

model.config.pad_token_id = tokenizer.pad_token_id

model.to(device)

print("\nReward model loaded!")

def collate_fn(batch):
    chosen_texts = [item[0] for item in batch]
    rejected_texts = [item[1] for item in batch]

    chosen_tokens = tokenizer(
        chosen_texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    rejected_tokens = tokenizer(
        rejected_texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    return chosen_tokens, rejected_tokens

dataset = PreferenceDataset(preference_data)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

model.train()

for epoch in range(EPOCHS):

    total_loss = 0

    for chosen_batch, rejected_batch in loader:

        chosen_input_ids = chosen_batch["input_ids"].to(device)
        chosen_attention_mask = chosen_batch["attention_mask"].to(device)

        rejected_input_ids = rejected_batch["input_ids"].to(device)
        rejected_attention_mask = rejected_batch["attention_mask"].to(device)

        chosen_rewards = model(
            input_ids=chosen_input_ids,
            attention_mask=chosen_attention_mask
        ).logits.squeeze(-1)

        rejected_rewards = model(
            input_ids=rejected_input_ids,
            attention_mask=rejected_attention_mask
        ).logits.squeeze(-1)

        loss = -torch.nn.functional.logsigmoid(
            chosen_rewards - rejected_rewards
        ).mean()

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(loader)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"| Loss: {average_loss:.4f}"
    )

model.save_pretrained("./reward_model")
tokenizer.save_pretrained("./reward_model")

print("\nReward model training completed!")
print("Saved to ./reward_model")
