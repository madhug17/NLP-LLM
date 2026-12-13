# SFT means Supervised Fine-Tuning
import json
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from torch.utils.data import DataLoader,Dataset
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
with open("instruction_dataset.json","r",encoding="utf-8") as file:
    dataset = json.load(file)
model_name = "distilgpt2" # loading for Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
class InstructionDataset(Dataset):
    def __init__(self,data):
        self.example = []
        for sample in data:
            prompt = (
                f"### Instruction:\n{sample['instruction']}"
                f"\n\n### Response:\n"
            )
            response = sample["response"] + tokenizer.eos_token
            prompt_ids = tokenizer(
                prompt,
                add_special_tokens = False
            )["input_ids"]
            response_ids = tokenizer(
                response,
                add_special_tokens = False
            )["input_ids"]
            input_ids = prompt_ids + response_ids
            labels = (
                [-100]*len(prompt_ids) + response_ids
            )
            self.example.append({
                "input_ids": input_ids,
                "labels": labels
            })
    def __len__(self):
        return len(self.example)
    def __getitem__(self, index):
        return self.example[index]
train_dataset = InstructionDataset(dataset)
def collate_fn(batch):
    max_length = max(
        len(item["input_ids"]) for item in batch
    )
    input_ids = []
    labels = []
    attention_masks = []
    for item in batch:
        padding_length = max_length - len(item["input_ids"])
        input_ids.append(
            item["input_ids"] + [tokenizer.pad_token_id] * padding_length
        )
        labels.append(
            item["labels"] + [-100] * padding_length
        )
        attention_masks.append(
            [1] * len(item["input_ids"]) + [0] * padding_length
        )
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(attention_masks)
    }
train_loader = DataLoader(
    train_dataset,
    batch_size=2,
    shuffle=True,
    collate_fn=collate_fn
)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.to(device)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr = 5e-5
)
epochs = 30
for epoch in range(epochs):
    model.train()
    total_loss = 0
    for batch in train_loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        optimizer.zero_grad()
        # where actual SFT happens!
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_loss = total_loss / len(train_loader)
    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Loss: {avg_loss:.4f}"
    )
model.save_pretrained("./sft_model")
tokenizer.save_pretrained("./sft_model")
print("SFT training completed!")
print("Final training loss:", avg_loss)