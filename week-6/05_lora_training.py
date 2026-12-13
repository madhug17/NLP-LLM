import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.utils.data import Dataset, DataLoader
from peft import LoraConfig, TaskType, get_peft_model

MODEL_NAME = "distilbert/distilgpt2"
DATASET_PATH = "instruction_dataset.json"
batch_size = 2
epochs = 20
lr = 3e-4 
max_length = 128

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8, # Doubling r from 8 to 16 doubles trainable params to ~294,912 (0.36%)
    lora_dropout=0.05,
    lora_alpha=16,# Rule of thumb: keep lora_alpha = 2 * r
    target_modules=["c_attn"],
    fan_in_fan_out=True,
    bias="none"
)

model = get_peft_model(model, lora_config)
model.to(device)
model.print_trainable_parameters()

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    data = json.load(file)

class InstructionDataset(Dataset):
    def __init__(self, data):
        self.examples = []
        for item in data:
            prompt = (
                "### Instruction:\n"
                + item["instruction"]
                + "\n### Response:\n"
            )
            prompt_ids = tokenizer(
                prompt,
                add_special_tokens=False
            )["input_ids"]
            response_ids = tokenizer(
                item["response"] + tokenizer.eos_token,
                add_special_tokens=False
            )["input_ids"]
            input_ids = (prompt_ids + response_ids)[:max_length]
            labels = ([-100] * len(prompt_ids) + response_ids)[:max_length]
            
            self.examples.append({
                "input_ids": input_ids,
                "labels": labels
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]

dataset = InstructionDataset(data)

def collate_fn(batch):
    input_ids_list = []
    labels_list = []
    attention_masks = []
    
    for item in batch:
        input_ids = item["input_ids"]
        labels = item["labels"]
        padding_length = max_length - len(input_ids)
        
        input_ids = input_ids + ([tokenizer.pad_token_id] * padding_length)
        labels = labels + ([-100] * padding_length)
        attention_mask = [1] * (max_length - padding_length) + [0] * padding_length
        
        input_ids_list.append(input_ids)
        labels_list.append(labels)
        attention_masks.append(attention_mask)
        
    return {
        "input_ids": torch.tensor(input_ids_list, dtype=torch.long),
        "labels": torch.tensor(labels_list, dtype=torch.long),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long)
    }

loader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=True,
    collate_fn=collate_fn
)

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=lr
)

model.train()
for epoch in range(epochs):
    total_loss = 0
    for batch in loader:
        optimizer.zero_grad()
        outputs = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            labels=batch["labels"].to(device)
        )
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
    average_loss = total_loss / len(loader)
    print(f"Epoch {epoch + 1}/{epochs} | Loss: {average_loss:.4f}")

model.save_pretrained("./lora_adapter")
tokenizer.save_pretrained("./lora_adapter")

print("\nLoRA training completed!")
print("Adapter saved in ./lora_adapter")
