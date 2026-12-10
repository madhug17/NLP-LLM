import os
import math
import torch

from torch.utils.data import Dataset

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer
)

model_name = "distilbert/distilgpt2"

dataset_path = "../week-3/mini-GPT-training/cleaned_text.txt"

if not os.path.exists(dataset_path):
    raise FileNotFoundError(
        f"Dataset not found: {dataset_path}"
    )

with open(dataset_path, "r", encoding="utf-8") as file:
    text = file.read()

if not text.strip():
    raise ValueError("Dataset is empty!")

print("Dataset loaded!")
print("Total characters:", len(text))

split_index = int(len(text) * 0.9)

train_text = text[:split_index]
validation_text = text[split_index:]

print("\nTraining characters:", len(train_text))
print("Validation characters:", len(validation_text))

tokenizer = AutoTokenizer.from_pretrained(model_name)

tokenizer.pad_token = tokenizer.eos_token

train_token_ids = tokenizer.encode(
    train_text,
    add_special_tokens=False
)

validation_token_ids = tokenizer.encode(
    validation_text,
    add_special_tokens=False
)

print("\nTraining tokens:", len(train_token_ids))
print("Validation tokens:", len(validation_token_ids))

block_size = 128 

class TextDataset(Dataset):

    def __init__(self, token_ids, block_size):
        self.examples = []

        for i in range(
            0,
            len(token_ids) - block_size + 1,
            block_size
        ):

            chunk = token_ids[i:i + block_size]

            self.examples.append(
                torch.tensor(chunk, dtype=torch.long)
            )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):

        return {
            "input_ids": self.examples[index]
        }

train_dataset = TextDataset(
    train_token_ids,
    block_size
)

eval_dataset = TextDataset(
    validation_token_ids,
    block_size
)

print("\nTraining examples:", len(train_dataset))
print("Evaluation examples:", len(eval_dataset))

if len(train_dataset) == 0:
    raise ValueError(
        "Not enough training tokens to create sequences!"
    )

if len(eval_dataset) == 0:
    raise ValueError(
        "Not enough validation tokens to create sequences!"
    )

model = AutoModelForCausalLM.from_pretrained(
    model_name
)

model.config.pad_token_id = tokenizer.pad_token_id

print("\nPretrained GPT-2 model loaded!")

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

training_args = TrainingArguments(

    output_dir="./gpt2_finetune_checkpoints",

    per_device_train_batch_size=1,

    per_device_eval_batch_size=1,

    num_train_epochs=1,

    max_steps=50, # looked at 50 chunks of 128 tokens

    learning_rate=5e-5,

    logging_steps=10,

    save_strategy="no",

    report_to="none"

)

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=eval_dataset,

    data_collator=data_collator,

    processing_class=tokenizer

)

print("\nStarting fine-tuning...")

trainer.train()

print("\nFine-tuning completed!")

print("\nStarting evaluation...")

metrics = trainer.evaluate()

eval_loss = metrics["eval_loss"]

perplexity = math.exp(eval_loss)

print("\nEvaluation Results")
print("--------------------------")

print("Evaluation Loss:", eval_loss)

print("Perplexity:", perplexity)

output_dir = "./ramayana_distilgpt2_finetuned"

trainer.save_model(output_dir)

tokenizer.save_pretrained(output_dir)

print("\nFine-tuned model saved successfully!")

"""
\[
P=e^{4.3678}\approx78.87
\],
\[
P=e^{\text{Evaluation Loss}}
\]
"""
