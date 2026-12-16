
from datasets import Dataset
from transformers import AutoTokenizer

# Load the same tokenizer used by our SFT model
tokenizer = AutoTokenizer.from_pretrained("./sft_model")

# GPT-2 uses EOS as padding
tokenizer.pad_token = tokenizer.eos_token

# Training prompts
prompts = [
    "Explain RAG in simple words.",
    "What is the difference between LoRA and QLoRA?",
    "Explain how self-attention works.",
    "What is the purpose of an embedding model?",
    "Explain supervised fine-tuning."
]

# Convert prompts into token IDs
def tokenize_prompt(example):
    return tokenizer(
        example["prompt"],
        truncation=True,
        max_length=64,
        padding=False
    )

# Create Hugging Face dataset
dataset = Dataset.from_dict({
    "prompt": prompts
})

tokenized_dataset = dataset.map(
    tokenize_prompt,
    remove_columns=["prompt"]
)

print("\n========== PPO DATASET ==========")
print("Number of prompts:", len(tokenized_dataset))
print("Dataset columns:", tokenized_dataset.column_names)

for i in range(len(tokenized_dataset)):
    ids = tokenized_dataset[i]["input_ids"]

    print(f"\nPrompt {i+1}")
    print("Input IDs:", ids)
    print("Decoded:", tokenizer.decode(ids))

# Save dataset
tokenized_dataset.save_to_disk("./ppo_dataset")

print("\nPPO dataset saved successfully!")
