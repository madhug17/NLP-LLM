
import json
import torch

from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_NAME = "distilbert/distilgpt2"
DATASET_PATH = "instruction_dataset.json"

BATCH_SIZE = 2
EPOCHS = 20
LEARNING_RATE = 2e-4
MAX_LENGTH = 128

OUTPUT_DIR = "./qlora_adapter"


# ==========================================
# 2. CHECK CUDA
# ==========================================

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available! "
        "Install CUDA-enabled PyTorch before running QLoRA."
    )

print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 3. LOAD TOKENIZER
# ==========================================

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

tokenizer.pad_token = tokenizer.eos_token


# ==========================================
# 4. CONFIGURE 4-BIT NF4
# ==========================================

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)


# ==========================================
# 5. LOAD QUANTIZED MODEL
# ==========================================

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto"
)

model.config.use_cache = False

print("4-bit model loaded successfully!")


# ==========================================
# 6. PREPARE FOR K-BIT TRAINING
# ==========================================

model = prepare_model_for_kbit_training(model)


# ==========================================
# 7. CONFIGURE LoRA
# ==========================================

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["c_attn"],
    bias="none"
)

model = get_peft_model(model, lora_config)

model.print_trainable_parameters()


# ==========================================
# 8. LOAD DATASET
# ==========================================

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    data = json.load(file)


# ==========================================
# 9. CREATE INSTRUCTION DATASET
# ==========================================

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

            input_ids = prompt_ids + response_ids

            labels = (
                [-100] * len(prompt_ids)
                + response_ids
            )

            input_ids = input_ids[:MAX_LENGTH]
            labels = labels[:MAX_LENGTH]

            self.examples.append({
                "input_ids": input_ids,
                "labels": labels
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


dataset = InstructionDataset(data)


# ==========================================
# 10. BATCH PADDING
# ==========================================

def collate_fn(batch):

    input_ids_list = []
    labels_list = []
    attention_masks = []

    for item in batch:

        input_ids = item["input_ids"]
        labels = item["labels"]

        padding_length = MAX_LENGTH - len(input_ids)

        input_ids = input_ids + (
            [tokenizer.pad_token_id] * padding_length
        )

        labels = labels + (
            [-100] * padding_length
        )

        attention_mask = (
            [1] * (MAX_LENGTH - padding_length)
            + [0] * padding_length
        )

        input_ids_list.append(input_ids)
        labels_list.append(labels)
        attention_masks.append(attention_mask)

    return {
        "input_ids": torch.tensor(
            input_ids_list, dtype=torch.long
        ),
        "labels": torch.tensor(
            labels_list, dtype=torch.long
        ),
        "attention_mask": torch.tensor(
            attention_masks, dtype=torch.long
        )
    }


loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)


# ==========================================
# 11. OPTIMIZER
# ==========================================

optimizer = torch.optim.AdamW(
    filter(
        lambda p: p.requires_grad,
        model.parameters()
    ),
    lr=LEARNING_RATE
)


# ==========================================
# 12. TRAINING
# ==========================================

input_device = model.get_input_embeddings().weight.device

model.train()

for epoch in range(EPOCHS):

    total_loss = 0

    for batch in loader:

        optimizer.zero_grad()

        outputs = model(
            input_ids=batch["input_ids"].to(input_device),
            attention_mask=batch["attention_mask"].to(input_device),
            labels=batch["labels"].to(input_device)
        )

        loss = outputs.loss

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(loader)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"| Loss: {average_loss:.4f}"
    )


model.save_pretrained(OUTPUT_DIR)

tokenizer.save_pretrained(OUTPUT_DIR)

print("\nQLoRA training completed!")

print("Adapter saved at:", OUTPUT_DIR)
