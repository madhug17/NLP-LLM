
import torch
from transformers import (
    AutoTokenizer,
    GPT2ForSequenceClassification
)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("./sft_model")

print("Loading critic from SFT weights...")

value_model = GPT2ForSequenceClassification.from_pretrained(
    "./sft_model",
    num_labels=1,
    pad_token_id=tokenizer.pad_token_id,
    ignore_mismatched_sizes=True
)

value_model.to("cpu")
value_model.eval()

prompt = "Explain RAG in simple words."

inputs = tokenizer(
    prompt,
    return_tensors="pt"
)

with torch.no_grad():
    outputs = value_model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"]
    )

print("\n========== CRITIC TEST ==========")
print("Input shape:", inputs["input_ids"].shape)
print("Sequence classification output:", outputs.logits.shape)
print("Score layer available:", hasattr(value_model, "score"))

# Save the corrected critic
value_model.save_pretrained("./value_model")
tokenizer.save_pretrained("./value_model")

print("\nCritic saved successfully!")
