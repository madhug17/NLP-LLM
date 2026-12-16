
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

DEVICE = "cpu"

tokenizer = AutoTokenizer.from_pretrained("./sft_model")
tokenizer.pad_token = tokenizer.eos_token

model_paths = {
    "SFT": "./sft_model",
    "PPO": "./ppo_actor",
    "DPO": "./dpo_model"
}

models = {}

for name, path in model_paths.items():
    print(f"Loading {name} model...")
    model = AutoModelForCausalLM.from_pretrained(path)
    model.to(DEVICE)
    model.eval()
    models[name] = model

prompts = [
    "What is Python?",
    "Explain RAG.",
    "What is the difference between LoRA and QLoRA?"
]

for question in prompts:

    # Match the instruction-response format used during SFT
    formatted_prompt = (
        f"### Instruction:\n"
        f"{question}\n\n"
        f"### Response:\n"
    )

    print("\n" + "=" * 70)
    print("QUESTION:", question)
    print("=" * 70)

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=128
    ).to(DEVICE)

    for name, model in models.items():

        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=40,
                min_new_tokens=1,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )

        new_tokens = output[0][inputs["input_ids"].shape[1]:]

        answer = tokenizer.decode(
            new_tokens,
            skip_special_tokens=True
        )

        print(f"\n{name} MODEL:")
        print(repr(answer.strip()))

        print("Generated token IDs:", new_tokens.tolist())

print("\nComparison completed!")
