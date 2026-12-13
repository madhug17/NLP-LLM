import json
from transformers import AutoTokenizer 
with open("instruction_dataset.json","r",encoding="utf-8") as file:
    dataset = json.load(file)
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token
for sample in dataset:
    instruction = sample["instruction"]
    response = sample["response"]
    prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"
    prompt_ids = tokenizer(
        prompt,
        add_special_tokens = False
    )["input_ids"]
    response_ids= tokenizer(
        response+tokenizer.eos_token,
        add_special_tokens = False
    )["input_ids"]
    input_ids = prompt_ids+response_ids
    # mask instruction tokens
    labels = [-100] * len(prompt_ids)+response_ids
    print("\nInstruction:", instruction)
    print("Response:", response)

    print("Input IDs:", input_ids)
    print("Labels:", labels)

    print("Input length:", len(input_ids))
    print("Prompt length:", len(prompt_ids))
    print("Response length:", len(response_ids))