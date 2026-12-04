import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
model_name = "openai-community/gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()
print("GPT-2 loaded successfully!")
prompt = "Once upon a time"
inputs = tokenizer(
    prompt,
    return_tensors = "pt"
)
print("\nInput prompt:", prompt)
print("Input IDs:", inputs["input_ids"])

with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens = 50,
        do_sample = True,
        temperature = 0.8,
        top_k= 50,
        pad_token_id=tokenizer.eos_token_id
    )
generated_text = tokenizer.decode(
    output[0],
    skip_special_tokens = True
)
print("\nGenerated Text:")
print(generated_text)

print("\nOriginal token count:", inputs["input_ids"].shape[1])
print("Generated token count:", output.shape[1])
print(
    "New tokens generated:",
    output.shape[1] - inputs["input_ids"].shape[1]
)