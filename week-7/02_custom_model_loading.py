import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
model = "distilbert/distilgpt2"
device = 'cpu'
tokenizer = AutoTokenizer.from_pretrained(model)
tokenizer.pad_token = tokenizer.eos_token
model_ = AutoModelForCausalLM.from_pretrained(model)
model_.to(device)
model_.eval()
prompt = input("\nEnter your prompt: ")
input = tokenizer(
    prompt,
    return_tensors = 'pt',
).to(device)
print("\nInput IDs shape:", input["input_ids"].shape)
with torch.no_grad():
    outputs = model_.generate(
        **input,
        max_new_tokens=60,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
        pad_token_id=tokenizer.eos_token_id
    )
generated_text = tokenizer.decode(
    outputs[0],
    skip_special_tokens = True
)
print(generated_text)
print("\n========== STATISTICS ==========")
print("Input tokens:", input["input_ids"].shape[1])
print("Total output tokens:", outputs.shape[1])
print(
    "New tokens generated:",
    outputs.shape[1] - input["input_ids"].shape[1]
)
