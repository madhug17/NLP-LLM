import torch
from transformers import AutoTokenizer,pipeline
model = "distilbert/distilgpt2"
tokenizer = AutoTokenizer.from_pretrained(model)
generator = pipeline(
    "text-generation",
    model= model,
    tokenizer = tokenizer,
    device = -1 # CPU
)
prompt = "Artificial intelligence is transforming the world because"
results = generator(
    prompt,
    max_new_tokens = 60,
    do_sample=True,
    temperature = 0.7,
    top_k = 3,
    pad_token_id = tokenizer.eos_token_id,
    repetition_penalty = 1.2,
    no_repeat_ngram_size = 3
)
print("\nGenerated response:")
print(results[0]["generated_text"])