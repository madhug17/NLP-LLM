import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
model_name = "openai-community/gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()
print("GPT-2 model loaded!")
print("\nModel Configuration:")
print("Number of layer:",model.config.n_layer)
print("Number of attention heads:",model.config.n_head)
print("number of dimension:",model.config.n_embd)
print("Vocabulary size:", model.config.vocab_size)

# input text 
text = "Cristiano Ronaldo famous in the past"
input = tokenizer(text,return_tensors='pt') # Converts those IDs into PyTorch tensors because we specified "pt" 
# and pt means pytorch
print("\n Input text:",text)
print("Token IDs:",input['input_ids'])
print("Input shape:", input["input_ids"].shape)

# PASS INPUT THROUGH GPT-2

with torch.inference_mode():
    outputs = model(**input)
# UNDERSTAND OUTPUT
logits = outputs.logits # Scores for every vocabulary token
print("\nLogits shape:", logits.shape)

last_token_logits = logits[0,-1,:]
next_token_ids = torch.argmax(last_token_logits).item()
next_token = tokenizer.decode([next_token_ids])
print("\nPredicted next token:", next_token)
