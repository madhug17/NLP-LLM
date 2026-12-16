
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "./merged_lora_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH,attn_implementation = "flash_attention_2")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH
)

prompt = "Rama was a great king"

inputs = tokenizer(
    prompt,
    return_tensors="pt"
)

outputs = model.generate(
    **inputs,
    max_new_tokens=40,
    do_sample=False,
    pad_token_id=tokenizer.eos_token_id,
    new_cache = True
)

print(tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
))
