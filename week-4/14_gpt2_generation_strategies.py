import torch 
from transformers import AutoModelForCausalLM,AutoTokenizer
model_name = "openai-community/gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()
print("Successfuly loaded")
prompt = "The future of Cristiano Ronaldo"
inputs = tokenizer(
    prompt,
    return_tensors = "pt"
)
print("\nOriginal prompt:", prompt)

# 3. GENERATION FUNCTION
def generate_text(title,**setting):
    torch.manual_seed(42)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens = 50,
            pad_token_id=tokenizer.eos_token_id,
            **setting
        )
    generated_text = tokenizer.decode(
        output[0],
        skip_special_tokens = True
    )
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)

    print(generated_text)

# Greedy
generate_text(
    "GREEDY DECODING",
    do_sample= False
)
# Temperature

generate_text(
    "TEMPERATURE SAMPLING",
    do_sample = True,
    temperature = 0.7,
    top_k= 0,
    top_p = 1.0
)
#  TOP-K SAMPLING
generate_text(
    "TOP-K SAMPLING",
    do_sample=True,
    temperature=1.0,
    top_k=50,
    top_p=1.0
)
# TOP-P SAMPLING
generate_text(
    "TOP-P SAMPLING",
    do_sample=True,
    temperature=1.0,
    top_k=0,
    top_p=0.9
)
generate_text(
    "REPETITION PENALTY",
    do_sample=True,
    temperature=0.8,
    top_k=50,
    repetition_penalty=1.2
)