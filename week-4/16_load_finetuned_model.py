import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "./ramayana_distilgpt2_finetuned"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)
model.eval()
print("Fine-tuned model loaded successfully!")

prompt = "Rama was a great king"
inputs = tokenizer(prompt, return_tensors="pt")
print("\nInput prompt:", prompt)

with torch.inference_mode():
  output = model.generate(
      **inputs,
      max_new_tokens=80,
      do_sample=True,
      temperature=0.8,
      top_k=50,
      top_p=0.9,
      repetition_penalty=1.2,
      pad_token_id=tokenizer.eos_token_id,
  )

generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
print("\nGenerated text:")
print(generated_text)

print("\nOriginal tokens:", inputs["input_ids"].shape[1])
print("Total tokens:", output.shape[1])
print("New tokens:", output.shape[1] - inputs["input_ids"].shape[1])
