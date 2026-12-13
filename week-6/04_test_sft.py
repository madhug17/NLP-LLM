
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = "./sft_model"

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForCausalLM.from_pretrained(model_path)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

question = "Which kingdom did Rama rule?"

prompt = (
    f"### Instruction:\n{question}"
    f"\n\n### Response:\n"
)

inputs = tokenizer(prompt, return_tensors="pt").to(device)

with torch.no_grad():
   
   outputs = model.generate(
    **inputs,
    max_new_tokens=40,
    do_sample=False,
    repetition_penalty=1.2,
    no_repeat_ngram_size=3,
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.eos_token_id
)

generated_text = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)

answer = generated_text.split("### Response:")[-1].strip()

print("Question:", question)
print("Generated answer:", answer)
questions = [
    "Who was the father of Rama?",
    "Who was the wife of Rama?",
    "Who was the younger brother of Rama?",
    "Which kingdom did Rama rule?"
]

for question in questions:
    prompt = (
        f"### Instruction:\n{question}"
        f"\n\n### Response:\n"
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=30,
        do_sample=False,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id
    )

    generated = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    answer = generated.split("### Response:")[-1].strip()

    print(f"\nQuestion: {question}")
    print(f"Answer: {answer}")
