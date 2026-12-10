import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
model_name = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
model.eval()
context =  """
Rama was the eldest son.
Kaikeyi's son was called Bharata.
Sumitra's son was called Lakshmana.
The last prince was named Satrughna.
"""

question = "Who was Rama's younger brother?"

prompt = f"""
Answer the question using only the context.
Give only the person's name.

Context: {context}

Question: {question}

Answer:
"""
input = tokenizer(
    prompt,
    return_tensors = "pt",
    truncation = True,
    max_lenght = 512
)
print("\nInput token count:",input["input_ids"].shape[1])
with torch.inference_mode():
    outputs = model.generate(
        **input,
        max_new_tokens = 20,
        num_beams = 4,
        do_sample = False
    )
answer = tokenizer.decode(
    outputs[0],
    skip_special_tokens = True
)
print("\nQuestion:", question)
print("Generated answer:", answer)