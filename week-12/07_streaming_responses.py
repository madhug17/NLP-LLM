"""
User Question
      ↓
Local Mini-GPT
      ↓
Generate Token 1
      ↓
Generate Token 2
      ↓
Generate Token 3
      ↓
Display tokens in real time
      ↓
Complete Answer
"""
import torch
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0,str(BASE_DIR.parent/"week-8"))
from model import MiniGPT
CHECKPOINT_PATH = (
    BASE_DIR.parent / "week-5"
    / "ramayana_mini_gpt_finetuned.pth"
)

VOCAB_PATH = (
    BASE_DIR.parent / "week-3"
    / "mini-GPT-training" / "vocabulary.json"
)

device = torch.device("cpu")
MAX_NEW_TOKENS = 30
REPETITION_PENALTY = 1.7
with open(VOCAB_PATH,"r",encoding="utf-8") as file:
    word_to_id = json.load(file)
id_to_word = {
    int(value):key
    for key,value in word_to_id.items()
}
print("Loading Mini-GPT...")
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=True
)
model = MiniGPT(
    vocab_size = len(word_to_id),
    embedding_dim = 64,
    num_heads = 4,
    hidden_dim = 256,
    num_layers = 2,
    max_seq_len = 16
)
model.load_state_dict(
    checkpoint["model_state_dict"]
)
model.to(device)
model.eval()
MAX_SEQ_LEN = 16
def encode(text):
    return [
        word_to_id[word]
        for word in text.lower().split()
        if word in word_to_id
    ]
@torch.no_grad()
def stream_response(question):
    token_ids = encode(question)
    if not token_ids:
        print("No recognized words in vocabulary.")
        return ""
    generated_words = []
    for _ in range(MAX_NEW_TOKENS):
        context = token_ids[-MAX_SEQ_LEN:]
        inputs = torch.tensor(
            [context],
            dtype=torch.long,
            device=device
       )
        logits = model(inputs)
        next_logits = logits[:, -1, :].clone()
        # Apply repetition penalty
        for token_id in set(token_ids):
            if next_logits[0, token_id] > 0:
                next_logits[0, token_id] /= REPETITION_PENALTY
            else:
                next_logits[0, token_id] *= REPETITION_PENALTY
        next_token = torch.argmax(
            next_logits,
            dim=-1
        ).item()
        word = id_to_word.get(next_token, "")
        token_ids.append(next_token)
        generated_words.append(word)
        print(word, end=" ", flush=True) #displays each word immediately.
    print()
    return " ".join(generated_words)
def main():

    print("\nLocal Mini-GPT Streaming Started")

    while True:

        question = input("\nEnter question: ").strip()

        if question.lower() in ("exit", "stop"):
            break

        if not question:
            continue

        print("\n--- STREAMING ANSWER ---\n")

        answer = stream_response(question)

        print("\n--- GENERATION COMPLETE ---")
        print("Generated words:", len(answer.split()))


if __name__ == "__main__":
    main()