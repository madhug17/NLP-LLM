import json
import torch
from pathlib import Path
from model import MiniGPT

# ==========================================
# 1. DEVICE
# ==========================================

device = torch.device("cpu")

# ==========================================
# 2. LOAD CHECKPOINT
# ==========================================

checkpoint_path = Path(
    "../week-5/ramayana_mini_gpt_finetuned.pth"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

model = MiniGPT(
    vocab_size=checkpoint["vocab_size"],
    embedding_dim=checkpoint["embedding_dim"],
    num_heads=checkpoint["num_heads"],
    hidden_dim=checkpoint["hidden_dim"],
    num_layers=checkpoint["num_layers"],
    max_seq_len=checkpoint["max_seq_len"]
).to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Ramayana Mini-GPT loaded successfully!")

# ==========================================
# 4. LOAD VOCABULARY
# ==========================================

vocabulary_path = Path(
    "../week-3/mini-GPT-training/vocabulary.json"
)

with open(vocabulary_path, "r", encoding="utf-8") as file:
    word_to_id = json.load(file)

id_to_word = {
    token_id: word
    for word, token_id in word_to_id.items()
}

print("Vocabulary loaded successfully!")
print("Vocabulary size:", len(word_to_id))

# ==========================================
# 5. ENCODE TEXT
# ==========================================

def encode(text):

    words = text.lower().split()

    return [
        word_to_id[word]
        for word in words
        if word in word_to_id
    ]

# ==========================================
# 6. DECODE TOKENS
# ==========================================

def decode(token_ids):

    return " ".join(
        id_to_word[token_id]
        for token_id in token_ids
        if token_id in id_to_word
    )

# ==========================================
# 7. REPETITION PENALTY
# ==========================================

def apply_repetition_penalty(
    logits,
    tokens,
    repetition_penalty
):

    for token_id in set(tokens[0].tolist()):

        if logits[0, token_id] > 0:

            logits[0, token_id] /= repetition_penalty

        else:

            logits[0, token_id] *= repetition_penalty

    return logits

# ==========================================
# 8. GENERATE TEXT
# ==========================================

@torch.inference_mode()
def generate_text(
    prompt,
    max_new_tokens=30,
    repetition_penalty=1.7
):

    token_ids = encode(prompt)

    if not token_ids:
        return "No recognized words in vocabulary."

    tokens = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=device
    )

    max_seq_len = checkpoint["max_seq_len"]

    for _ in range(max_new_tokens):

        # Limit context length
        context = tokens[:, -max_seq_len:]

        # Forward propagation
        logits = model(context)

        # Get last token logits
        next_token_logits = logits[:, -1, :].clone()

        # Apply repetition penalty
        next_token_logits = apply_repetition_penalty(
            next_token_logits,
            tokens,
            repetition_penalty
        )

        # Predict next token
        next_token = torch.argmax(
            next_token_logits,
            dim=-1,
            keepdim=True
        )

        # Append predicted token
        tokens = torch.cat(
            [tokens, next_token],
            dim=1
        )

    return decode(tokens[0].tolist())

# ==========================================
# 9. CHAT LOOP
# ==========================================

if __name__ == "__main__":

    print("\nRamayana AI Assistant Started!")
    print("Type 'exit' to stop.\n")

    while True:

        prompt = input("You: ")

        if prompt.lower() == "exit":
            break

        response = generate_text(
            prompt,
            max_new_tokens=30,
            repetition_penalty=1.7
        )

        print("\nMini-GPT:", response)
        print()