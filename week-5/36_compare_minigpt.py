
import json
import math
import torch
import torch.nn as nn
from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path("../week-3/mini-GPT-training")

ORIGINAL_PATH = BASE_DIR / "ramayana_mini_gpt.pth"
FINETUNED_PATH = Path("ramayana_mini_gpt_finetuned.pth")
VOCAB_PATH = BASE_DIR / "vocabulary.json"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# Generation settings
MAX_NEW_TOKENS = 60
REPETITION_PENALTY = 1.2


# ==========================================
# 2. LOAD VOCABULARY
# ==========================================

with open(VOCAB_PATH, "r", encoding="utf-8") as file:
    word_to_id = json.load(file)

id_to_word = {
    int(value): key
    for key, value in word_to_id.items()
}

vocab_size = len(word_to_id)


# ==========================================
# 3. POSITIONAL ENCODING
# ==========================================

def create_positional_encoding(max_seq_len, embedding_dim):

    position = torch.arange(
        max_seq_len,
        dtype=torch.float32
    ).unsqueeze(1)

    dimensions = torch.arange(
        0, embedding_dim, 2,
        dtype=torch.float32
    )

    div_term = torch.exp(
        dimensions * (
            -math.log(10000.0) / embedding_dim
        )
    )

    pe = torch.zeros(max_seq_len, embedding_dim)

    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)

    return pe.unsqueeze(0)


# ==========================================
# 4. GPT DECODER BLOCK
# ==========================================

class GPTDecoderBlock(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        hidden_dim,
        max_seq_len
    ):

        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            batch_first=True
        )

        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim)
        )

        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

        mask = torch.triu(
            torch.ones(max_seq_len, max_seq_len),
            diagonal=1
        ).bool()

        self.register_buffer("causal_mask", mask)

    def forward(self, x):

        seq_len = x.size(1)

        mask = self.causal_mask[:seq_len, :seq_len]

        attention_output, _ = self.attention(
            x,
            x,
            x,
            attn_mask=mask,
            need_weights=False
        )

        x = self.norm1(x + attention_output)

        ffn_output = self.ffn(x)

        return self.norm2(x + ffn_output)


# ==========================================
# 5. MINI GPT MODEL
# ==========================================

class MiniGPT(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        num_heads,
        hidden_dim,
        num_layers,
        max_seq_len
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        self.register_buffer(
            "positional_encoding",
            create_positional_encoding(
                max_seq_len,
                embedding_dim
            )
        )

        self.blocks = nn.ModuleList([
            GPTDecoderBlock(
                embedding_dim,
                num_heads,
                hidden_dim,
                max_seq_len
            )
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(embedding_dim)

        self.output_head = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(self, tokens):

        seq_len = tokens.size(1)

        x = self.embedding(tokens)

        x = x + self.positional_encoding[:, :seq_len, :]

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)

        return self.output_head(x)


# ==========================================
# 6. LOAD BOTH MODELS
# ==========================================

original_checkpoint = torch.load(
    ORIGINAL_PATH,
    map_location=device
)

finetuned_checkpoint = torch.load(
    FINETUNED_PATH,
    map_location=device
)

config = original_checkpoint

original_model = MiniGPT(
    vocab_size=vocab_size,
    embedding_dim=config["embedding_dim"],
    num_heads=config["num_heads"],
    hidden_dim=config["hidden_dim"],
    num_layers=config["num_layers"],
    max_seq_len=config["max_seq_len"]
).to(device)

finetuned_model = MiniGPT(
    vocab_size=vocab_size,
    embedding_dim=config["embedding_dim"],
    num_heads=config["num_heads"],
    hidden_dim=config["hidden_dim"],
    num_layers=config["num_layers"],
    max_seq_len=config["max_seq_len"]
).to(device)

original_model.load_state_dict(
    original_checkpoint["model_state_dict"]
)

finetuned_model.load_state_dict(
    finetuned_checkpoint["model_state_dict"]
)

original_model.eval()
finetuned_model.eval()

print("\nBoth models loaded successfully!")


# ==========================================
# 7. TEXT GENERATION WITH REPETITION PENALTY
# ==========================================

def generate_text(
    model,
    prompt,
    max_new_tokens=MAX_NEW_TOKENS,
    repetition_penalty=REPETITION_PENALTY
):

    tokens = []
    unknown_words = []

    # Convert prompt words into token IDs
    for word in prompt.split():

        if word in word_to_id:
            tokens.append(word_to_id[word])

        else:
            unknown_words.append(word)
            tokens.append(word_to_id.get("<UNK>", 0))

    if unknown_words:
        print(
            "Warning: Unknown prompt words:",
            unknown_words
        )

    input_tokens = torch.tensor(
        [tokens],
        dtype=torch.long,
        device=device
    )

    with torch.inference_mode():

        for _ in range(max_new_tokens):

            # Keep only the latest context window
            input_context = input_tokens[
                :, -config["max_seq_len"] :
            ]

            logits = model(input_context)

            next_token_logits = logits[:, -1, :].clone()

            # ==================================
            # REPETITION PENALTY
            # ==================================

            previous_tokens = input_tokens[0].unique()

            for token_id in previous_tokens:

                score = next_token_logits[0, token_id]

                if score > 0:

                    next_token_logits[0, token_id] /= repetition_penalty

                else:

                    next_token_logits[0, token_id] *= repetition_penalty

            # ==================================
            # GREEDY DECODING
            # ==================================

            next_token = torch.argmax(
                next_token_logits,
                dim=-1,
                keepdim=True
            )

            input_tokens = torch.cat(
                [input_tokens, next_token],
                dim=1
            )

    generated_ids = input_tokens[0].tolist()

    generated_words = [
        id_to_word.get(token_id, "<UNK>")
        for token_id in generated_ids
    ]

    return " ".join(generated_words)


# ==========================================
# 8. COMPARE BOTH MODELS
# ==========================================
prompt = "rāma was a great king"
print("\n" + "=" * 60)
print("PROMPT:", prompt)
print("=" * 60)

print("\nGeneration settings:")
print("Maximum new tokens:", MAX_NEW_TOKENS)
print("Repetition penalty:", REPETITION_PENALTY)
print("Decoding: Greedy")


# Original model
original_output = generate_text(
    original_model,
    prompt
)


# Fine-tuned model
finetuned_output = generate_text(
    finetuned_model,
    prompt
)


# ==========================================
# 9. DISPLAY RESULTS
# ==========================================

print("\n========== ORIGINAL MINI-GPT ==========\n")
print(original_output)

print("\n========== FINE-TUNED MINI-GPT ==========\n")
print(finetuned_output)

print("\n========== COMPARISON COMPLETED ==========")
