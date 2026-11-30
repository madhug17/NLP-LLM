import json
import re
import torch
import torch.nn as nn
import math

with open("vocabulary.json", "r", encoding="utf-8") as file:
    word_to_id = json.load(file)

id_to_word = {
    int(index): word
    for word, index in word_to_id.items()
}

vocab_size = len(word_to_id)

def create_positional_encoding(max_seq_len, embedding_dim):

    position = torch.arange(
        max_seq_len,
        dtype=torch.float32
    ).unsqueeze(1)

    dimensions = torch.arange(
        0, embedding_dim, 2, dtype=torch.float32
    )

    div_term = torch.exp(
        dimensions * (-math.log(10000.0) / embedding_dim)
    )

    pe = torch.zeros(max_seq_len, embedding_dim)

    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)

    return pe.unsqueeze(0)

class GPTDecoderBlock(nn.Module):

    def __init__(
        self, embedding_dim, num_heads,
        hidden_dim, max_seq_len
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
            x, x, x,
            attn_mask=mask,
            need_weights=False
        )

        x = self.norm1(x + attention_output)

        ffn_output = self.ffn(x)

        return self.norm2(x + ffn_output)

class MiniGPT(nn.Module):

    def __init__(
        self, vocab_size, embedding_dim,
        num_heads, hidden_dim, num_layers,
        max_seq_len
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim
        )

        self.register_buffer(
            "positional_encoding",
            create_positional_encoding(
                max_seq_len, embedding_dim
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
            embedding_dim, vocab_size
        )

    def forward(self, tokens):

        seq_len = tokens.size(1)

        x = self.embedding(tokens)

        x = x + self.positional_encoding[:, :seq_len, :]

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)

        return self.output_head(x)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

checkpoint = torch.load(
    "ramayana_mini_gpt.pth",
    map_location=device,
    weights_only=True
)

model = MiniGPT(
    vocab_size=checkpoint["vocab_size"],
    embedding_dim=checkpoint["embedding_dim"],
    num_heads=checkpoint["num_heads"],
    hidden_dim=checkpoint["hidden_dim"],
    num_layers=checkpoint["num_layers"],
    max_seq_len=checkpoint["max_seq_len"]
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

print("Trained Mini GPT loaded successfully!")

def generate_text(prompt, max_new_tokens=30):

    words = re.findall(
        r"\w+|[^\w\s]",
        prompt.lower(),
        flags=re.UNICODE
    )

    if not words:
        raise ValueError("Please enter a non-empty prompt.")

    valid_words = [
        word for word in words
        if word in word_to_id
    ]

    if not valid_words:
        raise ValueError(
            "None of the prompt words exist in the vocabulary. Try another prompt."
        )

    if len(valid_words) != len(words):
        print("Some unknown words were ignored.")

    input_ids = [
        word_to_id[word]
        for word in valid_words
    ]

    for _ in range(max_new_tokens):

        context = input_ids[-checkpoint["max_seq_len"]:]

        x = torch.tensor(
            [context],
            dtype=torch.long,
            device=device
        )

        with torch.no_grad():

            logits = model(x)

            next_token_logits = logits[:, -1, :]

            temp = 0.8
            probabilities = torch.softmax(
                next_token_logits/temp,
                dim=-1
            )
            next_token_id = torch.multinomial(
                probabilities,
                num_samples=1
            ).item()
        input_ids.append(next_token_id)

    generated_words = [
        id_to_word[token_id]
        for token_id in input_ids
    ]

    return " ".join(generated_words)

prompt = input("Enter your prompt: ")

generated_text = generate_text(
    prompt,
    max_new_tokens=30
)

print("\nGenerated text:\n")
print(generated_text)
