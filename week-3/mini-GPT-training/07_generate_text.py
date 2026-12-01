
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
        max_seq_len, dtype=torch.float32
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




def get_banned_tokens(input_ids, ngram_size):

    if ngram_size <= 1:
        raise ValueError("ngram_size must be at least 2.")

    if len(input_ids) < ngram_size - 1:
        return []

    ngrams = {}

    for i in range(len(input_ids) - ngram_size + 1):

        ngram = tuple(
            input_ids[i:i + ngram_size]
        )

        prefix = ngram[:-1]
        next_token = ngram[-1]

        ngrams.setdefault(prefix, set()).add(next_token)

    current_prefix = tuple(
        input_ids[-(ngram_size - 1):]
    )

    return list(ngrams.get(current_prefix, set()))


def generate_text(
    prompt,
    max_new_tokens=30,
    temperature=0.8,
    top_k=10,
    repetition_penalty=1.2,
    no_repeat_ngram_size=3
):

    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if repetition_penalty < 1.0:
        raise ValueError("Repetition penalty must be at least 1.0.")

    words = re.findall(
        r"\w+|[^\w\s]",
        prompt.lower(),
        flags=re.UNICODE
    )

    if not words:
        raise ValueError("Please enter a non-empty prompt.")

    unknown_words = [
        word for word in words
        if word not in word_to_id
    ]

    if unknown_words:
        raise ValueError(
            f"These words are not in the vocabulary: {unknown_words}"
        )

    input_ids = [
        word_to_id[word]
        for word in words
    ]

    for _ in range(max_new_tokens):

        context = input_ids[-checkpoint["max_seq_len"]:]

        x = torch.tensor(
            [context],
            dtype=torch.long,
            device=device
        )

        with torch.no_grad():

            # Model prediction
            logits = model(x)

            next_token_logits = logits[:, -1, :].clone()

            # ----------------------------------
            # A. REPETITION PENALTY
            # ----------------------------------

            if repetition_penalty > 1.0:

                for token_id in set(input_ids):

                    if next_token_logits[0, token_id] > 0:
                        next_token_logits[0, token_id] /= repetition_penalty
                    else:
                        next_token_logits[0, token_id] *= repetition_penalty

            # ----------------------------------
            # B. NO-REPEAT N-GRAM
            # ----------------------------------

            if no_repeat_ngram_size is not None:

                banned_tokens = get_banned_tokens(
                    input_ids,
                    no_repeat_ngram_size
                )

                if banned_tokens:
                    next_token_logits[:, banned_tokens] = float("-inf")

            # ----------------------------------
            # C. TEMPERATURE
            # ----------------------------------

            next_token_logits = next_token_logits / temperature

            # ----------------------------------
            # D. TOP-K SAMPLING
            # ----------------------------------

            top_k_values, top_k_indices = torch.topk(
                next_token_logits,
                k=min(top_k, vocab_size),
                dim=-1
            )

            probabilities = torch.softmax(
                top_k_values,
                dim=-1
            )


            sampled_index = torch.multinomial(
                probabilities,
                num_samples=1
            )

            next_token_id = top_k_indices.gather(
                -1,
                sampled_index
            ).item()

        input_ids.append(next_token_id)


    generated_words = [
        id_to_word[token_id]
        for token_id in input_ids
    ]

    text = " ".join(generated_words)

    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"\s+(['’])", r"\1", text)
    text = re.sub(r"([(])\s+", r"\1", text)

    return text


prompt = input("\nEnter your prompt: ")

generated_text = generate_text(
    prompt=prompt,
    max_new_tokens=30,
    temperature=0.8,
    top_k=10,
    repetition_penalty=1.2,
    no_repeat_ngram_size=3
)

print("\nGenerated text:\n")
print(generated_text)
