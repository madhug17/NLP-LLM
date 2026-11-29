import torch
import torch.nn as nn
import math

class GPTDecoderBlock(nn.Module):

    def __init__(self, embedding_dim, num_heads, hidden_dim):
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

    def forward(self, x):

        seq_len = x.size(1)

        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device),
            diagonal=1
        ).bool()

        attention_output, _ = self.attention(
            x, x, x,
            attn_mask=mask
        )

        x = self.norm1(x + attention_output)

        ffn_output = self.ffn(x)

        x = self.norm2(x + ffn_output)

        return x


class MiniGPT(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        num_heads,
        hidden_dim,
        num_layers,
        max_sequence_length
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        self.position_embedding = nn.Embedding(
            max_sequence_length,
            embedding_dim
        )

        self.blocks = nn.ModuleList([
            GPTDecoderBlock(
                embedding_dim,
                num_heads,
                hidden_dim
            )
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(embedding_dim)

        self.output_head = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(self, tokens):

        batch_size, seq_len = tokens.shape

        token_embeddings = self.token_embedding(tokens)

        positions = torch.arange(
            seq_len,
            device=tokens.device
        ).unsqueeze(0).expand(batch_size, seq_len)

        position_embeddings = self.position_embedding(positions)

        x = token_embeddings + position_embeddings

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)

        logits = self.output_head(x)

        return logits


vocab_size = 10
embedding_dim = 16
num_heads = 4
hidden_dim = 64
num_layers = 3
max_sequence_length = 20

model = MiniGPT(
    vocab_size,
    embedding_dim,
    num_heads,
    hidden_dim,
    num_layers,
    max_sequence_length
)

tokens = torch.tensor([
    [0, 1, 2, 3, 4]
])

logits = model(tokens)

print("Input shape:", tokens.shape)
print("Logits shape:", logits.shape)

next_token_logits = logits[:, -1, :]

print("Next token logits:", next_token_logits.shape)

predicted_token = torch.argmax(
    next_token_logits,
    dim=-1
)
print("Predicted next token ID:", predicted_token.item())
