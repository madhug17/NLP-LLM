import json
import math
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

with open("vocabulary.json", "r", encoding="utf-8") as file:
    word_to_id = json.load(file)

vocab_size = len(word_to_id)

with open("encoded_text.txt", "r", encoding="utf-8") as file:
    encoded_text = list(map(int, file.read().split()))

print("Vocabulary size:", vocab_size)
print("Total tokens:", len(encoded_text))

sequence_length = 16
batch_size = 8

embedding_dim = 64
num_heads = 4
hidden_dim = 256
num_layers = 2

epochs = 2
learning_rate = 0.0003

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)


class RamayanaDataset(Dataset):

    def __init__(self, tokens, sequence_length):
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.sequence_length = sequence_length

    def __len__(self):
        return max(0, len(self.tokens) - self.sequence_length)

    def __getitem__(self, index):
        x = self.tokens[index:index + self.sequence_length]
        y = self.tokens[index + 1:index + self.sequence_length + 1]
        return x, y


dataset = RamayanaDataset(encoded_text, sequence_length)

dataloader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

print("Training examples:", len(dataset))
print("Total batches:", len(dataloader))


def create_positional_encoding(max_seq_len, embedding_dim):
    position = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
    dimensions = torch.arange(0, embedding_dim, 2, dtype=torch.float32)

    div_term = torch.exp(
        dimensions * (-math.log(10000.0) / embedding_dim)
    )

    pe = torch.zeros(max_seq_len, embedding_dim)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)

    return pe.unsqueeze(0)


class GPTDecoderBlock(nn.Module):

    def __init__(self, embedding_dim, num_heads, hidden_dim, max_seq_len):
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
        self,
        vocab_size,
        embedding_dim,
        num_heads,
        hidden_dim,
        num_layers,
        max_seq_len
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        self.register_buffer(
            "positional_encoding",
            create_positional_encoding(max_seq_len, embedding_dim)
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
        self.output_head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, tokens):
        seq_len = tokens.size(1)
        x = self.embedding(tokens)
        x = x + self.positional_encoding[:, :seq_len, :]

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)
        return self.output_head(x)


model = MiniGPT(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    num_heads=num_heads,
    hidden_dim=hidden_dim,
    num_layers=num_layers,
    max_seq_len=sequence_length
).to(device)

total_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("\nMini GPT initialized!")
print("Total trainable parameters:", total_parameters)

loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

print("\nStarting Mini GPT training...\n")

for epoch in range(epochs):
    model.train()
    total_loss = 0

    progress_bar = tqdm(
        dataloader,
        desc=f"Epoch {epoch + 1}/{epochs}"
    )

    for input_batch, target_batch in progress_bar:
        input_batch = input_batch.to(device)
        target_batch = target_batch.to(device)

        logits = model(input_batch)

        loss = loss_function(
            logits.reshape(-1, vocab_size),
            target_batch.reshape(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

    average_loss = total_loss / len(dataloader)
    print(f"Epoch [{epoch + 1}/{epochs}], Average Loss: {average_loss:.4f}")

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "vocab_size": vocab_size,
        "embedding_dim": embedding_dim,
        "num_heads": num_heads,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "max_seq_len": sequence_length
    },
    "ramayana_mini_gpt.pth"
)

print("\nTraining completed!")
print("Model saved as ramayana_mini_gpt.pth")

model.eval()
total_loss = 0
total_tokens = 0

with torch.no_grad():
    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = loss_function(
            logits.reshape(-1, vocab_size),
            y.reshape(-1)
        )
        number_of_tokens = y.numel()
        total_loss += loss.item() * number_of_tokens
        total_tokens += number_of_tokens

average_loss = total_loss / total_tokens
perplexity = math.exp(average_loss)

print("\nModel Evaluation")
print("-----------------------")
print(f"Average Loss: {average_loss:.4f}")
print(f"Perplexity: {perplexity:.4f}")
