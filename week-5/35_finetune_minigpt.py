
import json
import math
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# ==========================================
# 1. PATHS AND CONFIGURATION
# ==========================================

BASE_DIR = Path("../week-3/mini-GPT-training")

checkpoint_path = BASE_DIR / "ramayana_mini_gpt.pth"
vocabulary_path = BASE_DIR / "vocabulary.json"
encoded_text_path = BASE_DIR / "encoded_text.txt"

if not checkpoint_path.exists():
    raise FileNotFoundError(f"Checkpoint missing: {checkpoint_path}")

if not vocabulary_path.exists():
    raise FileNotFoundError(f"Vocabulary missing: {vocabulary_path}")

if not encoded_text_path.exists():
    raise FileNotFoundError(f"Training data missing: {encoded_text_path}")


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)


# ==========================================
# 2. LOAD VOCABULARY AND TRAINING DATA
# ==========================================

with open(vocabulary_path, "r", encoding="utf-8") as file:
    word_to_id = json.load(file)

vocab_size = len(word_to_id)

with open(encoded_text_path, "r", encoding="utf-8") as file:
    encoded_text = list(map(int, file.read().split()))

print("Vocabulary size:", vocab_size)
print("Total tokens:", len(encoded_text))


# ==========================================
# 3. LOAD ORIGINAL CHECKPOINT
# ==========================================

checkpoint = torch.load(
    checkpoint_path,
    map_location=device
)

# Verify vocabulary compatibility
if checkpoint["vocab_size"] != vocab_size:
    raise ValueError(
        "Checkpoint vocabulary size does not match vocabulary.json!"
    )

embedding_dim = checkpoint["embedding_dim"]
num_heads = checkpoint["num_heads"]
hidden_dim = checkpoint["hidden_dim"]
num_layers = checkpoint["num_layers"]
sequence_length = checkpoint["max_seq_len"]

print("\nOriginal checkpoint loaded!")

print("Embedding dimension:", embedding_dim)
print("Attention heads:", num_heads)
print("Hidden dimension:", hidden_dim)
print("Transformer layers:", num_layers)
print("Sequence length:", sequence_length)


# ==========================================
# 4. FINE-TUNING CONFIGURATION
# ==========================================

batch_size = 8

epochs = 1

# Smaller learning rate than original training
learning_rate = 0.00005

# Reserve the final 10% of tokens for validation
split_index = int(len(encoded_text) * 0.9)

train_tokens = encoded_text[:split_index]
validation_tokens = encoded_text[split_index:]

print("\nTraining tokens:", len(train_tokens))
print("Validation tokens:", len(validation_tokens))
print("Fine-tuning learning rate:", learning_rate)


# ==========================================
# 5. DATASET
# ==========================================

class RamayanaDataset(Dataset):

    def __init__(self, tokens, sequence_length):
        self.tokens = torch.tensor(
            tokens,
            dtype=torch.long
        )

        self.sequence_length = sequence_length

    def __len__(self):
        return max(
            0,
            len(self.tokens) - self.sequence_length
        )

    def __getitem__(self, index):
        x = self.tokens[
            index:index + self.sequence_length
        ]
        y = self.tokens[
            index + 1:index + self.sequence_length + 1
        ]
        return x, y


train_dataset = RamayanaDataset(
    train_tokens,
    sequence_length
)

validation_dataset = RamayanaDataset(
    validation_tokens,
    sequence_length
)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0
)

print("\nTraining examples:", len(train_dataset))
print("Training batches:", len(train_loader))


# ==========================================
# 6. POSITIONAL ENCODING
# ==========================================

def create_positional_encoding(
    max_seq_len,
    embedding_dim
):

    position = torch.arange(
        max_seq_len,
        dtype=torch.float32
    ).unsqueeze(1)
    dimensions = torch.arange(
        0,
        embedding_dim,
        2,
        dtype=torch.float32
    )

    div_term = torch.exp(
        dimensions * (
            -math.log(10000.0) / embedding_dim
        )
    )

    pe = torch.zeros(
        max_seq_len,
        embedding_dim
    )

    pe[:, 0::2] = torch.sin(
        position * div_term
    )

    pe[:, 1::2] = torch.cos(
        position * div_term
    )

    return pe.unsqueeze(0)


# ==========================================
# 7. GPT DECODER BLOCK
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

        self.register_buffer(
            "causal_mask",
            mask
        )

    def forward(self, x):

        seq_len = x.size(1)

        mask = self.causal_mask[
            :seq_len,
            :seq_len
        ]

        attention_output, _ = self.attention(
            x,
            x,
            x,
            attn_mask=mask,
            need_weights=False
        )

        x = self.norm1(
            x + attention_output
        )

        ffn_output = self.ffn(x)

        return self.norm2(
            x + ffn_output
        )


# ==========================================
# 8. MINI GPT MODEL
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

        self.final_norm = nn.LayerNorm(
            embedding_dim
        )

        self.output_head = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(self, tokens):

        seq_len = tokens.size(1)

        x = self.embedding(tokens)

        x = x + self.positional_encoding[
            :, :seq_len, :
        ]

        for block in self.blocks:
            x = block(x)

        x = self.final_norm(x)

        return self.output_head(x)


# ==========================================
# 9. INITIALIZE MODEL AND LOAD OLD WEIGHTS
# ==========================================

model = MiniGPT(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    num_heads=num_heads,
    hidden_dim=hidden_dim,
    num_layers=num_layers,
    max_seq_len=sequence_length
).to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

print("\nOriginal Mini-GPT weights loaded!")

total_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("Trainable parameters:", total_parameters)


# ==========================================
# 10. LOSS AND OPTIMIZER
# ==========================================

loss_function = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate
)


# ==========================================
# 11. EVALUATION FUNCTION
# ==========================================

def evaluate(model, dataloader):

    model.eval()

    total_loss = 0
    total_tokens = 0

    with torch.inference_mode():

        for x, y in dataloader:

            x = x.to(device)
            y = y.to(device)

            logits = model(x)

            loss = loss_function(
                logits.reshape(-1, vocab_size),
                y.reshape(-1)
            )

            number_of_tokens = y.numel()

            total_loss += (
                loss.item() * number_of_tokens
            )

            total_tokens += number_of_tokens

    return total_loss / total_tokens


# Measure validation loss before fine-tuning
original_validation_loss = evaluate(
    model,
    validation_loader
)

print("\nOriginal model validation loss:")
print(f"{original_validation_loss:.4f}")


# ==========================================
# 12. FINE-TUNING
# ==========================================

print("\nStarting Mini-GPT fine-tuning...\n")

for epoch in range(epochs):

    model.train()

    total_loss = 0

    progress_bar = tqdm(
        train_loader,
        desc=f"Fine-tuning Epoch {epoch + 1}/{epochs}"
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

        # Prevent unusually large gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    average_loss = (
        total_loss / len(train_loader)
    )

    validation_loss = evaluate(
        model,
        validation_loader
    )

    print(
        f"\nEpoch [{epoch + 1}/{epochs}]"
    )

    print(
        f"Training Loss: {average_loss:.4f}"
    )

    print(
        f"Validation Loss: {validation_loss:.4f}"
    )


# ==========================================
# 13. SAVE FINE-TUNED MODEL
# ==========================================

output_path = "ramayana_mini_gpt_finetuned.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "vocab_size": vocab_size,
        "embedding_dim": embedding_dim,
        "num_heads": num_heads,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "max_seq_len": sequence_length
    },
    output_path
)

print("\nFine-tuned model saved!")
print("Checkpoint:", output_path)


# ==========================================
# 14. FINAL EVALUATION
# ==========================================

final_validation_loss = evaluate(
    model,
    validation_loader
)

perplexity = math.exp(final_validation_loss)

print("\n========== FINAL EVALUATION ==========")

print(
    f"Original Validation Loss: "
    f"{original_validation_loss:.4f}"
)

print(
    f"Fine-tuned Validation Loss: "
    f"{final_validation_loss:.4f}"
)

print(
    f"Fine-tuned Perplexity: {perplexity:.4f}"
)

if final_validation_loss < original_validation_loss:

    print("\nValidation loss improved!")

else:

    print("\nValidation loss did not improve.")

print("\nFINE-TUNING COMPLETED!")
