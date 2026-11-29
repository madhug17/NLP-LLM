import torch 
import torch.nn as nn
class GPTDecodeBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, hidden_dim):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(embedding_dim,hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim,embedding_dim)
        )
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
    def forward(self,x):
        seq_len  = x.size(1)
        mask = torch.triu(
            torch.ones(seq_len,seq_len),
            diagonal=1
        ).bool()
        attention_output,_ = self.attention(
            x,x,x,
            attn_mask = mask
        )
        x = self.norm1(x+attention_output)
        ffn_output = self.ffn(x)
        output = self.norm2(x + ffn_output)
        return output
model = GPTDecodeBlock(
    embedding_dim=8,
    num_heads=2,
    hidden_dim=32
)

# Three tokens, eight features
X = torch.randn(1, 3, 8)

output = model(X)

print("Input shape:", X.shape)
print("Output shape:", output.shape)