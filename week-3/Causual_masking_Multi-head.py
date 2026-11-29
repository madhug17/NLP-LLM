import torch
import torch.nn as nn
x = torch.rand(1,4,8)
#Multi head attention
attention = nn.MultiheadAttention(
    embed_dim = 8,
    num_heads = 2,
    batch_first=True
)
mask = torch.triu(
    torch.ones(4,4),
    diagonal=1
).bool()
output,weights = attention(
    x,x,x,
    attn_mask = mask
)
print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("Attention weights shape:", weights.shape)
print("Attention weights:")
print(weights)