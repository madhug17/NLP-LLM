import torch
import torch.nn as nn
x = torch.rand(3,8)
ffn = nn.Sequential(
    nn.Linear(8,32),
    nn.ReLU(),
    nn.Linear(32,8)
)
ffn_output = ffn(x)
final_output = x+ffn_output

print("Input shape:", x.shape)
print("Output shape:", ffn_output.shape)
print(final_output)

## using Normalization method to normalize the values in this 
X = torch.tensor([
    [10.0, 200.0, 30.0, 500.0],
    [2.0, 5.0, 8.0, 10.0]
])
layer_norm = nn.LayerNorm(4)
output = layer_norm(X)
print('Original:',X)
print("\nNormalized:")
print(output)
print("\nShape:", output.shape)
print("\nMean per token:", output.mean(dim=1))
