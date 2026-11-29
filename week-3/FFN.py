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