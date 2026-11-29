import torch
import torch.nn as nn
x = torch.rand(3,8)
ffn = nn.Sequential(
    nn.Linear(8,32),
    nn.ReLU(),
    nn.Linear(32,8)
)
output = ffn(x)
print("Input shape:", x.shape)
print("Output shape:", output.shape)
print(output)