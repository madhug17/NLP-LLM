import torch
import torch.nn as nn

input_size = 10 #converting in range of 1 - 10 embedding values like 0.654,0.232
hidden_size = 20
sequence_length = 5 # no of words in sentence 
batch_size = 2
lstm = nn.LSTM(
    input_size=input_size,
    hidden_size=hidden_size,
    batch_first=True
)
# Generate sample input
x = torch.rand(batch_size, sequence_length, input_size)

# Forward Pass
output,(hidden,cell) = lstm(x)
print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("Hidden state shape:", hidden.shape)
print("Cell state shape:", cell.shape)
