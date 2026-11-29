# Input = TokenEmbedding + PositionalEncoding


import torch
import math

sequence_length = 4
embedding_dim = 8

position = torch.arange(sequence_length).unsqueeze(1)

dimensions = torch.arange(0, embedding_dim, 2)
div_term = torch.exp(
    dimensions * (-math.log(10000.0) / embedding_dim)
)
PE = torch.zeros(sequence_length, embedding_dim)
PE[:, 0::2] = torch.sin(position * div_term)
PE[:, 1::2] = torch.cos(position * div_term)
print("Positional Encoding:")
print(PE)
print("Shape:", PE.shape)

## next Level 

import torch
import torch.nn as nn
import math

tokens = torch.tensor([0,1,2,3])
sequence_length = len(tokens)
vocab_size = 10
embedding_dim = 8

# 2. Convert token IDs into embeddings
embedding_layer = nn.Embedding(vocab_size,embedding_dim)
token_embeddings = embedding_layer(tokens)

# 3. Generate positional encoding
position = torch.arange(sequence_length).unsqueeze(1)
dimensions = torch.arange(0,embedding_dim,2)

div_term = torch.exp(
    dimensions * (-math.log(10000.0) / embedding_dim)
)

PE = torch.zeros(sequence_length, embedding_dim)

PE[:, 0::2] = torch.sin(position * div_term)
PE[:, 1::2] = torch.cos(position * div_term)

# 4. Combine embeddings and positional encoding
final_input = token_embeddings + PE

print("Token embeddings:", token_embeddings.shape)
print("Positional encoding:", PE.shape)
print("Final input:", final_input.shape)

print("\nFinal input:")
print(final_input)


