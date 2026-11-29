import torch
import torch.nn.functional as F
import math

x = torch.rand(4,4)
Q = x
K = x
V = x

score = Q @ K.T

# Causal Masking is helpful for model not to see the next word ,word = token
sequence_lenght = x.shape[0]
mask = torch.triu(
    torch.ones(sequence_lenght,sequence_lenght),
    diagonal=1
)
print("Causual Mask:",mask)

masked_scores = score.masked_fill(
    mask == 1,
    float('-inf')
)
print("Masked scores:",masked_scores)

attention_weights = F.softmax(masked_scores,dim=-1)
print("Attention Weight:",attention_weights)

context = attention_weights @ V #Context is the information-rich representation that the model passes to subsequent layers.
print("Context:",context)
print("Context shape:", context.shape)