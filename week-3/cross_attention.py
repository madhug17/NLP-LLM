import torch 
import torch.nn as nn
import torch.nn.functional as F
import math

encoder_output = torch.rand(3,4)
decoder_output = torch.rand(2,4)

W_query = nn.Linear(4,4)
W_key = nn.Linear(4,4)
W_value = nn.Linear(4,4)

Q = W_query(decoder_output)

K = W_key(encoder_output)
V = W_value(encoder_output)

score = Q @ K.T

scores = score/math.sqrt(K.shape[-1])
weight = F.softmax(score,dim=-1)
context = weight @ V

print("Query shape:", Q.shape)
print("Key shape:", K.shape)
print("Value shape:", V.shape)
print("Attention scores:", scores.shape)
print("Attention weights:", weight.shape)
print("Context:", context.shape)