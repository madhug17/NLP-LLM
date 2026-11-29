'''
Our decoder block will contain:
1. Masked Multi-Head Self-Attention
2. Residual Connection + LayerNorm
3. Cross-Attention
4. Residual Connection + LayerNorm
5. Feed Forward Network
6. Residual Connection + LayerNorm
'''


import torch
import torch.nn as nn

class TransformerDecoderBlocker(nn.Module):

    def __init__(self, embedding_dim, num_heads, hidden_dim):
        super().__init__()

        self.self_attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            batch_first=True
        )

        self.cross_attention = nn.MultiheadAttention(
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
        self.norm3 = nn.LayerNorm(embedding_dim)

    def forward(self, decoder_input, encoder_input):

        # 1. Causal mask
        seq_len = decoder_input.size(1)

        mask = torch.triu(
            torch.ones(seq_len, seq_len),
            diagonal=1
        ).bool()

        # 2. Masked Self-Attention
        attention_output, _ = self.self_attention(
            decoder_input,
            decoder_input,
            decoder_input,
            attn_mask=mask
        )

        x = self.norm1(decoder_input + attention_output)

        # 3. Cross-Attention
        cross_output, _ = self.cross_attention(
            x,
            encoder_input,
            encoder_input
        )

        x = self.norm2(x + cross_output)

        # 4. Feed Forward Network
        ffn_output = self.ffn(x)

        output = self.norm3(x + ffn_output)

        return output


decoder = TransformerDecoderBlocker(
    embedding_dim=8,
    num_heads=2,
    hidden_dim=32
)

decoder_input = torch.randn(1, 3, 8)
encoder_output = torch.randn(1, 4, 8)
output = decoder(decoder_input, encoder_output)
print("Decoder input:", decoder_input.shape)
print("Encoder output:", encoder_output.shape)
print("Final decoder output:", output.shape)
