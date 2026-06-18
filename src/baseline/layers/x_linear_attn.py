import torch
import torch.nn as nn
import torch.nn.functional as F


class XLinearAttention(nn.Module):
    """
    X-Linear (Bilinear) Attention — second-order cross-attention.
    Captures pairwise (query × key) interactions before computing
    the soft attention distribution.

    Args:
        query_dim: dimensionality of the LSTM query vector
        key_dim:   dimensionality of the encoder feature vector
        embed_dim: internal projection size (default 256)
    
    Input:
        query: (B, query_dim)    — LSTM hidden state h2
        keys:  (B, N, key_dim)   — encoder spatial features (N = H×W)
    Output:
        context: (B, key_dim)
    """
    def __init__(self, query_dim: int, key_dim: int, embed_dim: int = 256):
        super().__init__()
        self.query_conv   = nn.Linear(query_dim, embed_dim)
        self.key_conv     = nn.Linear(key_dim, embed_dim)
        self.value_conv   = nn.Linear(key_dim, embed_dim)
        self.att_linear   = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, embed_dim)
        )
        self.se_gate      = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.Sigmoid())
        self.output_linear = nn.Linear(embed_dim, key_dim)

    def forward(self, query: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        q            = self.query_conv(query).unsqueeze(1)          # (B, 1, embed_dim)
        k            = self.key_conv(keys)                          # (B, N, embed_dim)
        v            = self.value_conv(keys)                        # (B, N, embed_dim)
        bilinear_feat = q * k                                       # (B, N, embed_dim)
        alpha        = F.softmax(self.att_linear(bilinear_feat), dim=1)
        context      = (alpha * v).sum(dim=1)                       # (B, embed_dim)
        context      = context * self.se_gate(q.squeeze(1) + context)
        return self.output_linear(context)                          # (B, key_dim)
